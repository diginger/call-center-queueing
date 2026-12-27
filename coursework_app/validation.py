import numpy as np
from monte_carlo import run_simulation
from erlang_c import analytical_mmc


def run_validation(lam, mu, c, sla, n_max=10000, seed=42):
    """
    Валідація: порівняння Монте-Карло з аналітичною моделлю M/M/c.
    Порівнюється середній час очікування Wq при різних N.
    """
    analytics = analytical_mmc(lam, mu, c)
    if not analytics["stable"]:
        return None

    wq_theory = analytics["wq"]
    ns = [100, 500, 1000, 2000, 5000, 10000]
    ns = [n for n in ns if n <= n_max]
    if n_max not in ns:
        ns.append(n_max)

    wq_sim     = []
    errors_pct = []
    ci95       = []

    for n in ns:
        sim = run_simulation(lam, mu, c, sla, n_iter=n, seed=seed)
        wq  = sim["mean_wait"]
        wq_sim.append(wq)
        ci95.append(sim["mean_wait_ci95"])
        err = abs(wq - wq_theory) / wq_theory * 100 if wq_theory > 0 else 0
        errors_pct.append(err)

    mae  = np.mean(np.abs(np.array(wq_sim) - wq_theory))
    rmse = np.sqrt(np.mean((np.array(wq_sim) - wq_theory) ** 2))

    return {
        "wq_theory":   wq_theory,
        "ns":          ns,
        "wq_sim":      wq_sim,
        "errors_pct":  errors_pct,
        "mae":         float(mae),
        "rmse":        float(rmse),
        "final_error": errors_pct[-1],
        "ci95":        ci95,
        "theory_in_ci": [
            bool(low <= wq_theory <= high) if np.isfinite(low) else None
            for low, high in ci95
        ],
        "analytics":   analytics,
    }
def compare_real_data_models(
    interval_data,
    source_data,
    interval_minutes=30,
    seed=42,
    n_bootstrap=500,
):
    """Compare local stationary formulas with a whole-day piecewise simulation.

    Predictions target mean wait among served callers and the share abandoning,
    by time-of-day bin. Erlang-C and Erlang-A are local stationary references;
    the simulation carries the queue across bins. The number of agents is
    taken from the ``c`` column of interval_data (fixed or estimated per bin).
    """
    import pandas as pd
    from data_loader import operating_dates
    from erlang_a import analytical_erlang_a
    from monte_carlo import run_piecewise_empirical_simulation

    if interval_data.empty:
        return pd.DataFrame()
    required = {"in_primary_scope", "arrival_sec", "valid_service_duration", "ser_time", "date"}
    missing = required.difference(source_data.columns)
    if missing:
        raise ValueError(f"source_data missing required fields: {sorted(missing)}")

    data = source_data.loc[source_data["in_primary_scope"]].copy()
    interval_seconds = interval_minutes * 60
    open_seconds = 7 * 60 * 60
    data["interval_index"] = ((data["arrival_sec"] - open_seconds) // interval_seconds).astype(int)
    service_samples_by_interval = {
        int(bucket): group.loc[group["valid_service_duration"], "ser_time"].to_numpy(dtype=float) / 60
        for bucket, group in data.groupby("interval_index")
    }
    # Use the nearest available service sample pool when a rare bin is empty.
    global_samples = data.loc[data["valid_service_duration"], "ser_time"].to_numpy(dtype=float) / 60
    for bucket in range(len(interval_data)):
        service_samples_by_interval.setdefault(bucket, global_samples)

    # Same exposure as interval_summary uses for lambda.
    n_days = len(operating_dates(source_data))
    c_by_bin = interval_data["c"].to_numpy(dtype=int)
    simulation = run_piecewise_empirical_simulation(
        interval_data=interval_data,
        service_samples_by_interval=service_samples_by_interval,
        c=c_by_bin,
        interval_minutes=interval_minutes,
        n_days=n_days,
        seed=seed,
        n_bootstrap=n_bootstrap,
    )

    rows = []
    for row_index, observed in interval_data.reset_index(drop=True).iterrows():
        clock_hour, clock_minute = (int(part) for part in observed["interval"].split(":"))
        bucket = (clock_hour * 60 + clock_minute - 7 * 60) // interval_minutes
        lam = float(observed["lambda_per_min"])
        mu = float(observed["mu_per_min"])
        theta = float(observed["exponential_patience_rate_per_min"])
        observed_wait = float(observed["mean_served_wait_min"])
        observed_abandon = float(observed["abandon_share"])
        c = int(observed["c"])
        if not all(np.isfinite(value) for value in (lam, mu, theta, observed_wait, observed_abandon)):
            continue

        mmc = analytical_mmc(lam, mu, c)
        mmc_wait = float(mmc["wq"]) if mmc["stable"] else np.nan
        mmc_status = "stable" if mmc["stable"] else "rho ≥ 1"
        erlang_a = analytical_erlang_a(lam, mu, c, theta)
        sim = simulation[bucket]
        service_n = len(service_samples_by_interval.get(bucket, []))
        rows.append(
            {
                "interval": observed["interval"],
                "calls_observed": int(observed["calls"]),
                "c": c,
                "observed_wait": observed_wait,
                "observed_abandon": observed_abandon,
                "mmc_wait": mmc_wait,
                "mmc_abandon": 0.0,
                "mmc_status": mmc_status,
                "erlang_a_wait": erlang_a["wq_served"],
                "erlang_a_abandon": erlang_a["p_abandon"],
                "simulation_wait": sim["mean_wait_served"],
                "simulation_wait_ci95_low": sim["wait_served_ci95"][0],
                "simulation_wait_ci95_high": sim["wait_served_ci95"][1],
                "simulation_abandon": sim["p_abandon"],
                "simulation_abandon_ci95_low": sim["abandon_ci95"][0],
                "simulation_abandon_ci95_high": sim["abandon_ci95"][1],
                "simulated_calls": sim.get("simulated_calls", 0),
                "simulation_days": n_days,
                "service_samples": int(service_n),
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    for model in ("mmc", "erlang_a", "simulation"):
        result[f"{model}_wait_abs_error"] = (result[f"{model}_wait"] - result["observed_wait"]).abs()
        result[f"{model}_abandon_abs_error"] = (
            result[f"{model}_abandon"] - result["observed_abandon"]
        ).abs()
    return result


def summarize_real_data_errors(comparison):
    """Return call-weighted MAE across intervals for wait and abandonment share."""
    if comparison.empty:
        return {}
    summary = {}
    for model in ("mmc", "erlang_a", "simulation"):
        wait_valid = comparison[f"{model}_wait_abs_error"].notna()
        abandon_valid = comparison[f"{model}_abandon_abs_error"].notna()
        summary[model] = {
            "wait_mae": float(np.average(
                comparison.loc[wait_valid, f"{model}_wait_abs_error"],
                weights=comparison.loc[wait_valid, "calls_observed"],
            )) if wait_valid.any() else np.nan,
            "abandon_mae": float(np.average(
                comparison.loc[abandon_valid, f"{model}_abandon_abs_error"],
                weights=comparison.loc[abandon_valid, "calls_observed"],
            )) if abandon_valid.any() else np.nan,
            "intervals": int(wait_valid.sum()),
            "calls_covered": int(comparison.loc[wait_valid, "calls_observed"].sum()),
        }
    return summary


