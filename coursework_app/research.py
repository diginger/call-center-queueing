"""Додаткове дослідження до підрозділу 4.3 курсової роботи.

Запуск із папки coursework_app:  python research.py [папка_для_результатів]
Використовує ті самі функції, що й застосунок; seed = 42.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import estimate_staffing, interval_summary, load_all_months, operating_dates
from erlang_a import analytical_erlang_a
from monte_carlo import run_piecewise_empirical_simulation
from validation import compare_real_data_models

MODELS = ("mmc", "erlang_a", "simulation")
PARTS = {"07:00-12:00": (0, 10), "12:00-17:00": (10, 20), "17:00-24:00": (20, 34)}


def errors(frame, mask=None):
    """Call-weighted MAE and signed bias for wait (min) and abandonment (p.p.)."""
    frame = frame if mask is None else frame.loc[mask]
    out = {}
    for model in MODELS:
        row = {}
        for what, scale in (("wait", 1.0), ("abandon", 100.0)):
            diff = (frame[f"{model}_{what}"] - frame[f"observed_{what}"]) * scale
            ok = diff.notna()
            weights = frame.loc[ok, "calls_observed"]
            row[f"{what}_mae"] = float(np.average(diff[ok].abs(), weights=weights)) if ok.any() else None
            row[f"{what}_bias"] = float(np.average(diff[ok], weights=weights)) if ok.any() else None
            row[f"{what}_n"] = int(ok.sum())
        out[model] = row
    return out


def compare(data, minutes=30, shift=0, column="c_effective", seed=42, n_bootstrap=50):
    staff = estimate_staffing(data, interval_minutes=minutes)
    c = np.maximum(1, staff[column].to_numpy() + shift)
    table = interval_summary(data, interval_minutes=minutes, c_by_interval=c)
    result = compare_real_data_models(table, data, interval_minutes=minutes, seed=seed, n_bootstrap=n_bootstrap)
    return table, result


def out_of_sample(train, test):
    """Parameters from one half-year, observed outcomes from the other."""
    _, predicted = compare(train)
    _, actual = compare(test)
    joined = predicted.set_index("interval")
    actual = actual.set_index("interval")
    for column in ("observed_wait", "observed_abandon", "calls_observed"):
        joined[column] = actual[column]
    return errors(joined.reset_index())


def simulate(data, table, samples, seed=42):
    sim = run_piecewise_empirical_simulation(
        interval_data=table, service_samples_by_interval=samples,
        c=table["c"].to_numpy(dtype=int), interval_minutes=30,
        n_days=len(operating_dates(data)), seed=seed, n_bootstrap=50)
    return (np.array([sim[i]["mean_wait_served"] for i in range(len(table))]),
            np.array([sim[i]["p_abandon"] for i in range(len(table))]))


DATA = None


def init_worker():
    global DATA
    DATA = load_all_months(Path(__file__).parent / "data")


def service_samples(kind):
    scope = DATA.loc[DATA["in_primary_scope"]].copy()
    scope["k"] = ((scope["arrival_sec"] - 7 * 3600) // 1800).astype(int)
    empirical = {int(k): g.loc[g["valid_service_duration"], "ser_time"].to_numpy(float) / 60
                 for k, g in scope.groupby("k")}
    if kind == "empirical":
        return empirical
    rng = np.random.default_rng(42)
    return {k: rng.exponential(v.mean(), 20000) for k, v in empirical.items()}


def task_base():
    table, base = compare(DATA, n_bootstrap=500)
    base["rho"] = table["rho"]
    base["lam"] = table["lambda_per_min"]
    base["mean_service"] = table["mean_service_min"]
    base["patience"] = 1 / table["exponential_patience_rate_per_min"]
    res = {"base": errors(base)}
    stable = base["mmc_wait"].notna()
    res["same_22"] = errors(base, stable)
    res["overloaded_12"] = errors(base, ~stable)
    index = pd.Series(range(len(base)))
    for name, (a, b) in PARTS.items():
        res[f"part {name}"] = errors(base, index.between(a, b - 1))
    for what in ("wait", "abandon"):
        erl = (base[f"erlang_a_{what}"] - base[f"observed_{what}"]).abs()
        sim = (base[f"simulation_{what}"] - base[f"observed_{what}"]).abs()
        res[f"sim_wins_{what}"] = int((sim < erl).sum())
    weights = base["calls_observed"]
    res["observed"] = [float(np.average(base["observed_wait"], weights=weights)),
                       float(np.average(base["observed_abandon"], weights=weights) * 100)]
    service = DATA.loc[DATA["in_primary_scope"] & DATA["valid_service_duration"], "ser_time"].astype(float) / 60
    res["service"] = [float(service.mean()), float(service.median()), float(service.std() / service.mean())]

    # Effect of each parameter on the Erlang-A forecast (weighted by calls).
    def erlang(lam=1.0, service=1.0, patience=1.0, dc=0):
        w, p = [], []
        for _, r in table.iterrows():
            e = analytical_erlang_a(r["lambda_per_min"] * lam, r["mu_per_min"] / service,
                                    int(max(1, r["c"] + dc)),
                                    r["exponential_patience_rate_per_min"] / patience)
            w.append(e["wq_served"])
            p.append(e["p_abandon"] * 100)
        return [float(np.average(w, weights=table["calls"])), float(np.average(p, weights=table["calls"]))]
    res["effect"] = {
        "base": erlang(), "lam+10": erlang(lam=1.1), "lam-10": erlang(lam=0.9),
        "service+10": erlang(service=1.1), "service-10": erlang(service=0.9),
        "patience+10": erlang(patience=1.1), "patience-10": erlang(patience=0.9),
        "c+1": erlang(dc=1), "c-1": erlang(dc=-1)}
    # One operator is about a fifth of the average staff, so the flow is also changed by that share.
    mean_c = float(np.average(table["c"], weights=table["calls"]))
    res["mean_c"] = mean_c
    res["effect_equal_share"] = {"lam+": erlang(lam=1 + 1 / mean_c), "lam-": erlang(lam=1 - 1 / mean_c),
                                 "service+": erlang(service=1 + 1 / mean_c), "service-": erlang(service=1 - 1 / mean_c)}
    return res, base


def task_variant(name, kwargs):
    return {name: errors(compare(DATA, **kwargs)[1])}


def task_holdout(name, train_first):
    month = DATA["date"].astype(str).str[2:4].astype(int)
    first, second = DATA.loc[month <= 6], DATA.loc[month > 6]
    train, test = (first, second) if train_first else (second, first)
    return {name: out_of_sample(train, test), f"days {name}": [len(operating_dates(train)), len(operating_dates(test))]}


def task_service(kind, seed):
    staff = estimate_staffing(DATA)
    table = interval_summary(DATA, c_by_interval=staff["c_effective"])
    wait, abandon = simulate(DATA, table, service_samples(kind), seed)
    weights = table["calls"]
    return {f"sim {kind} seed{seed}": [
        float(np.average(np.abs(wait - table["mean_served_wait_min"]), weights=weights)),
        float(np.average(np.abs(abandon - table["abandon_share"]), weights=weights) * 100)]}


def task_check():
    """Extended simulation with constant rates and exponential service vs Erlang-A."""
    rng = np.random.default_rng(1)
    res = {}
    for lam, service, patience, c in ((1.45, 2.69, 5.66, 4), (1.82, 3.77, 7.73, 6)):
        table = pd.DataFrame({"lambda_per_min": [lam] * 12, "exponential_patience_rate_per_min": [1 / patience] * 12})
        samples = {k: rng.exponential(service, 50000) for k in range(12)}
        # The first two hours are dropped: every simulated day starts empty.
        sim = run_piecewise_empirical_simulation(table, samples, c, 60, 400, seed=42, n_bootstrap=20)[2:]
        n = [row["simulated_calls"] for row in sim]
        exact = analytical_erlang_a(lam, 1 / service, c, 1 / patience)
        res[f"check c={c}"] = {
            "simulation": [float(np.average([r["mean_wait_served"] for r in sim], weights=n)),
                           float(np.average([r["p_abandon"] for r in sim], weights=n) * 100)],
            "erlang_a": [exact["wq_served"], exact["p_abandon"] * 100]}
    return res


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    workers = min(6, max(1, (os.cpu_count() or 2) - 2))
    res = {}
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        base_job = pool.submit(task_base)
        jobs = [pool.submit(task_check)] + [pool.submit(task_variant, n, k) for n, k in (
            ("c-1", {"shift": -1}), ("c+1", {"shift": 1}), ("c_active", {"column": "c_estimated"}),
            ("int15", {"minutes": 15}), ("int60", {"minutes": 60}))]
        jobs += [pool.submit(task_holdout, "train H1 test H2", True), pool.submit(task_holdout, "train H2 test H1", False)]
        jobs += [pool.submit(task_service, kind, seed) for kind in ("empirical", "exponential") for seed in range(42, 47)]
        part, base = base_job.result()
        res.update(part)
        for job in jobs:
            res.update(job.result())
    base.to_csv(out / "research_intervals.csv", index=False)
    (out / "research_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
