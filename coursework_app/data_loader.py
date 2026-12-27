"""Loading and transparent preparation of the Anonymous Bank call-center data.

The raw rows are retained. Scope and quality flags are added so exclusions can
be counted and justified in the report instead of silently dropping records.
"""
from pathlib import Path

import numpy as np
import pandas as pd


WORK_DAYS = {"sunday", "monday", "tuesday", "wednesday", "thursday"}
OPEN_SECONDS = 7 * 60 * 60
CLOSE_SECONDS = 24 * 60 * 60
DOCUMENTED_TYPES = {"PS", "PE", "IN", "NE", "NW", "TT"}
GENERAL_POOL_TYPES = {"PS", "PE", "NE", "NW", "TT"}
INTERNET_POOL_TYPES = {"IN"}
PHANTOM_OUTCOME = "PHANTOM"


def to_seconds(value):
    """Convert an H:M:S value to seconds after midnight; return NaN if invalid."""
    if pd.isna(value):
        return np.nan
    parts = str(value).strip().split(":")
    if len(parts) != 3:
        return np.nan
    try:
        hour, minute, second = (int(part) for part in parts)
    except ValueError:
        return np.nan
    if hour < 0 or minute not in range(60) or second not in range(60):
        return np.nan
    return hour * 3600 + minute * 60 + second


def prepare_records(frame):
    """Normalize fields and add analysis flags without deleting any source rows."""
    df = frame.copy()
    for column in ("outcome", "type", "server", "day.of.week", "q_start"):
        if column in df:
            df[column] = df[column].astype("string").str.strip()

    for column in ("q_time", "ser_time", "priority"):
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ("vru_entry", "vru_exit", "q_start", "q_exit", "ser_start", "ser_exit"):
        if column in df:
            df[f"{column}_sec"] = df[column].map(to_seconds)

    df["day_norm"] = df["day.of.week"].astype("string").str.strip().str.lower()
    df["type_norm"] = df["type"].astype("string").str.strip().str.upper()
    df["outcome_norm"] = df["outcome"].astype("string").str.strip().str.upper()

    # q_start=00:00:00 is the documented sentinel for calls that did not join
    # the queue. AGENT calls with this sentinel can still have been served
    # immediately, so they remain system arrivals with zero queue wait.
    df["entered_queue"] = df["q_start_sec"].notna() & (df["q_start_sec"] > 0)
    df["is_served"] = df["outcome_norm"].eq("AGENT")
    df["is_queue_abandon"] = df["outcome_norm"].eq("HANG") & df["entered_queue"]
    df["abandoned_before_queue"] = df["outcome_norm"].eq("HANG") & ~df["entered_queue"]
    df["is_phantom"] = df["outcome_norm"].eq(PHANTOM_OUTCOME)
    df["is_documented_type"] = df["type_norm"].isin(DOCUMENTED_TYPES)
    df["is_general_pool"] = df["type_norm"].isin(GENERAL_POOL_TYPES)
    df["is_internet_pool"] = df["type_norm"].isin(INTERNET_POOL_TYPES)

    # Arrivals to the agent system occur when the call leaves the VRU.
    df["arrival_sec"] = df["vru_exit_sec"]
    df["is_workday"] = df["day_norm"].isin(WORK_DAYS)
    df["is_open_hours"] = (
        df["arrival_sec"].ge(OPEN_SECONDS) & df["arrival_sec"].lt(CLOSE_SECONDS)
    )

    # Base cohort: documented general-pool calls, real records, and either
    # completed service or a caller who actually entered the queue.
    df["in_general_system"] = (
        df["is_general_pool"]
        & ~df["is_phantom"]
        & (df["is_served"] | df["is_queue_abandon"])
    )
    df["in_primary_scope"] = (
        df["in_general_system"] & df["is_workday"] & df["is_open_hours"]
    )

    df["valid_service_duration"] = (
        df["is_served"]
        & df["ser_time"].gt(0)
        & df["server"].notna()
        & df["server"].ne("NO_SERVER")
    )
    df["service_data_issue"] = df["is_served"] & ~df["valid_service_duration"]
    df["unknown_type"] = ~df["is_documented_type"]
    df["wait_exposure_sec"] = np.where(
        df["entered_queue"] & df["in_general_system"],
        df["q_time"].clip(lower=0),
        0,
    )
    return df


def load_data(file_path):
    """Read one tab-separated month file and return normalized, flagged rows."""
    frame = pd.read_csv(file_path, sep="\t", dtype={"date": "string"})
    return prepare_records(frame)


def load_all_months(data_dir):
    """Load all monthly TXT files in a directory, preserving source records."""
    files = sorted(Path(data_dir).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No monthly .txt files found in {data_dir}")
    return pd.concat((load_data(path) for path in files), ignore_index=True)


def quality_summary(df):
    """Return counts for each transparent selection or quality-control rule."""
    scope = df["in_primary_scope"]
    service_scope = scope & df["is_served"]
    return {
        "all_rows": int(len(df)),
        "phantom_rows": int(df["is_phantom"].sum()),
        "unknown_type_rows": int(df["unknown_type"].sum()),
        "weekday_open_rows": int((df["is_workday"] & df["is_open_hours"]).sum()),
        "primary_scope_rows": int(scope.sum()),
        "primary_served_rows": int((scope & df["is_served"]).sum()),
        "primary_queue_abandon_rows": int((scope & df["is_queue_abandon"]).sum()),
        "primary_prequeue_hang_rows": int(
            (
                df["is_general_pool"]
                & df["is_workday"]
                & df["is_open_hours"]
                & df["abandoned_before_queue"]
                & ~df["is_phantom"]
            ).sum()
        ),
        "primary_queue_zero_wait_abandons": int(
            (scope & df["is_queue_abandon"] & df["q_time"].eq(0)).sum()
        ),
        "primary_service_missing_or_invalid": int(
            (service_scope & ~df["valid_service_duration"]).sum()
        ),
        "primary_server_no_server": int(
            (service_scope & df["server"].eq("NO_SERVER")).sum()
        ),
        "primary_queue_calls": int(
            (scope & (df["is_served"] | df["is_queue_abandon"])).sum()
        ),
    }


def operating_dates(df):
    """Working dates with at least one real call during opening hours."""
    return df.loc[
        df["is_workday"] & df["is_open_hours"] & ~df["is_phantom"], "date"
    ].dropna().unique()


def n_intervals_per_day(interval_minutes):
    if interval_minutes <= 0 or 60 % interval_minutes != 0:
        raise ValueError("interval_minutes must be a positive divisor of 60")
    return (CLOSE_SECONDS - OPEN_SECONDS) // (interval_minutes * 60)


def estimate_staffing(df, interval_minutes=30):
    """Estimate how many general-pool agents work in each time-of-day interval.

    An agent counts as present on a date in an interval if one of their
    recorded services of a general-pool call overlaps that interval. The
    per-date counts (zero when nobody served) are averaged over all operating
    dates. Agents who were on shift but did not serve anyone are invisible in
    the data, so in quiet periods this is a lower bound of the real roster.

    c_effective is the number of distinct general-pool server IDs with an
    active service record when callers started waiting (see
    _busy_agents_while_queue); where there are too few such moments it falls
    back to c_estimated. It is a proxy derived from call records, not a roster.
    """
    n_bins = int(n_intervals_per_day(interval_minutes))
    span = interval_minutes * 60
    dates = operating_dates(df)
    empty = pd.DataFrame(
        {
            "interval_index": range(n_bins), "mean_active_agents": 0.0, "c_estimated": 1,
            "mean_busy_when_queue": np.nan, "queue_moments": 0, "c_effective": 1,
        }
    )
    if len(dates) == 0:
        return empty

    services = df.loc[
        df["in_general_system"]
        & df["is_workday"]
        & df["valid_service_duration"]
        & df["ser_start_sec"].notna(),
        ["date", "server", "ser_start_sec", "ser_time"],
    ]
    if services.empty:
        return empty
    start = services["ser_start_sec"].to_numpy(dtype=float)
    end = start + services["ser_time"].to_numpy(dtype=float)
    first = np.floor((start - OPEN_SECONDS) / span)
    last = np.floor((end - 1 - OPEN_SECONDS) / span)
    first = np.clip(first, 0, n_bins - 1).astype(int)
    last = np.clip(last, 0, n_bins - 1).astype(int)
    keep = (end > OPEN_SECONDS) & (start < CLOSE_SECONDS)

    records = pd.DataFrame(
        {
            "date": services["date"].to_numpy()[keep],
            "server": services["server"].to_numpy()[keep],
            "interval_index": [
                list(range(a, b + 1)) for a, b in zip(first[keep], last[keep])
            ],
        }
    ).explode("interval_index")
    per_day = (
        records.groupby(["date", "interval_index"])["server"].nunique()
        .unstack(fill_value=0)
        .reindex(index=dates, columns=range(n_bins), fill_value=0)
    )
    mean_agents = per_day.mean(axis=0).to_numpy(dtype=float)
    c_active = np.maximum(1, np.rint(mean_agents)).astype(int)
    busy_mean, moments = _busy_agents_while_queue(df, services, start, end, span, n_bins)
    reliable = moments >= MIN_QUEUE_MOMENTS
    c_effective = np.where(
        reliable,
        np.maximum(1, np.rint(np.nan_to_num(busy_mean, nan=1.0))),
        c_active,
    ).astype(int)
    return pd.DataFrame(
        {
            "interval_index": range(n_bins),
            "mean_active_agents": mean_agents,
            "c_estimated": c_active,
            "mean_busy_when_queue": busy_mean,
            "queue_moments": moments,
            "c_effective": c_effective,
        }
    )


MIN_QUEUE_MOMENTS = 30


def _busy_agents_while_queue(df, services, start, end, span, n_bins):
    """Mean number of distinct server IDs busy at queue-entry moments.

    A server with multiple overlapping service records is counted once. This
    is an in-sample proxy based on observed queue entries, not a measured
    staffing roster. Intervals with few queue moments are flagged by counts.
    """
    waiting = df.loc[
        df["in_primary_scope"] & df["entered_queue"] & df["q_time"].gt(0),
        ["date", "q_start_sec"],
    ].dropna()
    sums = np.zeros(n_bins, dtype=float)
    counts = np.zeros(n_bins, dtype=int)
    if waiting.empty:
        return np.full(n_bins, np.nan), counts

    service_dates = services["date"].to_numpy()
    service_servers = services["server"].astype("string").to_numpy()
    by_date = {}
    for date in pd.unique(service_dates):
        date_mask = service_dates == date
        date_servers = service_servers[date_mask]
        date_starts = start[date_mask]
        date_ends = end[date_mask]
        server_intervals = {}
        for server in pd.unique(date_servers):
            server_mask = date_servers == server
            server_intervals[str(server)] = (
                np.sort(date_starts[server_mask]),
                np.sort(date_ends[server_mask]),
            )
        by_date[date] = server_intervals

    for date, group in waiting.groupby("date"):
        moments_t = group["q_start_sec"].to_numpy(dtype=float)
        bins = ((moments_t - OPEN_SECONDS) // span).astype(int)
        inside = (bins >= 0) & (bins < n_bins)
        moments_t, bins = moments_t[inside], bins[inside]
        busy = np.zeros(len(moments_t), dtype=int)
        for starts, ends in by_date.get(date, {}).values():
            server_busy = (
                np.searchsorted(starts, moments_t, side="right")
                - np.searchsorted(ends, moments_t, side="right")
            ) > 0
            busy += server_busy
        np.add.at(sums, bins, busy)
        np.add.at(counts, bins, 1)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_busy = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return mean_busy, counts


def interval_summary(df, interval_minutes=30, c_by_interval=None):
    """Summarize the proposed general-pool cohort by time-of-day intervals.

    Rates use the number of observed working dates as exposure. When
    c_by_interval (a sequence with one value per interval) is required. The
    call-log dataset does not provide a verified staffing roster, so a fixed
    nominal server count must never be silently substituted.
    """
    n_bins = int(n_intervals_per_day(interval_minutes))

    data = df.loc[df["in_primary_scope"]].copy()
    if data.empty:
        return pd.DataFrame()

    n_days = len(operating_dates(df))
    if n_days == 0:
        return pd.DataFrame()
    if c_by_interval is None:
        raise ValueError(
            "c_by_interval is required: provide an explicitly labeled estimate "
            "from the call records; no fixed staffing count is assumed."
        )
    c_values = [int(value) for value in c_by_interval]
    if len(c_values) != n_bins:
        raise ValueError("c_by_interval must have one value per interval")

    interval_seconds = interval_minutes * 60
    data["interval_index"] = (
        (data["arrival_sec"] - OPEN_SECONDS) // interval_seconds
    ).astype(int)
    data["wait_min"] = data["q_time"].clip(lower=0) / 60
    data["service_min"] = data["ser_time"] / 60

    rows = []
    for index in range(n_bins):
        c_value = c_values[index]
        part = data.loc[data["interval_index"] == index]
        served = part.loc[part["is_served"]]
        valid_services = served.loc[served["valid_service_duration"]]
        abandons = part.loc[part["is_queue_abandon"]]
        waiting_exposure = part.loc[part["entered_queue"]]
        start_clock_min = 7 * 60 + index * interval_minutes

        calls = len(part)
        mean_service = valid_services["service_min"].mean()
        lam_per_min = calls / (n_days * interval_minutes)
        mu_per_min = 1 / mean_service if pd.notna(mean_service) and mean_service > 0 else np.nan
        rho = (
            lam_per_min / (c_value * mu_per_min)
            if c_value > 0 and pd.notna(mu_per_min) and mu_per_min > 0
            else np.nan
        )
        exposure_min = waiting_exposure["wait_min"].sum()
        patience_rate = len(abandons) / exposure_min if exposure_min > 0 else np.nan

        rows.append(
            {
                "interval": f"{start_clock_min // 60:02d}:{start_clock_min % 60:02d}",
                "calls": calls,
                "served": len(served),
                "queue_abandons": len(abandons),
                "lambda_per_min": lam_per_min,
                "mean_service_min": mean_service,
                "mu_per_min": mu_per_min,
                "c": c_value,
                "rho": rho,
                "mean_observed_wait_min": part["wait_min"].mean(),
                "mean_served_wait_min": served["q_time"].clip(lower=0).mean() / 60 if len(served) else np.nan,
                "abandon_share": len(abandons) / calls if calls else np.nan,
                "exponential_patience_rate_per_min": patience_rate,
                "valid_service_n": len(valid_services),
            }
        )

    return pd.DataFrame(rows)

def group_profile(df, group_column):
    """Summarize outcomes, waits, and observed service durations by one category."""
    if group_column not in {"type_norm", "priority"}:
        raise ValueError("group_column must be type_norm or priority")

    scope = df.loc[df["in_primary_scope"]].copy()
    if scope.empty:
        return pd.DataFrame()

    rows = []
    for group_value, group in scope.groupby(group_column, dropna=False, sort=True):
        served = group.loc[group["is_served"]]
        abandons = group.loc[group["is_queue_abandon"]]
        valid_services = group.loc[group["valid_service_duration"], "ser_time"].astype(float)
        service_mean = valid_services.mean()
        rows.append(
            {
                group_column: group_value,
                "calls": len(group),
                "served": len(served),
                "queue_abandons": len(abandons),
                "abandon_share": len(abandons) / len(group) if len(group) else np.nan,
                "mean_wait_min": group["q_time"].clip(lower=0).mean() / 60,
                "served_zero_wait_share": (
                    served["q_time"].eq(0).mean() if len(served) else np.nan
                ),
                "valid_service_n": len(valid_services),
                "mean_service_min": service_mean / 60 if pd.notna(service_mean) else np.nan,
                "median_service_min": (
                    valid_services.median() / 60 if len(valid_services) else np.nan
                ),
                "service_cv": (
                    valid_services.std(ddof=1) / service_mean
                    if len(valid_services) > 1 and service_mean > 0
                    else np.nan
                ),
                "service_p90_min": (
                    valid_services.quantile(0.90) / 60 if len(valid_services) else np.nan
                ),
                "service_max_min": (
                    valid_services.max() / 60 if len(valid_services) else np.nan
                ),
            }
        )

    return pd.DataFrame(rows)
