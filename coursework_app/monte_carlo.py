import numpy as np

# Квантиль t-розподілу Стьюдента t(0.975; 19) для 20 груп.
T_975_DF19 = 2.093


def batch_means_ci(values, n_batches=20):
    """95% CI of the mean from n_batches consecutive batch means.

    Returns [nan, nan] when there are too few observations for the batches.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < 2 * n_batches:
        return [float("nan"), float("nan")]
    batches = np.array_split(values, n_batches)
    means = np.array([batch.mean() for batch in batches])
    half_width = T_975_DF19 * means.std(ddof=1) / np.sqrt(n_batches)
    centre = float(values.mean())
    return [centre - float(half_width), centre + float(half_width)]


def run_simulation(lam, mu, c, sla, n_iter=10000, seed=42):
    """
    Монте-Карло симуляція системи M/M/c.

    Алгоритм:
    - Часи між надходженнями: Exp(lambda) — розподіл Пуассона
    - Часи обслуговування:    Exp(mu)    — показниковий розподіл
    - Для кожної заявки: знаходимо найраніше вільний сервер,
      рахуємо час очікування

    Parameters:
        lam    — інтенсивність потоку (заявок/хв)
        mu     — інтенсивність обслуговування (заявок/хв/сервер)
        c      — кількість серверів
        sla    — максимально допустимий час очікування (хв)
        n_iter — кількість змодельованих заявок в одному прогоні
        seed   — seed для відтворюваності; None — новий випадковий прогін

    Returns dict з результатами симуляції.
    """
    rng = np.random.default_rng(seed)

    # Генерація часів між надходженнями (Rubinstein & Kroese, 2016)
    inter_arrivals = rng.exponential(1 / lam, n_iter)
    arrival_times  = np.cumsum(inter_arrivals)

    # Генерація часів обслуговування
    service_times = rng.exponential(1 / mu, n_iter)

    # Симуляція черги
    server_free = np.zeros(c)
    wait_times  = np.zeros(n_iter)

    for i in range(n_iter):
        t_arrive = arrival_times[i]
        earliest = np.argmin(server_free)

        if server_free[earliest] <= t_arrive:
            wait_times[i] = 0.0
            server_free[earliest] = t_arrive + service_times[i]
        else:
            wait_times[i] = server_free[earliest] - t_arrive
            server_free[earliest] += service_times[i]

    # Метрики (Law, 2015)
    p50  = np.percentile(wait_times, 50)
    p90  = np.percentile(wait_times, 90)
    p99  = np.percentile(wait_times, 99)
    mean = np.mean(wait_times)

    # Ризики
    p_sla_violation = np.mean(wait_times > sla)
    p_overload      = np.mean(wait_times > sla * 2)
    p_zero_wait     = np.mean(wait_times == 0)

    # Збіжність для графіку
    step       = max(1, n_iter // 200)
    conv_steps = np.arange(step, n_iter + 1, step)
    conv_means = (np.cumsum(wait_times)[conv_steps - 1] / conv_steps).tolist()

    # 95% довірчий інтервал середнього Wq методом групових середніх
    # (batch means, Law, 2015): сусідні очікування корельовані, тому
    # звичайна формула s/sqrt(N) занижувала б невизначеність.
    mean_ci = batch_means_ci(wait_times)

    return {
        "wait_times":       wait_times,
        "p50":              float(p50),
        "p90":              float(p90),
        "p99":              float(p99),
        "mean_wait":        float(mean),
        "mean_wait_ci95":   mean_ci,
        "p_sla_violation":  float(p_sla_violation),
        "p_overload":       float(p_overload),
        "p_zero_wait":      float(p_zero_wait),
        "conv_steps":       conv_steps.tolist(),
        "conv_means":       conv_means,
        "n_iter":           n_iter,
        "sla":              sla,
    }


def run_empirical_service_simulation(
    lam,
    service_samples,
    c,
    patience_rate,
    sla,
    n_iter=20000,
    seed=42,
    n_batches=20,
):
    """Simulate M/G/c+M using empirical service times and exponential patience.

    Arrivals are Poisson within the selected time-of-day interval. Service
    times are sampled with replacement from valid observed calls in that
    interval. Waiting time is measured until service or abandonment, matching
    the recorded queue wait for both AGENT and queued HANG outcomes.
    """
    import heapq
    from collections import deque

    service_samples = np.asarray(service_samples, dtype=float)
    service_samples = service_samples[np.isfinite(service_samples) & (service_samples > 0)]
    if lam <= 0 or c < 1 or patience_rate <= 0 or len(service_samples) == 0:
        raise ValueError("Need positive arrival/patience rates, c >= 1, and valid service samples")
    if sla < 0 or n_iter < 1:
        raise ValueError("sla must be nonnegative and n_iter must be positive")

    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n_iter))
    events = [(float(t), 2, i, "arrival", i) for i, t in enumerate(arrivals)]
    heapq.heapify(events)
    waiting = deque()
    queued = {}
    busy = 0
    waits = np.zeros(n_iter, dtype=float)
    abandoned = np.zeros(n_iter, dtype=bool)
    started = np.zeros(n_iter, dtype=bool)
    sequence = n_iter

    def start_waiting(now):
        nonlocal busy, sequence
        while busy < c and waiting:
            customer = waiting.popleft()
            record = queued.pop(customer, None)
            if record is None:
                continue
            arrival_time, _deadline = record
            waits[customer] = now - arrival_time
            started[customer] = True
            service = float(rng.choice(service_samples))
            heapq.heappush(events, (now + service, 0, sequence, "completion", customer))
            sequence += 1
            busy += 1

    while events:
        now, _priority, _seq, kind, customer = heapq.heappop(events)
        if kind == "completion":
            busy -= 1
            start_waiting(now)
        elif kind == "arrival":
            if busy < c:
                started[customer] = True
                service = float(rng.choice(service_samples))
                heapq.heappush(events, (now + service, 0, sequence, "completion", customer))
                sequence += 1
                busy += 1
            else:
                patience = float(rng.exponential(1 / patience_rate))
                deadline = now + patience
                queued[customer] = (now, deadline)
                waiting.append(customer)
                heapq.heappush(events, (deadline, 1, sequence, "abandon", customer))
                sequence += 1
        else:  # abandonment
            record = queued.pop(customer, None)
            if record is not None:
                arrival_time, deadline = record
                waits[customer] = max(0.0, deadline - arrival_time)
                abandoned[customer] = True
                start_waiting(now)

    p_wait = float(np.mean(waits > 0))
    p_abandon = float(np.mean(abandoned))
    p_sla = float(np.mean(waits > sla))
    batch_count = min(max(2, n_batches), n_iter)
    batches = np.array_split(np.arange(n_iter), batch_count)
    batch_mean_wait = np.array([waits[index].mean() for index in batches if len(index)])
    batch_abandon = np.array([abandoned[index].mean() for index in batches if len(index)])

    def normal_ci(values):
        if len(values) < 2:
            return [float(values[0]), float(values[0])]
        half_width = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
        return [float(values.mean() - half_width), float(values.mean() + half_width)]

    return {
        "mean_wait": float(waits.mean()),
        "p_wait": p_wait,
        "p_abandon": p_abandon,
        "p_sla_violation": p_sla,
        "wait_times": waits,
        "abandoned": abandoned,
        "started_service": started,
        "mean_wait_ci95": normal_ci(batch_mean_wait),
        "abandon_share_ci95": normal_ci(batch_abandon),
        "n_iter": n_iter,
        "n_batches": batch_count,
        "sla": sla,
    }



def run_piecewise_empirical_simulation(
    interval_data,
    service_samples_by_interval,
    c,
    interval_minutes,
    n_days,
    seed=42,
    n_bootstrap=500,
):
    """Simulate full operating days with piecewise rates and an empirical G.

    Arrivals are Poisson within each time bin. The queue carries across bins
    and is reset between operating days. ``c`` is either one number or one
    value per bin; when staffing drops, calls in service are finished and new
    services start only while fewer than c(t) agents are busy. Service times are bootstrapped from
    valid observed service durations by arrival bin; patience is exponential
    with the estimated bin-specific hazard supplied in interval_data.
    """
    import heapq
    from collections import deque

    if interval_minutes <= 0 or n_days < 1:
        raise ValueError("interval_minutes and n_days must be positive")
    bins = interval_data.reset_index(drop=True)
    n_bins = len(bins)
    if n_bins == 0:
        return []
    c_by_bin = np.broadcast_to(np.asarray(c, dtype=int), (n_bins,)).copy()
    if (c_by_bin < 1).any():
        raise ValueError("c must be >= 1 in every interval")
    rates = bins["lambda_per_min"].to_numpy(dtype=float)
    theta = bins["exponential_patience_rate_per_min"].to_numpy(dtype=float)
    positive_theta = theta[np.isfinite(theta) & (theta > 0)]
    global_theta = float(np.median(positive_theta)) if len(positive_theta) else 1 / 6
    theta = np.where(np.isfinite(theta) & (theta > 0), theta, global_theta)
    service_arrays = {}
    for index in range(n_bins):
        samples = np.asarray(service_samples_by_interval.get(index, []), dtype=float)
        samples = samples[np.isfinite(samples) & (samples > 0)]
        if len(samples) == 0:
            pooled = np.concatenate([v for v in service_samples_by_interval.values() if len(v)])
            samples = pooled[np.isfinite(pooled) & (pooled > 0)]
        if len(samples) == 0:
            raise ValueError("No valid empirical service durations available")
        service_arrays[index] = samples

    rng = np.random.default_rng(seed)
    interval_span = float(interval_minutes)
    day_wait_sums = np.zeros((n_days, n_bins), dtype=float)
    day_served_wait_sums = np.zeros((n_days, n_bins), dtype=float)
    day_served_counts = np.zeros((n_days, n_bins), dtype=np.int64)
    day_call_counts = np.zeros((n_days, n_bins), dtype=np.int64)
    day_abandon_counts = np.zeros((n_days, n_bins), dtype=np.int64)

    for day in range(n_days):
        events = []
        serial = 0
        customer_id = 0
        customer_bins = []
        arrival_times = []
        for bucket in range(n_bins):
            count = int(rng.poisson(max(0.0, rates[bucket]) * interval_span))
            for _ in range(count):
                arrival_times.append(bucket * interval_span + float(rng.uniform(0, interval_span)))
                customer_bins.append(bucket)
        order = np.argsort(arrival_times)
        arrivals = [(arrival_times[i], customer_bins[i]) for i in order]
        for arrival_time, bucket in arrivals:
            heapq.heappush(events, (arrival_time, 2, serial, "arrival", customer_id, bucket))
            serial += 1
            customer_id += 1

        # Staffing changes at bin boundaries: re-check the queue there.
        for bucket in range(1, n_bins):
            heapq.heappush(events, (bucket * interval_span, 0, serial, "shift", -1, bucket))
            serial += 1

        busy = 0
        waiting = deque()
        queued = {}

        def capacity(now):
            return c_by_bin[min(int(now // interval_span), n_bins - 1)]

        def start_next(now):
            nonlocal busy, serial
            while busy < capacity(now) and waiting:
                cid = waiting.popleft()
                record = queued.pop(cid, None)
                if record is None:
                    continue
                arrival_time, bucket, _deadline = record
                day_wait_sums[day, bucket] += now - arrival_time
                day_served_wait_sums[day, bucket] += now - arrival_time
                day_served_counts[day, bucket] += 1
                service = float(rng.choice(service_arrays[bucket]))
                heapq.heappush(events, (now + service, 0, serial, "completion", cid, bucket))
                serial += 1
                busy += 1

        while events:
            now, _priority, _serial, kind, cid, bucket = heapq.heappop(events)
            if kind == "completion":
                busy -= 1
                start_next(now)
            elif kind == "shift":
                start_next(now)
            elif kind == "arrival":
                day_call_counts[day, bucket] += 1
                if busy < capacity(now) and not waiting:
                    day_served_counts[day, bucket] += 1
                    service = float(rng.choice(service_arrays[bucket]))
                    heapq.heappush(events, (now + service, 0, serial, "completion", cid, bucket))
                    serial += 1
                    busy += 1
                else:
                    patience = float(rng.exponential(1 / theta[bucket]))
                    deadline = now + patience
                    queued[cid] = (now, bucket, deadline)
                    waiting.append(cid)
                    heapq.heappush(events, (deadline, 1, serial, "abandon", cid, bucket))
                    serial += 1
            else:
                record = queued.pop(cid, None)
                if record is not None:
                    arrival_time, bucket, deadline = record
                    day_wait_sums[day, bucket] += max(0.0, deadline - arrival_time)
                    day_abandon_counts[day, bucket] += 1
                    start_next(now)

    total_calls = day_call_counts.sum(axis=0)
    total_waits = day_wait_sums.sum(axis=0)
    total_abandons = day_abandon_counts.sum(axis=0)
    results = []
    for bucket in range(n_bins):
        if total_calls[bucket] == 0:
            results.append({
                "mean_wait": np.nan, "mean_wait_served": np.nan, "p_abandon": np.nan,
                "wait_ci95": [np.nan, np.nan], "wait_served_ci95": [np.nan, np.nan],
                "abandon_ci95": [np.nan, np.nan], "simulated_calls": 0,
            })
            continue
        boot_wait = np.empty(n_bootstrap)
        boot_served_wait = np.empty(n_bootstrap)
        boot_abandon = np.empty(n_bootstrap)
        for rep in range(n_bootstrap):
            chosen = rng.integers(0, n_days, size=n_days)
            count = day_call_counts[chosen, bucket].sum()
            served_count = day_served_counts[chosen, bucket].sum()
            boot_wait[rep] = day_wait_sums[chosen, bucket].sum() / count if count else np.nan
            boot_served_wait[rep] = (
                day_served_wait_sums[chosen, bucket].sum() / served_count
                if served_count else np.nan
            )
            boot_abandon[rep] = day_abandon_counts[chosen, bucket].sum() / count if count else np.nan
        results.append(
            {
                "mean_wait": float(total_waits[bucket] / total_calls[bucket]),
                "mean_wait_served": float(
                    day_served_wait_sums[:, bucket].sum() / day_served_counts[:, bucket].sum()
                ) if day_served_counts[:, bucket].sum() else np.nan,
                "wait_served_ci95": [
                    float(np.nanquantile(boot_served_wait, 0.025)),
                    float(np.nanquantile(boot_served_wait, 0.975)),
                ],
                "p_abandon": float(total_abandons[bucket] / total_calls[bucket]),
                "wait_ci95": [float(np.nanquantile(boot_wait, 0.025)), float(np.nanquantile(boot_wait, 0.975))],
                "abandon_ci95": [float(np.nanquantile(boot_abandon, 0.025)), float(np.nanquantile(boot_abandon, 0.975))],
                "simulated_calls": int(total_calls[bucket]),
            }
        )
    return results
