"""Erlang-A calculations for the M/M/c+M queueing model."""

def analytical_erlang_a(lam, mu, c, theta, tail_tolerance=1e-12, max_states=100000):
    """Steady-state M/M/c+M (Erlang-A) metrics with exponential patience.

    ``theta`` is the abandonment hazard per minute. Unlike M/M/c, the model
    remains stable for positive patience hazard even when offered load exceeds
    nominal service capacity. ``wq_all`` is the mean time spent waiting by all
    arrivals, including customers who abandon, obtained by Little's law.
    """
    if lam <= 0 or mu <= 0 or c < 1 or theta <= 0:
        raise ValueError("lam, mu and theta must be positive, and c must be >= 1")

    weights = [1.0]
    weight = 1.0
    for n in range(1, max_states):
        death_rate = n * mu if n <= c else c * mu + (n - c) * theta
        weight *= lam / death_rate
        weights.append(weight)

        # Rescale periodically to avoid overflow while preserving ratios.
        if weight > 1e150:
            weights = [value / weight for value in weights]
            weight = 1.0

        if n > c:
            next_death = c * mu + (n + 1 - c) * theta
            next_ratio = lam / next_death
            if next_ratio < 1:
                remaining_tail_bound = weight * next_ratio / (1 - next_ratio)
                if remaining_tail_bound <= tail_tolerance * sum(weights):
                    break
    else:
        raise RuntimeError("Erlang-A stationary distribution did not converge")

    total = sum(weights)
    probabilities = [value / total for value in weights]
    p_wait = sum(probabilities[c:])
    lq = sum((n - c) * probabilities[n] for n in range(c + 1, len(probabilities)))
    abandonment_rate = theta * lq
    abandonment_probability = min(1.0, abandonment_rate / lam)
    served_rate = lam - abandonment_rate
    mean_wait_all = lq / lam

    # Exact conditional wait among served arrivals for FCFS exponential patience.
    # With k customers ahead, service completions and abandonments ahead move
    # the tagged arrival to state k-1; its own abandonment is absorbing.
    served_prob = [c * mu / (c * mu + theta)]
    served_wait_weight = [served_prob[0] / (c * mu + theta)]
    for k in range(1, max(0, len(probabilities) - c)):
        total_rate = c * mu + (k + 1) * theta
        down_rate = c * mu + k * theta
        down_probability = down_rate / total_rate
        served_prob.append(down_probability * served_prob[-1])
        served_wait_weight.append(
            served_prob[-1] / total_rate + down_probability * served_wait_weight[-1]
        )
    probability_served = sum(probabilities[:c])
    served_wait_numerator = 0.0
    for k, state_probability in enumerate(probabilities[c:]):
        probability_served += state_probability * served_prob[k]
        served_wait_numerator += state_probability * served_wait_weight[k]
    mean_wait_served = served_wait_numerator / probability_served if probability_served else float("inf")
    mean_busy_servers = sum(min(n, c) * probabilities[n] for n in range(len(probabilities)))

    return {
        "stable": True,
        "rho": round(lam / (c * mu), 4),
        "p_wait": round(p_wait, 6),
        "lq": round(lq, 6),
        "wq_all": round(mean_wait_all, 6),
        "wq_served": round(mean_wait_served, 6),
        "p_abandon": round(abandonment_probability, 6),
        "abandonment_rate": round(abandonment_rate, 6),
        "served_rate": round(served_rate, 6),
        "mean_busy_servers": round(mean_busy_servers, 6),
        "states_used": len(probabilities),
        "status": "Stable with abandonment",
    }

