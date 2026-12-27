"""Erlang-C calculations for the M/M/c queueing model."""
from math import factorial


def erlang_c(c, a):
    """
    Формула Ерланга-C: ймовірність що заявка потрапить у чергу.
    
    Parameters:
        c — кількість серверів
        a — навантаження системи (a = lambda/mu)
    Returns:
        P(wait) — ймовірність очікування в черзі
    """
    rho = a / c
    if rho >= 1:
        return 1.0

    sum_terms = sum((a ** n) / factorial(n) for n in range(c))
    last_term  = (a ** c) / (factorial(c) * (1 - rho))
    p0 = 1.0 / (sum_terms + last_term)
    return last_term * p0


def analytical_mmc(lam, mu, c):
    """
    Аналітичний розв'язок моделі M/M/c за формулами Ерланга і законом Літтла.

    Parameters:
        lam — інтенсивність потоку заявок (заявок/хв)
        mu  — інтенсивність обслуговування (заявок/хв/сервер)
        c   — кількість серверів

    Returns dict з усіма метриками системи.
    """
    a   = lam / mu
    rho = lam / (c * mu)

    if rho >= 1:
        return {
            "stable":  False,
            "rho":     rho,
            "a":       a,
            "p0":      0,
            "p_wait":  1,
            "lq":      float("inf"),
            "l":       float("inf"),
            "wq":      float("inf"),
            "w":       float("inf"),
            "status":  "Critical",
        }

    p_wait = erlang_c(c, a)

    # Середня довжина черги (Gross et al., 2008)
    lq = p_wait * rho / (1 - rho)

    # Закон Літтла: Wq = Lq/lambda, W = Wq + 1/mu (Little, 1961)
    wq = lq / lam
    w  = wq + 1 / mu
    l  = lq + a

    # Ймовірність порожньої системи
    sum_terms = sum((a ** n) / factorial(n) for n in range(c))
    last_term  = (a ** c) / (factorial(c) * (1 - rho))
    p0 = 1.0 / (sum_terms + last_term)

    # Умовна класифікація стану за коефіцієнтом завантаження. Пороги 0.7/0.9
    # обрані автором для наочності й не є стандартом теорії черг.
    if rho < 0.7:
        status = "Stable"
    elif rho < 0.9:
        status = "Busy"
    else:
        status = "Critical"

    return {
        "stable":  True,
        # Значення не округлюються: округлення лише під час виведення.
        "rho":     rho,
        "a":       a,
        "p0":      p0,
        "p_wait":  p_wait,
        "lq":      lq,
        "l":       l,
        "wq":      wq,
        "w":       w,
        "status":  status,
    }


