import numpy as np


STATS = {
    "mean": np.mean,
    "median": np.median,
}


def bootstrap_ci(values, n_boot=1000, confidence=0.95, stat="mean", seed=None):

    if stat not in STATS:
        raise ValueError(f"Неизвестная статистика: {stat}")
    data = np.asarray(values, dtype=float)
    n = len(data)
    if n < 2:
        raise ValueError("Для бутстрэпа нужно минимум 2 наблюдения")
    if not 0 < confidence < 1:
        raise ValueError("Уровень доверия должен быть между 0 и 1")

    func = STATS[stat]
    rng = np.random.default_rng(seed)

    estimates = np.empty(n_boot)
    for b in range(n_boot):
        sample = data[rng.integers(0, n, size=n)]
        estimates[b] = func(sample)

    alpha = (1 - confidence) / 2
    low, high = np.quantile(estimates, [alpha, 1 - alpha])

    return {
        "n": n,
        "stat": float(func(data)),
        "low": float(low),
        "high": float(high),
        "se": float(estimates.std(ddof=1)),
        "estimates": estimates,
    }


def histogram(estimates, bins=20):
    """Гистограмма для отрисовки: список (левая граница, правая граница, доля от максимума, счётчик)."""
    counts, edges = np.histogram(estimates, bins=bins)
    top = counts.max() or 1
    return [
        {"lo": float(edges[i]), "hi": float(edges[i + 1]),
         "h": round(100 * counts[i] / top), "count": int(counts[i])}
        for i in range(len(counts))
    ]
