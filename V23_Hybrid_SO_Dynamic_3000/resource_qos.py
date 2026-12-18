"""CPU / MEM resource quality: peak score 1.0 at utilization=80%."""


def utilization_quality(u: float, target: float = 0.8) -> float:
    """Piecewise-linear quality: 0%->0, 80%->1, 100%->0."""
    if not 0.0 < target < 1.0:
        raise ValueError("target must be between 0 and 1")
    u = float(u)
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if u <= target:
        return u / target
    return (1.0 - u) / (1.0 - target)
