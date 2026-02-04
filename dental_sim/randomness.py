from __future__ import annotations

import hashlib
from typing import Any

def _hash_to_u64(*parts: str) -> int:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], byteorder="big", signed=False)

def u01(*parts: str) -> float:
    """Deterministic U(0,1) from hashed parts."""
    x = _hash_to_u64(*parts)
    # map to [0,1)
    return (x % (10**12)) / float(10**12)

def bernoulli(p: float, *parts: str) -> bool:
    return u01(*parts) < max(0.0, min(1.0, p))

def sample_triangular(min_v: float, mode_v: float, max_v: float, *parts: str) -> float:
    """Deterministic triangular sample using inverse CDF with u01."""
    u = u01(*parts)
    c = (mode_v - min_v) / (max_v - min_v + 1e-12)
    if u < c:
        return min_v + (u * (max_v - min_v) * (mode_v - min_v)) ** 0.5
    else:
        return max_v - (((1 - u) * (max_v - min_v) * (max_v - mode_v)) ** 0.5)

def sample_mixture_triangular(components: list[dict], *parts: str) -> float:
    weights = [float(c["weight"]) for c in components]
    s = sum(weights) + 1e-12
    weights = [w/s for w in weights]
    u = u01(*parts, "mixpick")
    acc = 0.0
    idx = 0
    for i,w in enumerate(weights):
        acc += w
        if u <= acc:
            idx = i
            break
    c = components[idx]
    return sample_triangular(float(c["min"]), float(c["mode"]), float(c["max"]), *parts, f"tri{idx}")


def seed_int(*parts: str) -> int:
    """Deterministic 32-bit seed."""
    return _hash_to_u64(*parts) % (2**32)
