"""Time decay scoring: exponential decay with configurable half-life."""
import math
from datetime import datetime, timezone
from typing import Optional

from config import get_settings

_settings = get_settings()


def time_decay_score(
    base_score: float,
    chunk_ts: Optional[datetime],
    half_life_hours: Optional[float] = None,
    now: Optional[datetime] = None,
) -> float:
    """Apply exponential decay: recent chunks get higher score. half_life in hours."""
    if chunk_ts is None:
        return base_score
    half_life_hours = half_life_hours or _settings.time_decay_halflife_hours
    now = now or datetime.now(timezone.utc)
    if chunk_ts.tzinfo is None:
        chunk_ts = chunk_ts.replace(tzinfo=timezone.utc)
    delta_hours = (now - chunk_ts).total_seconds() / 3600.0
    decay = math.exp(-delta_hours * (math.log(2) / half_life_hours))
    return base_score * (0.5 + 0.5 * decay)
