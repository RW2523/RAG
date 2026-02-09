"""Unit tests for time decay."""
from datetime import datetime, timezone, timedelta

from rag.retrieval.time_decay import time_decay_score


def test_time_decay_recent_higher():
    now = datetime.now(timezone.utc)
    recent = now - timedelta(hours=1)
    old = now - timedelta(hours=48)
    s_recent = time_decay_score(1.0, recent, half_life_hours=24, now=now)
    s_old = time_decay_score(1.0, old, half_life_hours=24, now=now)
    assert s_recent > s_old


def test_time_decay_none_ts_returns_base():
    assert time_decay_score(0.5, None) == 0.5
