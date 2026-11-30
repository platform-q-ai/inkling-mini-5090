"""Effort profiles: what an OpenAI-style `reasoning_effort` word means for Inkling 2 Mini.

Pure Python (no torch, no vLLM): the vLLM frontend calls `effort_profile` once a request's room is known and puts
the result into the request (template effort + nudge `vllm_xargs`), before the request reaches the worker.

USER 2026-11-26:
* `low`    -> template effort 0.2, the server's own nudge defaults (the served profile until now).
* `medium` -> template effort 0.7, think-end boost from 1/3 of the request's room, ramping to its maximum at
              2/3, where the hard cap closes thinking (the Apex shape).
* `high`   -> template effort 0.99, no boost, hard cap at 80% of the room.

"Room" is the most tokens this request may generate: vLLM's resolved max_tokens, i.e. the smaller of the
client's max_tokens and (max_model_len - prompt tokens).

Allowlist: only the three words above are profiles; every other value (None, "none", "xhigh", numbers, other
casings) returns None and the request is left exactly as it came.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from think_nudge.domain.policy import PolicyError

MEDIUM_START_FRACTION = (1, 3)
MEDIUM_CAP_FRACTION = (2, 3)
HIGH_CAP_FRACTION = (4, 5)
MEDIUM_BOOST_BASE = 6.0
MEDIUM_BOOST_MAX = 18.0
MIN_ROOM = 3  # medium needs 0 < start < cap < room


@dataclass(frozen=True)
class EffortProfile:
    template_effort: float
    xargs: dict[str, Any] | None  # None: keep the server's nudge defaults


TEMPLATE_EFFORT = {"low": 0.2, "medium": 0.7, "high": 0.99}
PROFILE_WORDS = frozenset(TEMPLATE_EFFORT)


def _frac(room: int, f: tuple[int, int]) -> int:
    return room * f[0] // f[1]


def effort_profile(word: Any, room: Any) -> EffortProfile | None:
    """The profile for `word`, sized to a request that may generate `room` tokens; None if `word` is not one."""
    if not isinstance(word, str) or word not in PROFILE_WORDS:
        return None
    if not isinstance(room, int) or isinstance(room, bool):
        raise PolicyError(f"room must be an integer, got {room!r}")
    if room < 1:
        raise PolicyError(f"room must be at least 1 token, got {room}")
    effort = TEMPLATE_EFFORT[word]
    if word == "low" or room < MIN_ROOM:
        # low keeps the server's nudge; a request too short for a budget (max_tokens 1 or 2) gets none of its own.
        return EffortProfile(template_effort=effort, xargs=None)
    if word == "medium":
        start = max(1, _frac(room, MEDIUM_START_FRACTION))
        cap = max(start + 1, _frac(room, MEDIUM_CAP_FRACTION))
        assert 0 < start < cap < room, (start, cap, room)
        per1k = round((MEDIUM_BOOST_MAX - MEDIUM_BOOST_BASE) / ((cap - start) / 1000), 6)
        spec = f"start={start},per1k={per1k},max={MEDIUM_BOOST_MAX},base={MEDIUM_BOOST_BASE},at=pause"
        return EffortProfile(template_effort=effort,
                             xargs={"think_nudge": "on", "think_end_boost": spec, "think_cap": cap})
    assert word == "high", word
    cap = max(1, _frac(room, HIGH_CAP_FRACTION))
    assert 0 < cap < room, (cap, room)
    return EffortProfile(template_effort=effort, xargs={"think_nudge": "on", "think_end_boost": "off", "think_cap": cap})
