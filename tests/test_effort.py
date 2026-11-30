"""Effort profiles: an OpenAI `reasoning_effort` word -> Inkling's template effort and the nudge for that request.

USER 2026-11-26: low = 0.2 with the server's own nudge (unchanged); medium = 0.7 with the boost starting at 1/3 of
the request's room and the hard stop at 2/3; high = 0.99 with no boost and a hard cap at 80% of the room.
"""

import pytest

from think_nudge.domain.effort import PROFILE_WORDS, EffortProfile, effort_profile
from think_nudge.domain.policy import PolicyError, resolve_request, NudgeParams


def test_only_low_medium_high_are_profiles():
    assert PROFILE_WORDS == frozenset({"low", "medium", "high"})


@pytest.mark.parametrize("word", [None, "none", "minimal", "xhigh", "max", "LOW", "", "0.7"])
def test_any_other_effort_is_left_alone(word):
    assert effort_profile(word, 100_000) is None


def test_low_is_the_server_default_nudge():
    p = effort_profile("low", 300_000)
    assert p == EffortProfile(template_effort=0.2, xargs=None)


def test_medium_boost_from_a_third_to_a_hard_stop_at_two_thirds():
    p = effort_profile("medium", 300_000)
    assert p.template_effort == 0.7
    assert p.xargs["think_nudge"] == "on"
    assert p.xargs["think_cap"] == 200_000
    spec = dict(kv.split("=") for kv in p.xargs["think_end_boost"].split(","))
    assert int(spec["start"]) == 100_000 and spec["at"] == "pause"
    assert float(spec["base"]) == 6.0 and float(spec["max"]) == 18.0
    # the boost reaches its maximum exactly at the hard stop
    reached = float(spec["base"]) + float(spec["per1k"]) * (200_000 - 100_000) / 1000
    assert reached == pytest.approx(18.0, abs=1e-3)


def test_high_no_boost_cap_at_eighty_percent():
    p = effort_profile("high", 300_000)
    assert p.template_effort == 0.99
    assert p.xargs == {"think_nudge": "on", "think_end_boost": "off", "think_cap": 240_000}


@pytest.mark.parametrize("word", ["medium", "high"])
@pytest.mark.parametrize("room", [16_384, 344_064, 1_000, 9])
def test_profiles_resolve_through_the_policy(word, room):
    p = effort_profile(word, room)
    params = resolve_request(p.xargs, NudgeParams())
    assert params.enabled and 0 < params.cap < room
    if word == "medium":
        assert 0 < params.start < params.cap
    else:
        assert not params.boost_on


@pytest.mark.parametrize("word", ["low", "medium", "high"])
@pytest.mark.parametrize("room", [0, -5])
def test_room_below_one_is_refused(word, room):
    with pytest.raises(PolicyError):
        effort_profile(word, room)


@pytest.mark.parametrize("word", ["low", "medium", "high"])
@pytest.mark.parametrize("room", [1, 2])
def test_room_too_small_for_a_budget_keeps_the_template_effort_only(word, room):
    # max_tokens 1 or 2 is a valid request: it keeps its profile's template effort and gets no budget of its own.
    p = effort_profile(word, room)
    assert p == EffortProfile(template_effort={"low": 0.2, "medium": 0.7, "high": 0.99}[word], xargs=None)


def test_room_must_be_an_int():
    with pytest.raises(PolicyError):
        effort_profile("high", 1000.0)
