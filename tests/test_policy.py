import json

import pytest

from think_nudge.domain.policy import (
    DEFAULT_CLOSE,
    NudgeParams,
    PolicyError,
    TokenIds,
    load_server_config,
    resolve_request,
)

D = NudgeParams()


class TestDefaults:
    def test_match_the_glm_server(self):
        assert (D.start, D.per1k, D.max, D.cap, D.enabled) == (2000, 4.0, 10.0, 6144, True)

    def test_inkling_close_is_end_then_message_model(self):
        assert DEFAULT_CLOSE == "<|end_message|><|message_model|>"


class TestBoostCurve:
    def test_zero_until_past_start(self):
        assert D.boost_at(0) == 0.0
        assert D.boost_at(2000) == 0.0

    def test_linear_per_thousand(self):
        assert D.boost_at(2001) == pytest.approx(0.004)
        assert D.boost_at(2500) == pytest.approx(2.0)
        assert D.boost_at(4000) == pytest.approx(8.0)

    def test_capped_at_max(self):
        assert D.boost_at(4500) == pytest.approx(10.0)
        assert D.boost_at(10**6) == pytest.approx(10.0)

    def test_off_when_per1k_or_max_is_zero_or_disabled(self):
        assert NudgeParams(per1k=0).boost_at(5000) == 0.0
        assert NudgeParams(max=0).boost_at(5000) == 0.0
        assert NudgeParams(enabled=False).boost_at(5000) == 0.0


class TestRequestOverrides:
    def test_none_takes_defaults(self):
        assert resolve_request(None, D) == D
        assert resolve_request({}, D) == D

    def test_switch_off(self):
        for off in ("off", "OFF", 0, "0", "false", False):
            p = resolve_request({"think_nudge": off}, D)
            assert not p.active, off

    def test_switch_on_keeps_defaults(self):
        assert resolve_request({"think_nudge": "on"}, D) == D

    def test_boost_spec_partial(self):
        p = resolve_request({"think_end_boost": "start=100,per1k=8"}, D)
        assert (p.start, p.per1k, p.max, p.cap) == (100, 8.0, 10.0, 6144)

    def test_boost_off_keeps_cap(self):
        p = resolve_request({"think_end_boost": "off"}, D)
        assert not p.boost_on and p.cap_on and p.active

    def test_cap_override_and_off(self):
        assert resolve_request({"think_cap": 512}, D).cap == 512
        assert resolve_request({"think_cap": "1024"}, D).cap == 1024
        p = resolve_request({"think_cap": "off"}, D)
        assert not p.cap_on and p.boost_on

    def test_cap_only(self):
        p = resolve_request({"think_end_boost": "off", "think_cap": 300}, D)
        assert p.cap_on and not p.boost_on

    def test_other_extra_args_are_ignored(self):
        assert resolve_request({"kv_transfer_params": {"x": 1}}, D) == D

    @pytest.mark.parametrize(
        "args",
        [
            {"think_capp": 5},
            {"think_nudge": "maybe"},
            {"think_end_boost": "start=1,start=2"},
            {"think_end_boost": "begin=5"},
            {"think_end_boost": "start=-1"},
            {"think_end_boost": "max=1000"},
            {"think_end_boost": "per1k=nan"},
            {"think_end_boost": ""},
            {"think_end_boost": 5},
            {"think_cap": 1.5},
            {"think_cap": True},
            {"think_cap": "lots"},
        ],
    )
    def test_bad_values_are_refused(self, args):
        with pytest.raises(PolicyError):
            resolve_request(args, D)


class TestServerConfig:
    def test_builtin_defaults(self):
        cfg = load_server_config({})
        assert cfg.defaults == D and not cfg.debug

    def test_env_overrides(self):
        cfg = load_server_config(
            {"THINK_NUDGE_START": "1000", "THINK_NUDGE_PER1K": "2", "THINK_NUDGE_MAX": "5", "THINK_NUDGE_CAP": "0"}
        )
        assert (cfg.defaults.start, cfg.defaults.per1k, cfg.defaults.max) == (1000, 2.0, 5.0)
        assert not cfg.defaults.cap_on

    def test_json_file_then_env_wins(self, tmp_path):
        f = tmp_path / "nudge.json"
        f.write_text(json.dumps({"start": 300, "cap": 900, "close": "<|end_message|>"}))
        cfg = load_server_config({"THINK_NUDGE_CONFIG": str(f), "THINK_NUDGE_CAP": "1200"})
        assert (cfg.defaults.start, cfg.defaults.cap) == (300, 1200)
        assert cfg.delimiters.close == "<|end_message|>"

    def test_json_unknown_key_refused(self, tmp_path):
        f = tmp_path / "nudge.json"
        f.write_text(json.dumps({"strat": 300}))
        with pytest.raises(PolicyError):
            load_server_config({"THINK_NUDGE_CONFIG": str(f)})

    def test_missing_file_refused(self, tmp_path):
        with pytest.raises(PolicyError):
            load_server_config({"THINK_NUDGE_CONFIG": str(tmp_path / "nope.json")})

    def test_globally_disabled(self):
        assert not load_server_config({"THINK_NUDGE_ENABLED": "off"}).defaults.active


class TestTokenIds:
    def test_inkling(self):
        TokenIds(think_start=200008, think_end=200010, close=(200010, 200001))

    @pytest.mark.parametrize(
        "kw",
        [
            dict(think_start=1, think_end=2, close=()),
            dict(think_start=1, think_end=2, close=(3, 2)),
            dict(think_start=1, think_end=2, close=(2, 1)),
            dict(think_start=2, think_end=2, close=(2,)),
            dict(think_start=-1, think_end=2, close=(2,)),
        ],
    )
    def test_invalid(self, kw):
        with pytest.raises(PolicyError):
            TokenIds(**kw)


class TestBaseAndAt:
    def test_defaults_keep_gr8_semantics(self):
        assert (D.base, D.at) == (0.0, "any")

    def test_base_is_a_step_at_start_then_the_ramp(self):
        p = NudgeParams(start=2000, per1k=4, max=20, base=10)
        assert p.boost_at(2000) == 0.0
        assert p.boost_at(2001) == pytest.approx(10.004)
        assert p.boost_at(3000) == pytest.approx(14.0)
        assert p.boost_at(10**6) == pytest.approx(20.0)

    def test_base_alone_turns_the_boost_on(self):
        p = NudgeParams(start=100, per1k=0, max=8, base=8)
        assert p.boost_on and p.boost_at(101) == pytest.approx(8.0)

    def test_at_newline_gates_rows(self):
        p = NudgeParams(start=0, per1k=1000, max=5, at="newline")
        assert p.boost_at(10, row_kind=0) == 0.0
        assert p.boost_at(10, row_kind=2) == 0.0
        assert p.boost_at(10, row_kind=1) == pytest.approx(5.0)

    def test_at_pause_takes_newlines_and_sentence_ends(self):
        p = NudgeParams(start=0, per1k=1000, max=5, at="pause")
        assert [p.boost_at(10, row_kind=k) for k in (0, 1, 2, 3)] == [0.0, 5.0, 5.0, 5.0]

    def test_at_any_boosts_every_row(self):
        assert NudgeParams(start=0, per1k=1000, max=5).boost_at(10, row_kind=0) == pytest.approx(5.0)

    def test_spec_parses_base_and_at(self):
        p = resolve_request({"think_end_boost": "start=1500,per1k=4,max=22,base=12,at=newline"}, D)
        assert (p.start, p.per1k, p.max, p.base, p.at) == (1500, 4.0, 22.0, 12.0, "newline")
        assert resolve_request({"think_end_boost": "at=any"}, p).at == "any"
        assert resolve_request({"think_end_boost": "at=pause"}, p).at == "pause"

    def test_boost_off_clears_base(self):
        p = resolve_request({"think_end_boost": "off"}, NudgeParams(base=12))
        assert not p.boost_on

    def test_env(self):
        cfg = load_server_config({"THINK_NUDGE_BASE": "12", "THINK_NUDGE_AT": "pause"})
        assert (cfg.defaults.base, cfg.defaults.at) == (12.0, "pause")

    @pytest.mark.parametrize("spec", ["base=-1", "base=500", "at=paragraph", "at=1", "base=1,base=2"])
    def test_bad(self, spec):
        with pytest.raises(PolicyError):
            resolve_request({"think_end_boost": spec}, D)
