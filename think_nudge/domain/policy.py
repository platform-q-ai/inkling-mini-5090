"""The nudge policy: what a request's soft budget and hard cap are.

Pure Python, no torch and no vLLM, so it is importable anywhere (the vLLM
frontend validates request arguments with it).

Semantics, mirroring gr8's think-end boost (`--default-think-end-boost`) and
its `thinking_budget`:

* soft budget (`start`, `per1k`, `max`, plus `base` and `at`): while a thinking
  block is open and the response holds `n` thinking tokens, the think-end logit
  gains `min(max, base + per1k * (n - start) / 1000)` once `n > start`, before
  temperature and top-p. `base` (default 0) is a step added the moment the count
  passes `start`; with `base = 0` this is gr8's curve exactly. `at` gates the
  rows: `any` (default) every row; `newline` only rows whose previous token ends
  with a newline; `pause` rows after a newline or a sentence-ending token
  (`.`, `?`, `!`, `:`). `max == 0`, or both `per1k` and `base` 0, turns the
  boost off.
* hard cap (`cap`): when an open block reaches `cap` thinking tokens, the
  close sequence is forced (everything else masked), one token per step, and
  no new thinking block may open afterwards. `cap <= 0` turns the cap off.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Mapping

DEFAULT_START = 2000
DEFAULT_PER1K = 4.0
DEFAULT_MAX = 10.0
DEFAULT_CAP = 6144
DEFAULT_BASE = 0.0
# Row kinds, as bit flags of the row's previous token.
ROW_NEWLINE = 1
ROW_SENTENCE_END = 2
# `at` -> the row kinds it boosts (0 = every row).
AT_MASKS = {"any": 0, "newline": ROW_NEWLINE, "pause": ROW_NEWLINE | ROW_SENTENCE_END}
AT_VALUES = frozenset(AT_MASKS)

# Inkling-2 markers (see README "Delimiters").
DEFAULT_THINK_START = "<|content_thinking|>"
DEFAULT_THINK_END = "<|end_message|>"
DEFAULT_CLOSE = "<|end_message|><|message_model|>"

MAX_BOOST_LIMIT = 100.0

# Request keys (vllm_xargs / SamplingParams.extra_args). Allowlist: any other
# key with the `think_` prefix is refused, so a typo fails loudly.
KEY_SWITCH = "think_nudge"
KEY_BOOST = "think_end_boost"
KEY_CAP = "think_cap"
REQUEST_KEYS = frozenset({KEY_SWITCH, KEY_BOOST, KEY_CAP})
REQUEST_KEY_PREFIX = "think_"

ON_WORDS = frozenset({"on", "true", "1", "yes"})
OFF_WORDS = frozenset({"off", "false", "0", "no", "none"})

ENV_CONFIG = "THINK_NUDGE_CONFIG"
ENV_ENABLED = "THINK_NUDGE_ENABLED"
ENV_START = "THINK_NUDGE_START"
ENV_PER1K = "THINK_NUDGE_PER1K"
ENV_MAX = "THINK_NUDGE_MAX"
ENV_CAP = "THINK_NUDGE_CAP"
ENV_BASE = "THINK_NUDGE_BASE"
ENV_AT = "THINK_NUDGE_AT"
ENV_THINK_START = "THINK_NUDGE_THINK_START"
ENV_THINK_END = "THINK_NUDGE_THINK_END"
ENV_CLOSE = "THINK_NUDGE_CLOSE"
ENV_DEBUG = "THINK_NUDGE_DEBUG"

CONFIG_KEYS = frozenset(
    {"enabled", "start", "per1k", "max", "base", "at", "cap", "think_start", "think_end", "close"}
)


class PolicyError(ValueError):
    """A configuration or request argument is invalid."""


@dataclass(frozen=True)
class NudgeParams:
    """One request's resolved controls."""

    enabled: bool = True
    start: int = DEFAULT_START
    per1k: float = DEFAULT_PER1K
    max: float = DEFAULT_MAX
    cap: int = DEFAULT_CAP
    base: float = DEFAULT_BASE
    at: str = "any"

    def __post_init__(self) -> None:
        if not isinstance(self.start, int) or self.start < 0:
            raise PolicyError(f"start must be an integer >= 0, got {self.start!r}")
        if not (math.isfinite(self.per1k) and self.per1k >= 0):
            raise PolicyError(f"per1k must be a finite number >= 0, got {self.per1k!r}")
        if not (math.isfinite(self.max) and 0 <= self.max <= MAX_BOOST_LIMIT):
            raise PolicyError(f"max must be in [0, {MAX_BOOST_LIMIT}], got {self.max!r}")
        if not isinstance(self.cap, int):
            raise PolicyError(f"cap must be an integer, got {self.cap!r}")
        if not (math.isfinite(self.base) and 0 <= self.base <= MAX_BOOST_LIMIT):
            raise PolicyError(f"base must be in [0, {MAX_BOOST_LIMIT}], got {self.base!r}")
        if self.at not in AT_VALUES:
            raise PolicyError(f"at must be one of {sorted(AT_VALUES)}, got {self.at!r}")

    @property
    def boost_on(self) -> bool:
        return self.enabled and self.max > 0 and (self.per1k > 0 or self.base > 0)

    @property
    def cap_on(self) -> bool:
        return self.enabled and self.cap > 0

    @property
    def active(self) -> bool:
        """The processor touches this request's logits at all."""
        return self.boost_on or self.cap_on

    @property
    def at_mask(self) -> int:
        return AT_MASKS[self.at]

    def row_allowed(self, row_kind: int) -> bool:
        """Whether the gate lets a row whose previous token is `row_kind` boost."""
        return self.at_mask == 0 or bool(row_kind & self.at_mask)

    def boost_at(self, n: int, row_kind: int = ROW_NEWLINE | ROW_SENTENCE_END) -> float:
        """The think-end gain with `n` thinking tokens in the response, on a row
        whose previous token is of `row_kind` (bit flags)."""
        if not self.boost_on or n <= self.start:
            return 0.0
        if not self.row_allowed(row_kind):
            return 0.0
        return min(self.max, self.base + self.per1k * (n - self.start) / 1000.0)


@dataclass(frozen=True)
class Delimiters:
    """Marker strings; the adapter resolves them to token ids."""

    think_start: str = DEFAULT_THINK_START
    think_end: str = DEFAULT_THINK_END
    close: str = DEFAULT_CLOSE


@dataclass(frozen=True)
class ServerConfig:
    defaults: NudgeParams = NudgeParams()
    delimiters: Delimiters = Delimiters()
    debug: bool = False


@dataclass(frozen=True)
class TokenIds:
    """The resolved marker ids. `close[0]` is the think end."""

    think_start: int
    think_end: int
    close: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.close:
            raise PolicyError("the close sequence is empty")
        if self.close[0] != self.think_end:
            raise PolicyError("the close sequence must begin with the think-end token")
        markers = {self.think_start, self.think_end}
        if self.think_start == self.think_end:
            raise PolicyError("think start and think end must differ")
        if any(t in markers for t in self.close[1:]):
            raise PolicyError("the close sequence may hold a marker only as its first token")
        if any((not isinstance(t, int)) or t < 0 for t in (*markers, *self.close)):
            raise PolicyError("token ids must be non-negative integers")


# --- parsing helpers ---------------------------------------------------------


def _parse_switch(value: Any, what: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower()
        if word in ON_WORDS:
            return True
        if word in OFF_WORDS:
            return False
    raise PolicyError(f"{what} must be on/off (or 1/0), got {value!r}")


def _parse_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise PolicyError(f"{what} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text[:1] in "+-" else text
        if digits.isdigit():
            return int(text)
    raise PolicyError(f"{what} must be an integer, got {value!r}")


def _parse_float(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise PolicyError(f"{what} must be a number, got {value!r}")
    if isinstance(value, (int, float)):
        out = float(value)
    elif isinstance(value, str):
        try:
            out = float(value.strip())
        except ValueError:
            raise PolicyError(f"{what} must be a number, got {value!r}") from None
    else:
        raise PolicyError(f"{what} must be a number, got {value!r}")
    if not math.isfinite(out):
        raise PolicyError(f"{what} must be finite, got {value!r}")
    return out


def parse_at(value: Any, what: str) -> str:
    """`at`: `any`, `newline` or `pause`."""
    if isinstance(value, str) and value.strip().lower() in AT_VALUES:
        return value.strip().lower()
    raise PolicyError(f"{what} must be one of {sorted(AT_VALUES)}, got {value!r}")


BOOST_KEYS = ("start", "per1k", "max", "base", "at")


def parse_boost_spec(spec: Any, defaults: NudgeParams) -> NudgeParams:
    """gr8's spec string `start=S,per1k=P,max=M` (any subset), extended with
    `base=B` and `at=any|newline|pause`; or off."""
    if isinstance(spec, str) and spec.strip().lower() in OFF_WORDS:
        return replace(defaults, per1k=0.0, base=0.0)
    if not isinstance(spec, str) or not spec.strip():
        raise PolicyError(f"{KEY_BOOST} must be 'start=S,per1k=P,max=M[,base=B][,at=any|newline|pause]' or 'off', "
                          f"got {spec!r}")
    fields: dict[str, Any] = {}
    for part in spec.split(","):
        key, sep, raw = part.partition("=")
        key = key.strip()
        name = key
        if sep != "=" or key not in BOOST_KEYS or name in fields:
            raise PolicyError(f"{KEY_BOOST}: bad part {part!r} in {spec!r}")
        if key == "start":
            fields[name] = _parse_int(raw, f"{KEY_BOOST} start")
        elif key == "at":
            fields[name] = parse_at(raw, f"{KEY_BOOST} at")
        else:
            fields[name] = _parse_float(raw, f"{KEY_BOOST} {key}")
    return replace(defaults, **fields)


def parse_cap(value: Any) -> int:
    if isinstance(value, str) and value.strip().lower() in OFF_WORDS:
        return 0
    return _parse_int(value, KEY_CAP)


def resolve_request(extra_args: Mapping[str, Any] | None, defaults: NudgeParams) -> NudgeParams:
    """A request's controls: the server defaults, then its own overrides."""
    if extra_args is None:
        return defaults
    if not isinstance(extra_args, Mapping):
        raise PolicyError("extra_args must be a mapping")
    ours = {k: v for k, v in extra_args.items() if isinstance(k, str) and k.startswith(REQUEST_KEY_PREFIX)}
    unknown = sorted(set(ours) - REQUEST_KEYS)
    if unknown:
        raise PolicyError(f"unknown thinking-nudge argument(s) {unknown}; known: {sorted(REQUEST_KEYS)}")
    params = defaults
    if KEY_SWITCH in ours:
        params = replace(params, enabled=_parse_switch(ours[KEY_SWITCH], KEY_SWITCH))
    if KEY_BOOST in ours:
        params = parse_boost_spec(ours[KEY_BOOST], params)
    if KEY_CAP in ours:
        params = replace(params, cap=parse_cap(ours[KEY_CAP]))
    return params


def load_server_config(environ: Mapping[str, str] | None = None) -> ServerConfig:
    """Server defaults: built-ins, then the JSON file, then single env vars."""
    env = os.environ if environ is None else environ
    file_values: dict[str, Any] = {}
    path = env.get(ENV_CONFIG)
    if path:
        try:
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
        except (OSError, json.JSONDecodeError) as e:
            raise PolicyError(f"{ENV_CONFIG}={path}: {e}") from e
        if not isinstance(loaded, dict):
            raise PolicyError(f"{ENV_CONFIG}={path}: want a JSON object")
        unknown = sorted(set(loaded) - CONFIG_KEYS)
        if unknown:
            raise PolicyError(f"{ENV_CONFIG}={path}: unknown key(s) {unknown}")
        file_values = loaded

    def pick(file_key: str, env_key: str) -> Any:
        if env_key in env and env[env_key] != "":
            return env[env_key]
        return file_values.get(file_key)

    base = NudgeParams()
    fields: dict[str, Any] = {}
    raw = pick("enabled", ENV_ENABLED)
    if raw is not None:
        fields["enabled"] = _parse_switch(raw, "enabled")
    raw = pick("start", ENV_START)
    if raw is not None:
        fields["start"] = _parse_int(raw, "start")
    raw = pick("per1k", ENV_PER1K)
    if raw is not None:
        fields["per1k"] = _parse_float(raw, "per1k")
    raw = pick("max", ENV_MAX)
    if raw is not None:
        fields["max"] = _parse_float(raw, "max")
    raw = pick("cap", ENV_CAP)
    if raw is not None:
        fields["cap"] = parse_cap(raw)
    raw = pick("base", ENV_BASE)
    if raw is not None:
        fields["base"] = _parse_float(raw, "base")
    raw = pick("at", ENV_AT)
    if raw is not None:
        fields["at"] = parse_at(raw, "at")
    defaults = replace(base, **fields)

    delims = Delimiters(
        think_start=pick("think_start", ENV_THINK_START) or DEFAULT_THINK_START,
        think_end=pick("think_end", ENV_THINK_END) or DEFAULT_THINK_END,
        close=pick("close", ENV_CLOSE) or DEFAULT_CLOSE,
    )
    for name, value in (("think_start", delims.think_start), ("think_end", delims.think_end), ("close", delims.close)):
        if not isinstance(value, str) or not value:
            raise PolicyError(f"{name} must be a non-empty string")
    debug = _parse_switch(env.get(ENV_DEBUG, "0") or "0", ENV_DEBUG)
    return ServerConfig(defaults=defaults, delimiters=delims, debug=debug)
