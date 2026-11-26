# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM entrypoints/openai/chat_completion/serving.py (Apache-2.0, Copyright the vLLM project).
"""E22 effort profiles: OpenAI-style `reasoning_effort` low / medium / high -> Inkling 2 Mini.

Patches vLLM's chat-completions endpoint (entrypoints/openai/chat_completion/serving.py):

* before rendering: a request whose top-level `reasoning_effort` is exactly "low", "medium" or "high" and whose
  `chat_template_kwargs` does not set `reasoning_effort` itself gets `chat_template_kwargs.reasoning_effort` =
  0.2 / 0.7 / 0.99, and its top-level field is cleared (so vLLM's own effort plumbing cannot override it);
* once vLLM has resolved the request's max_tokens (the smaller of the client's limit and max_model_len - prompt):
  the ThinkNudge arguments for that profile (`think_nudge.domain.effort.effort_profile`) are added to
  `vllm_xargs`, unless the client already sent any `think_*` argument.

Explicit client settings always win (an explicit chat_template_kwargs.reasoning_effort beats a top-level profile word);
any other effort value is left exactly as before (allowlist).
  python3 -I patch_effort.py        (inside the image; fails unless each anchor occurs exactly once)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "entrypoints/openai/chat_completion/serving.py"

HELPERS = '''

# E22 effort profiles: see think_nudge.domain.effort.
from think_nudge.domain.effort import PROFILE_WORDS as _E22_PROFILE_WORDS
from think_nudge.domain.effort import TEMPLATE_EFFORT as _E22_TEMPLATE_EFFORT
from think_nudge.domain.effort import effort_profile as _e22_effort_profile


def _e22_take_effort_word(request):
    """The profile word this request asked for (and its template effort applied), or None."""
    word = request.reasoning_effort
    if not isinstance(word, str) or word not in _E22_PROFILE_WORDS:
        return None
    kwargs = dict(request.chat_template_kwargs or {})
    if "reasoning_effort" in kwargs:  # the client chose the template effort itself: that value wins
        request.reasoning_effort = None  # (stock vLLM would let the top-level word override it)
        return None
    kwargs["reasoning_effort"] = _E22_TEMPLATE_EFFORT[word]
    request.chat_template_kwargs = kwargs
    request.reasoning_effort = None
    return word


def _e22_apply_nudge(request, word, room):
    if word is None:
        return
    xargs = dict(request.vllm_xargs or {})
    if any(isinstance(k, str) and k.startswith("think_") for k in xargs):  # the client set the nudge itself
        return
    profile = _e22_effort_profile(word, int(room))
    assert profile is not None, word
    if profile.xargs:
        xargs.update(profile.xargs)
        request.vllm_xargs = xargs
    logger.info("e22 effort %s: room %d, template %s, nudge %s", word, room, profile.template_effort,
                profile.xargs or "server defaults")
'''

PATCHES = [
    (
        "class OpenAIServingChat(",
        HELPERS.lstrip("\n") + "\n\nclass OpenAIServingChat(",
    ),
    (
        "        tokenizer = self.renderer.tokenizer\n"
        "        assert tokenizer is not None\n"
        "        chat_template_kwargs = self._effective_chat_template_kwargs(request)\n",
        "        tokenizer = self.renderer.tokenizer\n"
        "        assert tokenizer is not None\n"
        "        _e22_word = _e22_take_effort_word(request)\n"
        "        chat_template_kwargs = self._effective_chat_template_kwargs(request)\n",
    ),
    (
        "            else:\n"
        "                sampling_params = request.to_sampling_params(\n"
        "                    max_tokens,\n",
        "            else:\n"
        "                _e22_apply_nudge(request, _e22_word, max_tokens)\n"
        "                sampling_params = request.to_sampling_params(\n"
        "                    max_tokens,\n",
    ),
]

text = PATH.read_text()
for old, new in PATCHES:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once in {PATH}: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22 effort profiles)")
