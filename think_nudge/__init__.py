"""vllm-think-nudge: a soft thinking budget and a hard thinking cap for vLLM.

Layers (dependencies point inward):

* `think_nudge.domain`      - the policy and the thinking state machine (pure Python)
* `think_nudge.application` - the batch engine: per-slot tables, one step (torch)
* `think_nudge.adapters`    - backends (reference, triton) and the vLLM processor

vLLM loads `think_nudge.adapters.vllm_processor:ThinkNudge`.
"""

__version__ = "0.1.0"
