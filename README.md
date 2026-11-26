# Inkling 2 Mini on one RTX 5090, with vLLM

![Inkling 2 Mini on one RTX 5090: 5.69 ms decode step, 344k context, ~670 tok/s total with 4 agents at 90k context, 340 tok/s single stream, ~430 W, ~65 °C, and the precision of every part](docs/inkling-mini-5090.png)

A set of patches to [vLLM](https://github.com/vllm-project/vllm) that serves
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on a single RTX 5090 (32 GB), optimised for
long-running agentic tasks and coding. It keeps everything vLLM brings: concurrent requests, prefix caching, chunked prefill,
DSpark speculative decoding and the OpenAI-compatible API.

Our figures:

- **Decode step 5.69 ms** single stream: 340 / 330 / 253 tok/s on code / JSON / prose.
- **Context 344k tokens**, with a 380k-token KV pool.
- **Four concurrent coding agents at about 670 tok/s total with 90k tokens of context each** (about 920 at 10k).
- **Accuracy:** the next token matches the full-precision reference 95.7% of the time (the reference's own
  run-to-run agreement is 96.4%).
- **Reasoning effort profiles** `low` / `medium` / `high`, which set Inkling's thinking effort and a thinking budget
  sized to the request.

`build/` has the Dockerfile and patches; `think_nudge/` has the thinking-budget logits processor.

## What changed

All changes are vLLM patches applied at image build time. Each one names the vLLM file it changes and has a switch
to turn it off ([build/BUILD.md](build/BUILD.md)).

- **FP8 dense layers and head.** The dense projections and LM head run in FP8 (per-channel weights, per-token
  activations), and their BF16 copies are freed. Prefill uses a Triton W8A8 GEMM, because the vLLM image has no sm_120
  FP8 CUTLASS kernel. The memory freed goes to the KV cache.
- **Decode kernels:**
  - split-K for the loop taps;
  - programmatic dependent launch (PDL) chained across kernels, with weight loads issued before each wait;
  - multi-segment GEMV (several projections in one launch);
  - tiled MoE;
  - split-KV local attention with an exact combine.
- **Speculative decoding:** adaptive verification (threshold 0.1) and a 16k-token draft vocabulary for the DSpark
  drafter.
- **Effort profiles** (see below).

## Precision

| part | precision |
|---|---|
| routed MoE experts | NVFP4 as shipped; layers 20–23 MXFP8 |
| attention projections (24 layers, qkv + output) | FP8 E4M3 weights, per-row scales; prefill activations FP8 per token, decode activations BF16 |
| LM head (shared with the drafter) | FP8 E4M3 |
| DSpark drafter, 3 layers: attention + MLP | FP8 E4M3 |
| drafter's 16,384-token draft head and Markov head | BF16 |
| embeddings, router, loop gates, norms, short convolutions | BF16 |
| KV cache | FP8 |

## Results

RTX 5090 32 GB, CUDA 13, `max-num-seqs 4`, `max-num-batched-tokens 1024`, FP8 KV cache, DSpark with 7 draft tokens.
All speed figures are at temperature 1.0, Inkling's default sampling, not greedy decoding (greedy usually accepts
more drafts and runs faster). Accuracy is measured greedily, teacher-forced against the reference.

### Single stream and context

| | |
|---|---|
| decode step | 5.69 ms |
| decode tok/s: code / JSON / prose | 340 / 330 / 253 |
| prefill | ~11k tok/s |
| KV pool | 380k tokens |
| max context | 344k tokens |

### Accuracy

Teacher-forced next-token agreement with the full-precision reference, over about 11,000 positions including one
57,556-token code prompt: **95.7%**. The reference's own run-to-run agreement is 96.4%, and the noise between runs is
about half a point. The decode changes alone don't change accuracy (96.5%); the difference comes from FP8 prefill.
Keeping BF16 for prefill (`E22_DENSE_FP8=1`) gives 96.1% at the cost of about 115k tokens of KV pool.

### Four concurrent coding streams

Four requests sent at once. Each has a different slice of a real Rust codebase plus a coding task, at most 4,096
output tokens, with no prefix shared between streams. "Warm" is the same requests again with each stream's prompt
cached, as in an ongoing agent session.

| context per stream | total tok/s, all 4 decoding | per stream | time to first token (warm) |
|---|---|---|---|
| ~10k | ~920 | 186–282 | 1.1 s |
| ~90k | ~670 | 147–196 | 2.7 s |

At 4 streams the card draws about 430 W and runs at about 65 °C.

On a short-prompt benchmark at 4 streams, each stream decodes 210 / 207 / 172 tok/s (code / JSON / prose).

## Reasoning effort

A request's top-level `reasoning_effort` picks a profile. "Room" is the request's output budget: the smaller of its
`max_tokens` and the context left after the prompt.

| `reasoning_effort` | Inkling template effort | thinking budget |
|---|---|---|
| `low` (and when unset) | 0.2 | the server's default soft nudge |
| `medium` | 0.7 | soft nudge from 33% of room, hard stop at 66% |
| `high` | 0.99 | no nudge, hard stop at 80% of room |

Explicit client settings win: a `chat_template_kwargs.reasoning_effort` value, or any `think_*` argument in
`vllm_xargs`, is used as sent. Any other effort value is passed through to vLLM unchanged.

## Build and run

See [build/BUILD.md](build/BUILD.md). In short:

```bash
build/build.sh                                   # builds the image on top of vllm-openai
build/serve.sh /path/to/Inkling-2-Mini 8100      # serves on :8100 with the defaults above
```

Each change can be turned off with an environment variable ([build/BUILD.md](build/BUILD.md)).

## Credits and licence

Apache-2.0 ([LICENSE](LICENSE)). This work builds on vLLM, Inkling 2 Mini by Thinking Machines Lab, ideas from
Ingine and gr8, and was inspired by what Ash and Mia of TensorFold have shared. See [CREDITS.md](CREDITS.md) and
[NOTICE](NOTICE).
