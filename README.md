# Inkling 2 Mini on one RTX 5090, with vLLM

> [!IMPORTANT]
> **Superseded by [VeriFLy Engine (`platform-q-ai/verifly`)](https://github.com/platform-q-ai/verifly).**
>
> All active development for Inkling 2 Mini on RTX 5090 has moved to **[platform-q-ai/verifly](https://github.com/platform-q-ai/verifly)** — featuring **Lean 4–verified Blackwell `sm_120a` kernels** (`1,757 GB/s` NVFP4 MoE, 98% of RTX 5090 GDDR7 peak), **`Q ≤ 16` 0-ULP Strict Tree Attention**, **`3s` scoped CUDAGraph capture**, and **bounded, self-healing Dynamic FLy** (`914 tok/s` `1s` coding @ `effort=0.2`, `1,445 tok/s` `8s`, `85.2%` MBPP+ Plus in `1.35×` less wall time, with an instant zero-restart `0-ULP` Exact `KL=0.00` toggle).
>
> This repository is kept for historical reference (Recipe V2). Please head to **[github.com/platform-q-ai/verifly](https://github.com/platform-q-ai/verifly)** for the latest engine, benchmarks, and quickstart.

![Inkling 2 Mini on one RTX 5090: ~1,040 tok/s total with 4 agents at 10k context (~800 at 90k), ~505 tok/s for one agent at 10k, 426 tok/s single stream on code, 344k context, ~450 W, ~65 °C, and the precision of every part](docs/inkling-mini-5090-v2.gif)

Recipe V2 results card: [still image](docs/inkling-mini-5090.png) · [MP4](docs/inkling-mini-5090-v2.mp4). Benchmarks for every figure are under [Results](#results).

A set of patches to [vLLM](https://github.com/vllm-project/vllm) that serves
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on a single RTX 5090 (32 GB), optimised for
long-running agentic tasks and coding. It keeps everything vLLM brings: concurrent requests, prefix caching, chunked prefill,
speculative decoding (the DFlash 2 drafter by default, or the built-in DSpark drafter) and the OpenAI-compatible API.

Our figures (temperature 1; each number's benchmark is under [Results](#results)):

- **Four concurrent coding agents at about 1,040 tok/s total with 10k tokens of context each**, about 800 at 90k.
- **One agent at 10k context: about 505 tok/s.** Short prompts: 426 / 489 / 363 tok/s on code / JSON / prose.
- **Context 344k tokens**, with a 474k-token KV pool.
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
- **Speculative decoding:** adaptive verification, with a verification threshold set by batch size (0.1 for one or
  two streams, up to 0.2 at four), and a 16k-token draft vocabulary for the DSpark drafter.
- **DFlash 2 drafter by default** ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2),
  5 layers, 7 drafts) on the same kernels: FP8 linears and context K/V, a drafter-only 4-bit copy of the candidate
  head, fused Triton norms, RoPE, conv and cache writes, split-KV draft attention (patches 52-62). It accepts more
  drafts than DSpark: +5% at four agents with 10k context, +8% for one agent, up to +33% on short JSON prompts
  (tables below). Greedy replies can differ from DSpark's on long outputs (a different drafter changes the
  verify-step shapes); `DRAFTER=dspark` serves the DSpark way.
- **Effort profiles** (see below).

## Precision

| part | precision |
|---|---|
| routed MoE experts | NVFP4 as shipped; layers 20–23 MXFP8 |
| attention projections (24 layers, qkv + output) | FP8 E4M3 weights, per-row scales; prefill activations FP8 per token, decode activations BF16 |
| LM head | FP8 E4M3 |
| DFlash 2 drafter, 5 layers: linears and context K/V | FP8 E4M3 |
| DFlash 2 candidate head (drafter-only copy of the LM head) | 4-bit, one BF16 scale per 128 weights |
| DSpark drafter (`DRAFTER=dspark`): 3 layers FP8 E4M3; 16,384-token draft head and Markov head | BF16 |
| embeddings, router, loop gates, norms, short convolutions | BF16 |
| KV cache | FP8 (DFlash 2's own cache BF16) |

## Results

RTX 5090 32 GB, CUDA 13, `max-num-seqs 4`, `max-num-batched-tokens 1024`, FP8 KV cache, the DFlash 2 drafter with 7
draft tokens. All speed figures are at temperature 1.0, Inkling's default sampling, not greedy decoding (greedy
usually accepts more drafts and runs faster). Accuracy is measured greedily, teacher-forced against the reference.
The "before" column is the first release (`7d07d71`, DSpark drafter) measured again on the same card with the same
scripts; its published figures were 340 / 330 / 253, ~920 and ~670.

The benchmarks:

- **Agents (E23):** four requests at once (or one), each a different slice of a real Rust codebase (no prefix
  shared) plus a coding task, at most 4,096 output tokens, server-default sampling. "Total, all 4 decoding" is the
  sum of the four streams' decode rates over the window where all four decode. "Warm" sends the same requests again
  with each stream's prompt cached, as in an ongoing agent session. 5 warm runs at 10k, 2 at 90k.
- **Short prompts (e21):** one request at a time: write a Rust module (code), a 40-record JSON array, an essay;
  effort 0, at most 2,048 tokens, 3 runs each. Decode tok/s = (tokens - 1) / (last chunk - first chunk).
- **bench_a:** short prompts at 1 and 4 streams, 1,024 tokens, 10 runs (4 at 4 streams).

| | before (DSpark) | now (DFlash 2) | DSpark now (`DRAFTER=dspark`) |
|---|---|---|---|
| 4 agents, ~10k context each, total tok/s, warm | 914 ± 21 | **1,041 ± 23** | 991 ± 12 |
| 4 agents, ~90k context each, total tok/s, warm | ~655 | **~800** | ~705 |
| 1 agent, ~10k context, tok/s | 399 ± 25 | **504 ± 25** | 466 ± 11 |
| short prompts, 1 stream (e21): code / JSON / prose | 340 / 380 / 250 | **426 / 489 / 363** | 389 / 414 / 293 |
| bench_a, 1 stream: code / JSON / prose | 337 / 336 / 251 | **401 / 534 / 363** | 387 / 401 / 293 |
| bench_a, 4 streams total: code / JSON / prose | – | **935 / 992 / 892** | 859 / 809 / 727 |

At four agents and 10k context each stream decodes at 206–307 tok/s (173–218 at 90k), and a warm request's first
token arrives in about 0.2 s (0.5 s at 90k). The card draws about 450 W and stays at or under 65 °C.

### Context

| | |
|---|---|
| prefill (60k-token prompt) | ~11k tok/s |
| KV pool | 474k tokens (DSpark: 423k) |
| max context | 344k tokens |

### Accuracy

Teacher-forced next-token agreement with the full-precision reference, over about 11,000 positions including one
57,556-token code prompt: **95.7%**. The reference's own run-to-run agreement is 96.4%, and the noise between runs is
about half a point. The decode changes alone don't change accuracy (96.5%); the difference comes from FP8 prefill.
Keeping BF16 for prefill (`E22_DENSE_FP8=1`) gives 96.1% at the cost of about 115k tokens of KV pool.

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
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir /path/to/Inkling-2-Mini-DFlash2  # next to the model dir
build/serve.sh /path/to/Inkling-2-Mini 8100      # serves on :8100 with the defaults above
DRAFTER=dspark build/serve.sh /path/to/Inkling-2-Mini 8100   # the built-in DSpark drafter instead
```

Each change can be turned off with an environment variable ([build/BUILD.md](build/BUILD.md)).

## Credits and licence

Apache-2.0 ([LICENSE](LICENSE)). This work builds on vLLM, Inkling 2 Mini by Thinking Machines Lab, inco.ai's
DFlash 2 drafter, ideas from Ingine and gr8, and was inspired by what Ash and Mia of TensorFold have shared. See [CREDITS.md](CREDITS.md) and
[NOTICE](NOTICE).
