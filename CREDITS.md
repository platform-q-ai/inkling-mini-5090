# Credits

This work stands on other people's. Thank you.

- **[vLLM](https://github.com/vllm-project/vllm)** (Apache-2.0). Everything here is a set of patches to vLLM and its
  Inkling 2 support: the batching, paged KV cache, chunked prefill, prefix caching, speculative decoding and the
  OpenAI-compatible server are all vLLM's.
- **[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**, for Inkling 2 Mini and its
  DSpark drafter (Apache-2.0).
- **[inco.ai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)**, for the DFlash 2 drafter for Inkling 2 Mini
  (Apache-2.0), and **[DFlash](https://github.com/z-lab/dflash)** by z-lab, the block-diffusion drafting method it
  builds on. vLLM's DFlash 2 support runs it; our patches 52-62 move it onto this repo's kernels.
- **Ingine**, by satellitedown
  ([inkling-2-mini-abliterated-ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine),
  Apache-2.0), a custom CUDA engine for Inkling 2 Mini on one RTX 5090. Profiling its decode step next to ours showed
  where vLLM's time went, and several of our kernels follow its ideas: issuing weight loads before the PDL wait,
  one launch for several projections (multi-segment GEMV), a single-kernel loop message-gate chain, the conv/mix
  layout and prefetching the expert down-projection. No Ingine code is copied; each file says which idea it follows.
- **[gr8](https://github.com/kindlingai/gr8)**, whose think-end boost and thinking budget ThinkNudge's soft budget
  follows.
- **Ash and Mia of TensorFold**: this work was inspired by what they have shared and talked about, including Mia's
  DFlash 2 recipe for Inkling.
- **[Triton](https://github.com/triton-lang/triton)**, which the FP8 prefill and several decode kernels are written in,
  and **NVIDIA Nsight Systems**, used for the profiles.
