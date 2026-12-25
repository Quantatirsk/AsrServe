# Cohere MLX sources

Source: [ninehills/cohere-asr-mlx](https://github.com/ninehills/cohere-asr-mlx/tree/0fabd5f9246a0a0a834774249a06990d0c6c61d3), `0fabd5f9246a0a0a834774249a06990d0c6c61d3`, version 0.2.0. Copyright (c) 2026 Tao Yang. MIT; retain [LICENSE](LICENSE) in source and binary distributions, including Linux distributions containing the NumPy segmenter.

From `src/cohere_asr_opt/`:

- `features.py`, `metal_kernels.py`, `tokenizer.py`: unchanged. Only the native MLX feature path is selected (no SciPy dependency).
- `mlx_model.py`: cache path under a local SHA-verified revision directory; cache write failures are surfaced. AsrServe holds the interprocess lock around initialization. No changes to model math or Metal kernels.
- `segmenter.py` → `app/core/segmenter.py`: platform-independent, checks exact sample lengths at the DP endpoints and distributes fallback remainders without exceeding the backend cap.
- `engine.py` → `app/backends/mlx.py`: adapted the token construction and encode/batch decode loop only. One local 2B snapshot, Q8-Q6, per-clip results with EOS checks. No user-selectable presets, model download fallback, CLI, benchmark data, or second segmentation.

Update by fetching the full pinned source archive, checking its license, comparing the above files to the previous commit, reapplying the cache and segment modifications, and rerunning the shared tests plus real MLX short/long clip acceptance. Bump the quantization cache format version for any incompatible layout change.

No model weights are shipped here. The [Cohere Labs 2B weights](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [vLLM layout](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm) have their own Apache-2.0 license.
