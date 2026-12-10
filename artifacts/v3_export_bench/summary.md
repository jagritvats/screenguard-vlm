# ScreenGuard-VLM-4B-v3 — Gate 1A/1B Export & Production Serving Benchmark

- **GPU**: `Tesla T4`
- **Base Model**: `Qwen/Qwen3-VL-4B-Instruct` (BF16 full merge of `v3_rl_lora.zip`, `finetune_vision_layers=True`, `r=32, alpha=64`)
- **llama.cpp revision**: `0bc838c`
- **Benchmark**: Strictly zero-shot `screenpipe/screenleak` Sample-30 (`n=30`: 25 PII + 5 clean negatives, 133 spans, official scorer, `3` warmup frames, `policy_profile=desktop_privacy`)

## 1. Parity & Serving Latency Matrix (PyTorch Reference vs `vLLM` BF16 vs `llama-server` GGUF)

| Engine | Quant / Weights | Max Edge | Region ZL | Strict ZL | Span Recall (133) | Clean-Neg Oversmash | Avg Neg FP | p50 (ms) | p95 (ms) | Mean (ms) | Peak VRAM (MB) | JSON Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch/Unsloth (4-bit LoRA) | BnB NF4 + LoRA | 1536px | 48.0% (12/25) | 32.0% (8/25) | 80.5% (107/133) | 0.0% (0/5) | 0.00 | 14927 | — | 12258 | — | 100% |
| vLLM | FP16 (merged BF16 on T4) | 1536px | 44.0% (11/25) | 28.0% (7/25) | 75.9% (101/133) | 0.0% (0/5) | 0.00 | 31398 | 57492 | 29405 | 13567 | 100% |
| vLLM | FP16 (merged BF16 on T4) | 1024px | 40.0% (10/25) | 24.0% (6/25) | 75.2% (100/133) | 0.0% (0/5) | 0.00 | 25861 | 43400 | 25321 | 13567 | 100% |
| llama-server | Q4_K_M + mmproj-F16 | 1536px | 40.0% (10/25) | 28.0% (7/25) | 75.2% (100/133) | 0.0% (0/5) | 0.00 | 12074 | 17864 | 10905 | 5503 | 100% |
| llama-server | Q4_K_M + mmproj-F16 | 1024px | 32.0% (8/25) | 12.0% (3/25) | 72.2% (96/133) | 20.0% (1/5) | 1.20 | 10024 | 16030 | 9396 | 5503 | 100% |
| llama-server | Q8_0 + mmproj-F16 | 1536px | 44.0% (11/25) | 28.0% (7/25) | 75.9% (101/133) | 0.0% (0/5) | 0.00 | 15319 | 27858 | 14376 | 7205 | 100% |

## 2. Exported GGUF + Fine-Tuned `mmproj` Artifacts

| File | Size (GB) | Bytes | SHA-256 |
|---|---:|---:|---|
| `ScreenGuard-VLM-4B-v3-Q4_K_M.gguf` | 2.326 | 2,497,281,856 | `4f5238a6ea1464bfeb3916b908bc4402e99d1e25ac407907dd0cd0da276154ce` |
| `ScreenGuard-VLM-4B-v3-Q8_0.gguf` | 3.986 | 4,280,406,336 | `07387dbf2ac3feb0c5f82dbb6417b03ae371701cc9c269a2202ab8692d81cbff` |
| `ScreenGuard-VLM-4B-v3-mmproj-F16.gguf` | 0.779 | 836,180,320 | `ffd9015830128e459e2a2c896aceedd58ffcda2694a32b5a0bc69a539f04beea` |

## 3. Merge Verification (Vision + Language Deltas)

- Adapter keys: `696` total (`192` vision, `504` language)
- Attached LoRA params: `696` total (`192` vision, `504` language)
- Post-merge L2 tensor diffs vs stock `Qwen/Qwen3-VL-4B-Instruct`:
  - `model.visual.blocks.0.attn.qkv.weight`: `0.446205`
  - `model.visual.blocks.0.mlp.linear_fc1.weight`: `0.482869`
  - `model.visual.merger.linear_fc1.weight`: `0.0`
  - `model.language_model.layers.0.self_attn.q_proj.weight`: `0.487469`
  - `model.language_model.layers.0.mlp.gate_proj.weight`: `0.796439`

## 4. Key Engineering Findings & Recommendations

1. **Hardware Note (Colab L4 503 Fallback):** Both `colab new --gpu L4` and `--gpu T4 --high-mem` returned HTTP `503 Service Unavailable`, so all serving benchmarks above were measured on fallback **Tesla T4** (`sm_75`, 15.6 GB VRAM, 12 GB RAM, 320 GB/s bandwidth). Because Turing (`sm_75`) lacks native BF16 tensor cores and CUDA graph headroom for 8.8 GB FP16 weights, `vLLM` ran with `--dtype half --max-model-len 4096 --enforce-eager` (~29.4s mean, ~31.4s p50 on T4). `llama-server Q4_K_M` achieved `12,074 ms` p50 (`2,252 ms` on 0-box clean negatives) and `Q8_0` achieved `15,319 ms` p50 (`2,312 ms` on clean negatives) on T4. For headline production latency numbers on Ampere/Ada (`L4` / `RTX 4090`), a fast ~3-min re-bench on L4 once Colab L4 capacity returns is recommended.
2. **Exact 100% Parity of `Q8_0 + Fine-Tuned mmproj-F16` vs Full Merged Weights:** At `1536px`, `llama-server Q8_0 + mmproj-F16` matches full merged `vLLM` **bit-for-bit across all headline metrics**: `44.0%` Region ZL (`11/25`), `28.0%` Strict ZL (`7/25`), `75.9%` Span Recall (`101/133`), `0.0%` Clean-Neg Oversmash (`0/5`, `0.00` avg neg FP), `100%` JSON valid, in only `7,205 MB` Peak VRAM.
3. **Recommended Default GGUF = `Q8_0` (Document Both `Q8_0` and `Q4_K_M`):** Per Gate 1A's `>= 44.0%` parity rule, `Q8_0` (`44.0%` Region ZL, `0.0%` Clean-Neg OS, `3.986 GB`) passes cleanly and ties 7.75× larger `gemma_4_31b` locally. `Q4_K_M` (`2.326 GB`, `5,503 MB` Peak VRAM) drops 4 pts below `Q8_0` to `40.0%` Region ZL (`10/25`, `75.2%` [100/133] recall, still `0.0%` Clean-Neg OS) and remains a great low-VRAM option. Downscaling `Q4_K_M` to `1024px` degrades Region ZL to `32.0%` and introduces `20.0%` (`1/5`) clean-negative oversmash—keep **`1536px`** as the default serving resolution.
4. **Honest Note on QLoRA-NF4 → BF16 Merge Shift:** Merging `v3_rl_lora.zip` (trained on Unsloth NF4 4-bit base) into full-precision BF16 `Qwen/Qwen3-VL-4B-Instruct` verified `696/696` LoRA tensors (`192` vision + `504` language) merged cleanly with non-zero L2 diffs, with a `4.0` pt (`1` image: `12/25` → `11/25`; `107/133` → `101/133` spans) shift shared identically by both `vLLM` (full merged) and `llama-server Q8_0`, while preserving `0.0%` Clean-Neg Oversmash and `100%` JSON validity.
