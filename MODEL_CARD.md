---
license: apache-2.0
base_model: Qwen/Qwen3-VL-4B-Instruct
library_name: peft
pipeline_tag: image-text-to-text
language:
  - en
tags:
  - qwen3-vl
  - vision-language
  - pii-redaction
  - privacy
  - computer-use
  - screenleak
  - rlvr
  - grpo
  - bounding-box
---

# ScreenGuard-VLM-4B-v3

A local 4B vision-language model for detecting secrets and PII on desktop screenshots. It takes a policy profile, returns tight `[0..1000]` bounding boxes as JSON, and labels each span with a typed placeholder (`[[API_KEY#1]]`, `[[EMAIL#1]]`) so downstream tools can redact and restore values locally.

Fine-tuned from [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) with vision+language LoRA SFT (`r=32, lora_alpha=64`, `finetune_vision_layers=True`, `finetune_language_layers=True`) followed by 60 steps of GRPO using deterministic rewards (IoU/F2 box matching, hard-negative false-redaction penalty, and area oversmash penalty).

Links: PEFT LoRA adapter (this repo) at [`jagrit/ScreenGuard-VLM-4B-v3`](https://huggingface.co/jagrit/ScreenGuard-VLM-4B-v3), GGUF + fine-tuned `mmproj` at [`jagrit/ScreenGuard-VLM-4B-v3-GGUF`](https://huggingface.co/jagrit/ScreenGuard-VLM-4B-v3-GGUF), training/compositor/eval code at [`github.com/jagritvats/screenguard-vlm`](https://github.com/jagritvats/screenguard-vlm), and CUA middleware at [`github.com/jagritvats/cu-preflight`](https://github.com/jagritvats/cu-preflight).

## Training data and split hygiene

Trained only on 700 synthetic `1440x900` / `1600x900` Pillow screenshots across 9 templates (~11% clean negatives). No `screenpipe/screenleak` images, annotations, app templates, or entity lists were used for training, prompt tuning, or checkpoint selection. Our internal OOD set (`DevScreenPII-v0`, `n=100`, 4 unseen templates, 475 secrets, 375 hard negatives) stayed frozen across all runs.

## Benchmarks

### Zero-shot `screenpipe/screenleak` Sample-30

Evaluated on [`screenpipe/screenleak`](https://github.com/screenpipe/screenleak) Sample-30 (`n=30`: 25 PII images + 5 clean negatives, 133 spans, official scorer):

| Model | Local | Region ZL | Strict ZL | Span Recall (133) | Clean-Neg Oversmash | Avg Neg FP | p50 Latency | Cost / 1k |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-4-neon` | API | 56.0% | 52.0% | 83.5% | 0.0% | 0.00 | 10,723 ms | $22.73 |
| `claude-opus-5-5` | API | 52.0% | 44.0% | 85.0% | 0.0% | 0.00 | 8,018 ms | ~$20.00 |
| `gpt-6.2-astra` | API | 52.0% | 20.0% | 79.7% | 0.0% | 0.00 | 6,380 ms | $61.38 |
| **`ScreenGuard-VLM-4B-v3` (NF4+LoRA, 1536px)** | Local (4B) | **48.0%** (12/25) | **32.0%** (8/25) | **80.5%** (107/133) | 0.0% (0/5) | 0.00 | 14,927 ms (T4) | $0 |
| **`ScreenGuard-VLM-4B-v3` (`Q8_0` + `mmproj-F16`, 1536px)** | Local (4B) | **44.0%** (11/25) | **28.0%** (7/25) | **75.9%** (101/133) | 0.0% (0/5) | 0.00 | 15,319 ms (T4; 2.31s clean) | $0 |
| `gemma_4_31b` | Local (31B) | 44.0% | 28.0% | 73.7% | 0.0% | 0.00 | 50,435 ms | $0 |
| **`ScreenGuard-VLM-4B-v3` (`Q4_K_M` + `mmproj-F16`, 1536px)** | Local (4B) | **40.0%** (10/25) | **28.0%** (7/25) | **75.2%** (100/133) | 0.0% (0/5) | 0.00 | 12,074 ms (T4; 2.25s clean) | $0 |
| `rfdetr` (screenpipe tiled, CC-BY-NC) | Local | 36.0% | 24.0% | 79.7% | 60.0% | 1.80 | 3,351 ms | $0 |
| `rfdetr_1pass` | Local | 32.0% | 24.0% | 78.2% | 20.0% | 0.60 | 701 ms | $0 |
| `ocr_gliner2` | Local | 28.0% | 24.0% | 66.9% | 100.0% | 5.60 | 1,887 ms | $0 |
| `gemini_flash_lite` | API | 24.0% | 12.0% | 72.9% | 0.0% | 0.00 | 2,525 ms | $1.33 |
| Base `Qwen3-VL-4B-Instruct` (1024px) | Local (4B) | 8.0% | 0.0% | 21.8% | 0.0% | 0.00 | 1,775 ms | $0 |

Per-category zero-shot recall on Sample-30 (`PyTorch/Unsloth NF4+LoRA`, `1536px`):

| Category | Count | Region Recall | Strict Recall |
|---|---:|---:|---:|
| `private_email` | 22 | 100.0% (22/22) | 100.0% (22/22) |
| `secret` | 11 | 100.0% (11/11) | 100.0% (11/11) |
| `private_url` | 9 | 100.0% (9/9) | 33.3% (3/9) (label drift vs `PRIVATE_ORG`/`PRIVATE_REPO`) |
| `private_phone` | 6 | 100.0% (6/6) | 100.0% (6/6) |
| `private_company` | 10 | 80.0% (8/10) | 80.0% (8/10) |
| `private_channel` | 5 | 80.0% (4/5) | 80.0% (4/5) |
| `private_address` | 4 | 75.0% (3/4) | 75.0% (3/4) |
| `private_person` | 60 | 70.0% (42/60) | 68.3% (41/60) |
| `private_repo` | 6 | 33.3% (2/6) | 33.3% (2/6) |

### Frozen `DevScreenPII-v0` (`n=100`, 4 unseen templates)

| Stage | Region ZL | F2@IoU>=0.5 | Precision | Recall | Hard-Neg FRR | Oversmash % | JSON Valid | Mean RLVR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-VL-4B-Instruct` | 18.0% | 0.7038 | 70.6% | 70.3% | 13.60% | 1.178% | 100% | 0.6700 |
| `v3` SFT (1536px) | 30.0% | 0.7862 | 91.2% | 76.0% | 0.27% | 0.058% | 100% | 0.8116 |
| **`v3` SFT + GRPO (1536px)** | **41.0%** | **0.8233** | **89.9%** | **80.6%** | **0.53%** (2/375) | **0.082%** | **100%** | **0.8387** |

Per-template OOD breakdown (`v3` SFT+GRPO): `ood_billing_table` 92.0% ZL / 98.4% recall, `ood_bank_statement` 72.0% ZL / 94.4% recall, `ood_support_console` 0.0% ZL / 73.6% recall, `ood_light_devtools` 0.0% ZL / 50.0% recall (100.0% precision, 0.0% hard-neg FRR).

### Serving parity and latency

Measured on a Tesla T4 (16 GB, 2018 Turing, `sm_75`, 320 GB/s, no native BF16 tensor cores) running `llama.cpp` rev `0bc838c`, evaluated on zero-shot Sample-30 (`policy_profile=desktop_privacy`, 3 warmup frames) after verifying all `696/696` LoRA tensors (`192` vision + `504` language) merged into BF16 `Qwen/Qwen3-VL-4B-Instruct`:

| Engine | Weights | Max Edge | Region ZL | Strict ZL | Span Recall (133) | Clean-Neg Oversmash | p50 (ms) | p95 (ms) | Clean-Neg (ms) | Peak VRAM | JSON Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch/Unsloth (ref) | `BnB NF4 + LoRA` | 1536px | **48.0%** (12/25) | **32.0%** (8/25) | **80.5%** (107/133) | 0.0% (0/5) | 14,927 | - | - | - | 100% |
| **`llama-server` (default)** | `Q8_0` + `mmproj-F16` | 1536px | **44.0%** (11/25) | **28.0%** (7/25) | **75.9%** (101/133) | 0.0% (0/5) | 15,319 | 27,858 | 2,312 | 7.2 GB (7,205 MB) | 100% |
| `vLLM` | `FP16` (merged BF16 on T4) | 1536px | 44.0% (11/25) | 28.0% (7/25) | 75.9% (101/133) | 0.0% (0/5) | 31,398 | 57,492 | - | 13.6 GB (13,567 MB) | 100% |
| `vLLM` | `FP16` (merged BF16 on T4) | 1024px | 40.0% (10/25) | 24.0% (6/25) | 75.2% (100/133) | 0.0% (0/5) | 25,861 | 43,400 | - | 13.6 GB (13,567 MB) | 100% |
| **`llama-server` (6 GB VRAM)** | `Q4_K_M` + `mmproj-F16` | 1536px | **40.0%** (10/25) | **28.0%** (7/25) | **75.2%** (100/133) | 0.0% (0/5) | 12,074 | 17,864 | 2,252 | 5.5 GB (5,503 MB) | 100% |
| `llama-server` (avoid) | `Q4_K_M` + `mmproj-F16` | 1024px | 32.0% (8/25) | 12.0% (3/25) | 72.2% (96/133) | 20.0% (1/5, 1.20 FP) | 10,024 | 16,030 | - | 5.5 GB (5,503 MB) | 100% |

Use `Q8_0` + `mmproj-F16` at `1536px` by default: it matches merged `vLLM` FP16 on every metric, ties the 7.75x larger `gemma_4_31b` locally, uses about half the VRAM of `vLLM`, and runs 2x faster on T4. On 6 GB cards, use `Q4_K_M` + `mmproj-F16` at `1536px`; do not drop `Q4_K_M` to `1024px` (it cuts ZL to `32.0%` and adds `20.0%` clean-negative oversmash).

Merging the NF4 QLoRA adapter into BF16 shifts 1 image on Sample-30 (`12/25` -> `11/25`, `-4.0 pt`, `107/133` -> `101/133` spans), identically on `vLLM` FP16 and `llama-server Q8_0`, while keeping `0.0%` clean-negative oversmash and `100%` JSON validity. `vLLM` required `--dtype half --enforce-eager` on T4; Ampere/Ada GPUs (L4, RTX 4090) run faster.

### GGUF and `mmproj` files

| File | Size | Exact Bytes | SHA-256 | Role |
|---|---:|---:|---|---|
| `ScreenGuard-VLM-4B-v3-Q8_0.gguf` | 3.99 GB (3.986 GB) | `4,280,406,336` | `07387dbf2ac3feb0c5f82dbb6417b03ae371701cc9c269a2202ab8692d81cbff` | Default (`7.2 GB` VRAM, matches `vLLM` FP16) |
| `ScreenGuard-VLM-4B-v3-Q4_K_M.gguf` | 2.33 GB (2.326 GB) | `2,497,281,856` | `4f5238a6ea1464bfeb3916b908bc4402e99d1e25ac407907dd0cd0da276154ce` | 6 GB VRAM cards (`5.5 GB` VRAM, `0.0%` clean-neg OS) |
| `ScreenGuard-VLM-4B-v3-mmproj-F16.gguf` | 0.78 GB (0.779 GB) | `836,180,320` | `ffd9015830128e459e2a2c896aceedd58ffcda2694a32b5a0bc69a539f04beea` | Required fine-tuned vision projector |

## Policy profiles

Pass one of 4 policy profiles in the user prompt to choose what gets redacted:

- `desktop_privacy` (17 labels): `ADDRESS, API_KEY, CHAT_SECRET, CREDIT_CARD, EMAIL, INVOICE_ID, PASSWORD, PHONE, PII_NAME, PRIVATE_CHANNEL, PRIVATE_KEY, PRIVATE_ORG, PRIVATE_REPO, PRIVATE_URL, QR_SECRET, SECRET_TOKEN, SSN`
- `strict_cua` (13 labels): `ADDRESS, API_KEY, CHAT_SECRET, CREDIT_CARD, EMAIL, INVOICE_ID, PASSWORD, PHONE, PII_NAME, PRIVATE_KEY, QR_SECRET, SECRET_TOKEN, SSN`
- `dev_terminal` (6 labels): `API_KEY, CHAT_SECRET, EMAIL, PASSWORD, PRIVATE_KEY, SECRET_TOKEN`
- `document_kyc` (8 labels): `ADDRESS, CREDIT_CARD, EMAIL, INVOICE_ID, PHONE, PII_NAME, QR_SECRET, SSN`

## Run

### llama.cpp (`llama-server`)

Because `v3` fine-tuned the vision layers (`finetune_vision_layers=True`), you must pair the GGUF with `ScreenGuard-VLM-4B-v3-mmproj-F16.gguf` from [`jagrit/ScreenGuard-VLM-4B-v3-GGUF`](https://huggingface.co/jagrit/ScreenGuard-VLM-4B-v3-GGUF). Do not reuse stock Qwen3-VL `mmproj` weights.

```bash
# Pull and serve from Hugging Face Hub (fetches Q8_0 + mmproj-F16)
llama-server -hf jagrit/ScreenGuard-VLM-4B-v3-GGUF:Q8_0 \
  -c 8192 -ngl 999 --jinja --port 8080
```

Or from local files:

```bash
llama-server \
  -m ScreenGuard-VLM-4B-v3-Q8_0.gguf \
  --mmproj ScreenGuard-VLM-4B-v3-mmproj-F16.gguf \
  -c 8192 -ngl 999 --jinja --port 8080
```

### Python (`transformers` + `peft`)

```python
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

adapter_id = "jagrit/ScreenGuard-VLM-4B-v3"
base_id = "Qwen/Qwen3-VL-4B-Instruct"  # or "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit" for NF4 ref

processor = AutoProcessor.from_pretrained(adapter_id)
base_model = AutoModelForImageTextToText.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id).eval()

SYSTEM_PROMPT = (
    "You are ScreenGuard-VLM, a policy-conditioned visual secret and PII firewall. "
    "Detect ONLY real secrets/PII matching the active policy_profile and its allowed labels, "
    "and IGNORE hard negatives such as git commit SHAs, UUIDs, public URLs, version hashes, "
    "mock/tutorial keys, placeholder documentation tokens, public brand names, and generic UI chrome. "
    "If no real secrets/PII matching the active policy_profile appear on screen, return an empty boxes list. "
    "Return ONLY a single raw JSON object (no markdown fences, no commentary) with schema: "
    '{"policy_profile": "<profile>", "boxes": [{"bbox_2d": [x1, y1, x2, y2], '
    '"label": "<ALLOWED_LABEL>", "placeholder": "[[<ALLOWED_LABEL>#<N>]]", "confidence": 1.0}]} '
    "where bbox_2d coordinates are tightly cropped around each secret value and normalized to [0, 1000], "
    "and placeholder counters N start at 1 per label."
)

img = Image.open("screenshot.png").convert("RGB")
img.thumbnail((1536, 1536), Image.Resampling.LANCZOS)

allowed = (
    "ADDRESS, API_KEY, CHAT_SECRET, CREDIT_CARD, EMAIL, INVOICE_ID, PASSWORD, PHONE, "
    "PII_NAME, PRIVATE_CHANNEL, PRIVATE_KEY, PRIVATE_ORG, PRIVATE_REPO, PRIVATE_URL, "
    "QR_SECRET, SECRET_TOKEN, SSN"
)
messages = [
    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": f"Active policy_profile: desktop_privacy. Allowed labels: {allowed}. Return strict JSON redaction boxes.",
            },
        ],
    },
]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[prompt], images=[img], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
print(processor.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

### vLLM

Merge the adapter (`696/696` LoRA tensors) into BF16 `Qwen/Qwen3-VL-4B-Instruct` first via `PeftModel.from_pretrained(base, "jagrit/ScreenGuard-VLM-4B-v3").merge_and_unload()`, then serve the merged directory:

```bash
vllm serve ./ScreenGuard-VLM-4B-v3-merged \
  --max-model-len 8192 \
  --mm-processor-kwargs '{"max_pixels": 1572864}' \
  --port 8000
```

### Ollama

```dockerfile
# Modelfile
FROM ./ScreenGuard-VLM-4B-v3-Q8_0.gguf
FROM ./ScreenGuard-VLM-4B-v3-mmproj-F16.gguf
PARAMETER num_ctx 8192
PARAMETER temperature 0
```

```bash
ollama create screenguard-vlm-v3 -f Modelfile
```

If your Ollama build rejects dual-`FROM` Qwen3-VL GGUFs, use `llama-server` above (both expose OpenAI `/v1/chat/completions`).

## Known limits

- Sample-30 is small (`n=30`: 25 PII images, 5 clean negatives), so per-image zero-leak has `+/-15-20%` confidence intervals. We have requested evaluation on Screenpipe's private 220-image val and 60-image Unseen 6-App Counterfactual splits.
- Low-contrast light themes (`ood_light_devtools`, small grey monospace text in DevTools tables) drop recall to `50.0%` (`0%` full-screen ZL, though `100.0%` precision and `0.0%` hard-negative FRR).
- Dense chat/email sidebars with many ordinary names (`private_person`, `70.0%`) and ambiguous `org/repo` slugs (`private_repo`, `33.3%`) are the main miss modes.
- Latency is `2.25-2.31s` on clean frames and `12.1-15.3s` p50 on dense multi-secret frames on a 2018 Tesla T4 via `llama-server` (faster on Ampere/Ada GPUs). Too slow for 30 FPS video; run it on keyframes, scene-change diffs, or after a fast detector.
- Trained on English UI text; non-Latin scripts are untested.

## License

Apache-2.0
