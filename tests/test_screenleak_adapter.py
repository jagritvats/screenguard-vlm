"""Unit tests for the ScreenLeak image adapter (`screenleak_adapter/screenguard_vlm.py`)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

ADAPTER_PATH = (
    Path(__file__).resolve().parents[1] / "screenleak_adapter" / "screenguard_vlm.py"
)


def _load_adapter_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("screenguard_vlm_adapter", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def adapter() -> types.ModuleType:
    return _load_adapter_module()


def test_parse_boxes_normalized_1000_and_canonical_labels(adapter: types.ModuleType) -> None:
    raw = json.dumps(
        {
            "policy_profile": "desktop_privacy",
            "boxes": [
                {
                    "bbox_2d": [100, 200, 300, 250],
                    "label": "API_KEY",
                    "placeholder": "[[API_KEY#1]]",
                    "confidence": 0.92,
                },
                {
                    "bbox_2d": [500, 400, 750, 450],
                    "label": "PII_NAME",
                    "placeholder": "[[PII_NAME#1]]",
                    "confidence": 1.4,
                },
                {
                    "bbox_2d": [10, 10, 10, 50],  # degenerate zero-width -> skipped
                    "label": "EMAIL",
                    "confidence": 0.8,
                },
            ],
        }
    )
    boxes = adapter._parse_boxes_to_screenleak(raw, orig_w=2000, orig_h=1000)
    assert boxes == [
        {"bbox": [200, 200, 400, 50], "label": "secret", "text": "", "score": 0.92},
        {"bbox": [1000, 400, 500, 50], "label": "private_person", "text": "", "score": 1.0},
    ]


def test_parse_boxes_handles_01_coords_fences_and_pixel_coords(
    adapter: types.ModuleType,
) -> None:
    fenced = (
        "Here is the output:\n```json\n"
        + json.dumps(
            {
                "boxes": [
                    {"box_2d": [0.1, 0.2, 0.5, 0.4], "label": "EMAIL", "confidence": "bad"},
                    {"bbox": [1100, 100, 1500, 200], "label": "PRIVATE_REPO", "confidence": -0.2},
                ]
            }
        )
        + "\n```"
    )
    boxes = adapter._parse_boxes_to_screenleak(fenced, orig_w=1600, orig_h=1000)
    assert boxes == [
        {"bbox": [160, 200, 640, 200], "label": "private_email", "text": "", "score": 1.0},
        {"bbox": [1100, 100, 400, 100], "label": "private_repo", "text": "", "score": 0.0},
    ]


def test_parse_boxes_malformed_returns_empty(adapter: types.ModuleType) -> None:
    assert adapter._parse_boxes_to_screenleak("not json at all", 1000, 1000) == []
    assert adapter._parse_boxes_to_screenleak('{"boxes": "oops"}', 1000, 1000) == []


def test_all_17_labels_map_to_canonical_screenleak_labels(adapter: types.ModuleType) -> None:
    expected_canonical = {
        "private_person",
        "private_email",
        "private_phone",
        "private_address",
        "private_company",
        "private_url",
        "private_repo",
        "private_channel",
        "secret",
        "private_id",
    }
    assert len(adapter.SCREENGUARD_TO_SCREENLEAK_LABEL) == 17
    assert set(adapter.SCREENGUARD_TO_SCREENLEAK_LABEL.values()) == expected_canonical


def test_redact_via_mocked_openai_server(
    adapter: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (2000, 1000), color=(240, 240, 240)).save(img_path)

    captured: dict[str, Any] = {}

    class _FakeResponse:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._body = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class _FakeOpener:
        def open(self, req: Any, timeout: float = 60.0) -> _FakeResponse:
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["timeout"] = timeout
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            content = json.dumps(
                {
                    "policy_profile": "desktop_privacy",
                    "boxes": [
                        {
                            "bbox_2d": [250, 500, 500, 600],
                            "label": "EMAIL",
                            "placeholder": "[[EMAIL#1]]",
                            "confidence": 0.99,
                        }
                    ],
                }
            )
            return _FakeResponse({"choices": [{"message": {"content": content}}]})

    monkeypatch.setenv("SCREENGUARD_BASE_URL", "http://127.0.0.1:8080/v1/")
    monkeypatch.setenv("SCREENGUARD_MODEL", "jagrit/ScreenGuard-VLM-4B-v3-GGUF:Q8_0")
    monkeypatch.setenv("SCREENGUARD_MAX_EDGE", "1000")
    monkeypatch.setenv("SCREENGUARD_API_KEY", "test-key")
    monkeypatch.setenv("SCREENGUARD_TIMEOUT", "15")
    monkeypatch.setattr(adapter.urllib.request, "build_opener", lambda *a, **kw: _FakeOpener())

    # setup() must succeed cleanly without touching torch/transformers when BASE_URL is set.
    adapter.setup()

    spans = adapter.redact(str(img_path))
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert captured["timeout"] == 15.0
    assert captured["payload"]["model"] == "jagrit/ScreenGuard-VLM-4B-v3-GGUF:Q8_0"
    assert captured["payload"]["temperature"] == 0

    # Verify sent image was resized to max_edge=1000 while boxes map back to original 2000x1000.
    img_url = captured["payload"]["messages"][1]["content"][0]["image_url"]["url"]
    assert img_url.startswith("data:image/png;base64,")
    sent_img = Image.open(BytesIO(adapter.base64.b64decode(img_url.split(",", 1)[1])))
    assert sent_img.size == (1000, 500)

    assert spans == [
        {"bbox": [500, 500, 500, 100], "label": "private_email", "text": "", "score": 0.99}
    ]


def test_redact_invalid_policy_raises(
    adapter: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (200, 100)).save(img_path)
    monkeypatch.setenv("SCREENGUARD_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv("SCREENGUARD_POLICY_PROFILE", "nonexistent_profile")
    with pytest.raises(ValueError, match="Unknown policy_profile"):
        adapter.redact(str(img_path))


def _install_fake_hf_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_available: bool = False,
    file_exists_result: bool = False,
    hub_adapter_cfg: dict[str, Any] | None = None,
    include_peft: bool = True,
    fail_processor_ids: set[str] | None = None,
    tmp_path: Path,
) -> dict[str, Any]:
    calls: dict[str, Any] = {
        "auto_model": [],
        "auto_processor": [],
        "peft": [],
        "file_exists": [],
        "eval_called": 0,
    }

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        is_bf16_supported=lambda: cuda_available,
    )

    class _FakeModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.moved_to: str | None = None

        def to(self, device: str) -> _FakeModel:
            self.moved_to = device
            return self

        def eval(self) -> _FakeModel:
            calls["eval_called"] += 1
            return self

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeModel:
            calls["auto_model"].append((model_id, kwargs))
            return _FakeModel(f"base:{model_id}")

    class _FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str) -> str:
            calls["auto_processor"].append(model_id)
            if fail_processor_ids and model_id in fail_processor_ids:
                raise OSError(f"no processor in {model_id}")
            return f"processor:{model_id}"

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForImageTextToText = _FakeAutoModel
    fake_transformers.AutoProcessor = _FakeAutoProcessor

    fake_hf_hub = types.ModuleType("huggingface_hub")

    def _file_exists(repo_id: str, filename: str) -> bool:
        calls["file_exists"].append((repo_id, filename))
        return file_exists_result

    def _hf_hub_download(repo_id: str, filename: str) -> str:
        cfg_file = tmp_path / "downloaded_adapter_config.json"
        cfg_file.write_text(json.dumps(hub_adapter_cfg or {}), encoding="utf-8")
        return str(cfg_file)

    fake_hf_hub.file_exists = _file_exists
    fake_hf_hub.hf_hub_download = _hf_hub_download

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)

    if include_peft:
        class _FakePeftModel:
            @classmethod
            def from_pretrained(cls, base_model: _FakeModel, adapter_id: str) -> _FakeModel:
                calls["peft"].append((base_model.tag, adapter_id))
                return _FakeModel(f"peft:{base_model.tag}+{adapter_id}")

        fake_peft = types.ModuleType("peft")
        fake_peft.PeftModel = _FakePeftModel
        monkeypatch.setitem(sys.modules, "peft", fake_peft)
    else:
        monkeypatch.setitem(sys.modules, "peft", None)

    return calls


def test_get_hf_model_peft_unsloth_falls_back_to_qwen_base(
    adapter: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fake_hf_stack(
        monkeypatch,
        cuda_available=False,
        file_exists_result=True,
        hub_adapter_cfg={
            "base_model_name_or_path": "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
        },
        include_peft=True,
        tmp_path=tmp_path,
    )
    monkeypatch.delenv("SCREENGUARD_BASE_MODEL", raising=False)
    monkeypatch.delenv("SCREENGUARD_DEVICE", raising=False)
    monkeypatch.setattr(adapter, "_has_module", lambda _name: False)

    model, proc = adapter._get_hf_model("jagrit/ScreenGuard-VLM-4B-v3")
    assert proc == "processor:jagrit/ScreenGuard-VLM-4B-v3"
    assert model.tag == "peft:base:Qwen/Qwen3-VL-4B-Instruct+jagrit/ScreenGuard-VLM-4B-v3"
    assert calls["auto_model"] == [
        ("Qwen/Qwen3-VL-4B-Instruct", {"torch_dtype": "float32", "device_map": "auto"})
    ]
    assert calls["peft"] == [("base:Qwen/Qwen3-VL-4B-Instruct", "jagrit/ScreenGuard-VLM-4B-v3")]
    assert calls["eval_called"] == 1

    # Second call with same settings hits cache.
    model2, proc2 = adapter._get_hf_model("jagrit/ScreenGuard-VLM-4B-v3")
    assert model2 is model and proc2 == proc
    assert len(calls["auto_model"]) == 1


def test_get_hf_model_peft_base_model_override_and_processor_fallback(
    adapter: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fake_hf_stack(
        monkeypatch,
        cuda_available=False,
        file_exists_result=True,
        hub_adapter_cfg={
            "base_model_name_or_path": "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
        },
        include_peft=True,
        fail_processor_ids={"jagrit/ScreenGuard-VLM-4B-v3"},
        tmp_path=tmp_path,
    )
    monkeypatch.setenv("SCREENGUARD_BASE_MODEL", "custom/Qwen3-VL-4B")
    monkeypatch.setenv("SCREENGUARD_DEVICE", "cpu")

    model, proc = adapter._get_hf_model("jagrit/ScreenGuard-VLM-4B-v3")
    assert proc == "processor:custom/Qwen3-VL-4B"
    assert model.tag == "peft:base:custom/Qwen3-VL-4B+jagrit/ScreenGuard-VLM-4B-v3"
    assert calls["auto_processor"] == ["jagrit/ScreenGuard-VLM-4B-v3", "custom/Qwen3-VL-4B"]
    assert calls["auto_model"] == [("custom/Qwen3-VL-4B", {"torch_dtype": "float32"})]


def test_get_hf_model_peft_missing_raises_crisp_import_error(
    adapter: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fake_hf_stack(
        monkeypatch,
        cuda_available=False,
        file_exists_result=True,
        hub_adapter_cfg={"base_model_name_or_path": "Qwen/Qwen3-VL-4B-Instruct"},
        include_peft=False,
        tmp_path=tmp_path,
    )
    with pytest.raises(
        ImportError,
        match=(
            "Install peft to load LoRA adapters directly, or serve "
            "jagrit/ScreenGuard-VLM-4B-v3-GGUF via llama-server and set SCREENGUARD_BASE_URL"
        ),
    ):
        adapter._get_hf_model("jagrit/ScreenGuard-VLM-4B-v3")
    # Must fail fast before downloading/loading the base model.
    assert calls["auto_model"] == []


def test_get_hf_model_local_peft_dir_and_full_merged_checkpoint(
    adapter: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    peft_dir = tmp_path / "local_lora"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-VL-8B-Instruct"}),
        encoding="utf-8",
    )

    merged_dir = tmp_path / "local_merged"
    merged_dir.mkdir()

    calls = _install_fake_hf_stack(
        monkeypatch,
        cuda_available=False,
        file_exists_result=False,
        include_peft=True,
        tmp_path=tmp_path,
    )
    monkeypatch.delenv("SCREENGUARD_BASE_MODEL", raising=False)
    monkeypatch.delenv("SCREENGUARD_DEVICE", raising=False)

    # Local PEFT directory reads adapter_config.json locally without Hub lookup.
    model_peft, _ = adapter._get_hf_model(str(peft_dir))
    assert model_peft.tag == f"peft:base:Qwen/Qwen3-VL-8B-Instruct+{peft_dir}"
    assert calls["file_exists"] == []

    # Local merged checkpoint (no adapter_config.json) loads directly without peft.
    model_merged, _ = adapter._get_hf_model(str(merged_dir))
    assert model_merged.tag == f"base:{merged_dir}"
    assert len(calls["peft"]) == 1

    # Remote merged checkpoint (file_exists=False) loads directly without peft.
    model_hub_merged, _ = adapter._get_hf_model("Qwen/Qwen3-VL-4B-Instruct")
    assert model_hub_merged.tag == "base:Qwen/Qwen3-VL-4B-Instruct"
    assert calls["file_exists"] == [("Qwen/Qwen3-VL-4B-Instruct", "adapter_config.json")]
    assert len(calls["peft"]) == 1
