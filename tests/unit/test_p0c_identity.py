"""Deployment provenance checks, including scripted Qwen load (no weights/GPU)."""
import sys
from types import SimpleNamespace

import pytest

from apps.gateway.config import GatewayConfig
from packages.caching.identity import deployment_fingerprint
from packages.model_adapters.mock_adapter import MockAdapter
from packages.model_adapters.qwen_vl import QwenVLAdapter


def test_manifest_revision_policy_and_config_change_identity():
    manifest = {"adapter_source": "packages/model_adapters/qwen_vl.py", "weights_revision": "a" * 40,
                "processor_revision": "a" * 40, "dtype": "float16", "quantization": "none", "max_edge": 1280}
    original = deployment_fingerprint(manifest)
    assert original and len(original) == 64
    assert original == deployment_fingerprint(dict(reversed(list(manifest.items()))))
    for field, value in (("weights_revision", "b" * 40), ("processor_revision", "c" * 40),
                         ("dtype", "bfloat16"), ("quantization", "int4"), ("max_edge", 768)):
        assert original != deployment_fingerprint({**manifest, field: value})
    assert deployment_fingerprint({"adapter_source": "missing.py"}) is None


def test_worker_image_budget_and_validator_change_deployment_identity(monkeypatch):
    manifest = {"adapter_source": "packages/model_adapters/mock_adapter.py"}
    original = deployment_fingerprint(manifest)
    monkeypatch.setenv("VLM_MAX_TOTAL_IMAGE_PIXELS", "12345")
    changed_limits = deployment_fingerprint(manifest)
    assert original and changed_limits and original != changed_limits
    from pathlib import Path
    read = Path.read_bytes
    def changed_source(path):
        data = read(path)
        return data + b"\n# changed image validation policy" if path.name == "validator.py" else data
    monkeypatch.setattr(Path, "read_bytes", changed_source)
    assert deployment_fingerprint(manifest) != changed_limits


def test_mock_identity_is_ready_only_and_subclasses_are_unknown():
    adapter = MockAdapter()
    assert adapter.cache_fingerprint is None
    adapter.load()
    first = adapter.cache_fingerprint
    assert first
    adapter.load({"fail_on_prompt": "fail"})
    assert adapter.cache_fingerprint != first
    adapter.unload()
    assert adapter.cache_fingerprint is None
    class CustomAdapter(MockAdapter):
        pass
    custom = CustomAdapter()
    custom.load()
    assert custom.cache_fingerprint is None


def test_qwen_scripted_load_requires_pinned_revision_for_model_and_processor(monkeypatch):
    calls = []
    class Model:
        device = "cpu"
        generation_config = SimpleNamespace(to_dict=lambda: {"eos_token_id": 42})
        def eval(self):
            return self
        def to(self, device):
            return self
    def load_model(name, **kwargs):
        calls.append(("model", name, kwargs))
        return Model()
    def load_processor(name, **kwargs):
        calls.append(("processor", name, kwargs))
        return object()
    torch = SimpleNamespace(float16="float16", float32="float32", bfloat16="bfloat16",
                            cuda=SimpleNamespace(is_available=lambda: False))
    transformers = SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=load_processor),
        Qwen3VLForConditionalGeneration=SimpleNamespace(from_pretrained=load_model))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    adapter = QwenVLAdapter()
    adapter.load()
    assert adapter.cache_fingerprint is None
    adapter.load({"revision": "a" * 40, "dtype": "float32", "max_pixels": 123})
    pinned = adapter.cache_fingerprint
    assert pinned
    assert all(kwargs["revision"] == "a" * 40 for _, _, kwargs in calls[-2:])
    adapter.load({"revision": "b" * 40, "dtype": "float32", "max_pixels": 123})
    assert adapter.cache_fingerprint != pinned
    adapter.load()
    assert adapter.revision is None and adapter.cache_fingerprint is None


@pytest.mark.parametrize("name,value", [("VLM_CACHE_MAX_BYTES", "-1"), ("VLM_CACHE_MAX_ENTRY_BYTES", "-1"),
    ("VLM_CACHE_MAX_ENTRIES", "-1"), ("VLM_CACHE_TTL_SEC", "nan"), ("VLM_CACHE_TTL_SEC", "inf")])
def test_env_cache_values_are_validated(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        GatewayConfig()
