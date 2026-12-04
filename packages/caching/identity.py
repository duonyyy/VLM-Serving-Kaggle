"""Worker deployment fingerprint from pinned artifacts, config and serving code."""
from __future__ import annotations
import hashlib
from dataclasses import asdict
from importlib import metadata
import json
from pathlib import Path
import platform
from typing import Any

from packages.contracts.limits import ServingLimits


def deployment_fingerprint(manifest: dict[str, Any]) -> str | None:
    """Unknown sources/config fail closed; mutable deployments must bypass cache."""
    try:
        root = Path(__file__).resolve().parents[2]
        paths = ["packages/caching/identity.py", "packages/worker_runtime/executor.py",
                 "packages/contracts/chat.py", "packages/contracts/extraction.py",
                 "packages/contracts/limits.py",
                 "packages/model_adapters/base.py", manifest["adapter_source"],
                 "packages/image_processing/decoder.py", "packages/image_processing/resizer.py",
                 "packages/image_processing/dynamic_resizer.py", "packages/image_processing/validator.py",
                 "packages/image_processing/safety.py"]
        sources = {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths}
        versions = {}
        for package in ("pillow", "pydantic", "torch", "transformers", "accelerate", "bitsandbytes",
                        "numpy", "tokenizers", "safetensors"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
        return hashlib.sha256(json.dumps({"policy": 2, "manifest": manifest,
            "sources": sources, "versions": versions, "limits": asdict(ServingLimits.from_env()),
            "python": platform.python_version(), "platform": platform.platform(),
        }, sort_keys=True, allow_nan=False).encode()).hexdigest()
    except (OSError, ValueError, TypeError, KeyError):
        return None
