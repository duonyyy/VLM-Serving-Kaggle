"""Unified image decoding from URLs, Base64 data URIs, raw bytes, and files."""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Any
import httpx
from PIL import Image
from packages.contracts.limits import PayloadTooLargeError
from packages.contracts.control import check_execution, current_control, ExecutionStopped

from .safety import is_safe_url
from .validator import MAX_IMAGE_BYTES, validate_image_bytes

DATA_URI_PATTERN = re.compile(r"^data:image\/(jpeg|jpg|png|webp);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def decode_image(
    image_input: str | bytes | Path,
    allow_remote_urls: bool = True,
    url_allowlist: list[str] | None = None,
    *, allow_local_files: bool = True, max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[Image.Image, dict[str, Any]]:
    """Decode and validate image input into a Pillow Image and metadata.

    Args:
        image_input: Base64 data URI, raw base64 string, URL, raw bytes, or Path.
        allow_remote_urls: Whether to permit downloading from HTTP/HTTPS.
        url_allowlist: Optional domain allowlist for SSRF restriction.

    Returns:
        (PIL.Image, metadata)

    Raises:
        ValueError: If input format is invalid, unsafe, or corrupted.
    """
    raw_bytes: bytes
    check_execution()
    max_bytes = min(max_bytes, MAX_IMAGE_BYTES)
    if max_bytes <= 0:
        raise PayloadTooLargeError("Image aggregate byte budget exhausted")

    def decode_base64(data: str) -> bytes:
        if len(data) > 4 * ((max_bytes + 2) // 3):
            raise PayloadTooLargeError("Encoded image exceeds byte limit")
        return base64.b64decode(data, validate=True)

    if isinstance(image_input, Image.Image):
        buf = io.BytesIO()
        fmt = image_input.format or "PNG"
        if fmt.upper() not in {"JPEG", "JPG", "PNG", "WEBP"}:
            fmt = "PNG"
        image_input.save(buf, format=fmt)
        raw_bytes = buf.getvalue()

    elif isinstance(image_input, bytes):
        raw_bytes = image_input

    elif isinstance(image_input, Path) or (allow_local_files and isinstance(image_input, str) and (Path(image_input).is_file() if len(image_input) < 1024 else False)):
        if not allow_local_files:
            raise ValueError("Local file image inputs are disabled in serving requests")
        file_path = Path(image_input)
        if not file_path.is_file():
            raise ValueError(f"Image file does not exist: {file_path}")
        if file_path.stat().st_size > max_bytes:
            raise PayloadTooLargeError("Image file exceeds byte limit")
        with file_path.open("rb") as source:
            raw_bytes = source.read(max_bytes + 1)

    elif isinstance(image_input, str):
        image_input_clean = image_input.strip()

        # Case 1: Data URI (e.g. data:image/png;base64,iVBOR...)
        match = DATA_URI_PATTERN.match(image_input_clean)
        if match:
            b64_data = match.group(2).strip()
            try:
                raw_bytes = decode_base64(b64_data)
            except PayloadTooLargeError:
                raise
            except Exception as exc:
                raise ValueError(f"Invalid base64 payload in data URI: {exc}") from exc

        # Case 2: HTTP/HTTPS remote URL
        elif image_input_clean.startswith(("http://", "https://")):
            if not allow_remote_urls:
                raise ValueError("Remote URL downloading is disabled on this worker")

            safe, reason = is_safe_url(image_input_clean, allowlist=url_allowlist)
            if not safe:
                raise ValueError(f"URL security check failed: {reason}")

            check_execution()
            try:
                control = current_control()
                timeout = min(10.0, control.remaining) if control is not None else 10.0
                with httpx.Client(timeout=max(0.001, timeout), follow_redirects=False) as client:
                    with client.stream("GET", image_input_clean, headers={"Accept-Encoding": "identity"}) as resp:
                        resp.raise_for_status()
                        if resp.headers.get("content-encoding", "identity").lower() != "identity":
                            raise ValueError("Compressed image HTTP responses are not accepted")
                        if int(resp.headers.get("content-length", "0")) > max_bytes:
                            raise PayloadTooLargeError("Remote image exceeds byte limit")
                        data = bytearray()
                        for chunk in resp.iter_bytes(chunk_size=64 * 1024):
                            check_execution()
                            if len(data) + len(chunk) > max_bytes:
                                raise PayloadTooLargeError("Remote image exceeds byte limit")
                            data.extend(chunk)
                        raw_bytes = bytes(data)
            except (PayloadTooLargeError, ExecutionStopped):
                raise
            except Exception as exc:
                raise ValueError(f"Failed to fetch remote image from URL: {exc}") from exc

        # Case 3: Raw base64 string without data: prefix
        else:
            try:
                raw_bytes = decode_base64(image_input_clean)
            except PayloadTooLargeError:
                raise
            except Exception as exc:
                raise ValueError("String is neither a valid data URI, file path, URL, nor raw base64") from exc

    else:
        raise ValueError(f"Unsupported image input type: {type(image_input).__name__}")

    # Validate byte payload against safety thresholds
    check_execution()
    if len(raw_bytes) > max_bytes:
        raise PayloadTooLargeError("Image exceeds byte limit")
    meta = validate_image_bytes(raw_bytes)

    # Open verified image in memory
    image = Image.open(io.BytesIO(raw_bytes))
    return image, meta
