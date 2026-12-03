"""CLI Entry point for launching the Gateway Server."""

from __future__ import annotations

import argparse
import sys
from typing import Any
import uvicorn

from apps.gateway.config import GatewayConfig
from apps.gateway.app import create_gateway_app
from packages.contracts.limits import MAX_MESSAGE_BYTES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLM Serving Gateway Control Plane")
    parser.add_argument("--host", type=str, default=None, help="Host interface to bind")
    parser.add_argument("--port", type=int, default=None, help="Port to listen on")
    parser.add_argument("--token", type=str, default=None, help="Worker authentication token")
    parser.add_argument("--client-key", type=str, default=None, help="Optional client API key")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_kwargs: dict[str, Any] = {}
    if args.host is not None:
        config_kwargs["host"] = args.host
    if args.port is not None:
        config_kwargs["port"] = args.port
    if args.token is not None:
        config_kwargs["worker_auth_token"] = args.token
    if args.client_key is not None:
        config_kwargs["client_api_key"] = args.client_key

    config = GatewayConfig(**config_kwargs)
    gateway_app = create_gateway_app(config)
    print(f"[*] Starting VLM Gateway on http://{config.host}:{config.port}")
    print(f"[*] Worker registration WebSocket endpoint: ws://{config.host}:{config.port}/workers/connect")
    uvicorn.run(gateway_app, host=config.host, port=config.port, log_level="info",
                ws_max_size=MAX_MESSAGE_BYTES, ws_max_queue=1, ws_per_message_deflate=False)


if __name__ == "__main__":
    main()
