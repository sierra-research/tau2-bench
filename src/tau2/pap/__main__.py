"""Run a local Poppy 1.0 conversation server in explicit development mode."""

import argparse
import json

import uvicorn

from tau2.pap.server import create_airline_app


def main() -> None:
    """Serve an airline agent on loopback with unverified development Sessions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", required=True)
    parser.add_argument(
        "--llm-args", default="{}", help="JSON object of LiteLLM arguments"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--allow-unverified-sessions",
        action="store_true",
        required=True,
        help="Required acknowledgement that Session signatures are not verified in development",
    )
    args = parser.parse_args()
    app = create_airline_app(args.llm, json.loads(args.llm_args))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
