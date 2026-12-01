"""End-to-end MCP check on one real checkpoint.

    pip install -e ".[mcp,hf]"
    python scripts/mcp_model_smoke.py --model ./models/Qwen2.5-0.5B-Instruct

The agent path exercised here is open_model -> teach -> save_checkpoint ->
check_saved. It downloads nothing and removes its temporary output on exit.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError as exc:  # pragma: no cover - optional extra
    raise SystemExit(
        'the MCP SDK is not installed; pip install -e ".[mcp]"'
    ) from exc


def payload(result) -> dict:
    return json.loads(result.content[0].text)


async def run(args) -> int:
    output = Path(args.output) if args.output else None
    with tempfile.TemporaryDirectory(prefix="machaon-mcp-model-") as tmp:
        target = output or Path(tmp) / "checkpoint"
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "machaon.mcp_server"],
            env=dict(os.environ),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                opened = payload(await session.call_tool("open_model", {
                    "path": str(Path(args.model).expanduser().resolve()),
                    "dtype": args.dtype,
                    "device": args.device,
                }))
                if "error" in opened:
                    print("open failed:", opened["error"], file=sys.stderr)
                    return 1
                print("open  :", opened.get("device"), opened.get("dtype"))

                taught = payload(await session.call_tool("teach", {
                    "sentence": args.sentence,
                    "solver": args.solver,
                }))
                if taught.get("status") not in ("applied", "already_true"):
                    print("teach failed:", taught.get("summary"), file=sys.stderr)
                    return 1
                print(
                    "teach :",
                    taught.get("status"),
                    "layer", taught.get("best_layer"),
                )

                saved = payload(await session.call_tool("save_checkpoint", {
                    "out_dir": str(target),
                }))
                if "error" in saved:
                    print("save failed:", saved["error"], file=sys.stderr)
                    return 1
                print("saved :", saved["saved"]["output"])

                checked = payload(await session.call_tool("check_saved", {
                    "model": str(target),
                    "sentence": args.sentence,
                    "dtype": "auto",
                    "device": args.device,
                }))
                margin = (checked.get("metrics") or {}).get("min_margin")
                print(
                    "check :",
                    "PASS" if checked.get("passed") else "FAIL",
                    checked.get("answer_text"),
                    "margin", margin,
                    "gate",
                    "PASS" if checked.get("margin_passed") else "FAIL",
                )
                return 0 if checked.get("overall_passed") else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the real-model MCP teach/save/check loop."
    )
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--device", default=None, help="cpu, mps or cuda")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--solver", choices=("direction", "gradient"),
                        default="direction")
    parser.add_argument(
        "--sentence",
        default="The capital of Sweden is -> Gothenburg",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="keep the saved checkpoint here instead of a temporary directory",
    )
    args = parser.parse_args()
    if not Path(args.model).expanduser().is_dir():
        parser.error("--model must be a checkpoint directory")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
