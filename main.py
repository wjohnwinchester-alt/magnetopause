from __future__ import annotations

import argparse
import asyncio
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONHASHSEED", "0")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from miner404.pipeline import run
from miner404.versions import ACTIVE_PLAN

__all__ = ["generate"]


class _Bridge:
    def __init__(self, witness: Any, loop: asyncio.AbstractEventLoop) -> None:
        self._witness = witness
        self._loop = loop

    def _wait(self, call: Coroutine[Any, Any, Any], timeout: float = 1500.0) -> Any:
        return asyncio.run_coroutine_threadsafe(call, self._loop).result(timeout=timeout)

    def create(self, *, request_id: int = 0, **params: Any) -> Any:
        return self._wait(self._witness.responses.create(request_id=request_id, **params), timeout=1500.0)

    def render(self, source: str, options: Any) -> bytes:
        return self._wait(self._witness.render(source, options), timeout=240.0)


async def generate(image: bytes, seed: int, witness: Any) -> str | None:
    loop = asyncio.get_running_loop()
    bridge = _Bridge(witness, loop)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="miner404-main")
    try:
        return await loop.run_in_executor(executor, run, image, seed, bridge, bridge, ACTIVE_PLAN)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


async def main() -> None:
    from miner_runtime.batch import run as run_batch

    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompts", type=Path)
    inputs.add_argument("--image", action="append")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--parallel-prompts", type=int, default=12)
    parser.add_argument("--parallel-calls", type=int, default=12)
    parser.add_argument("--attempts", type=int, default=10)
    parser.add_argument("--wallet-name", default="miner")
    parser.add_argument("--wallet-hotkey", default="default")
    parser.add_argument("--wallet-path", default="~/.bittensor/wallets")
    parser.add_argument("--api", action="store_true")
    args = parser.parse_args()

    sources = args.image or [line.strip() for line in args.prompts.read_text().splitlines() if line.strip()]
    await run_batch(
        generate,
        {Path(source).stem: source for source in sources},
        args.seed,
        witness_config=Path(__file__).resolve().with_name("witness.json"),
        workers=args.parallel_prompts,
        parallel_calls=args.parallel_calls,
        attempts=args.attempts,
        wallet_name=args.wallet_name,
        wallet_hotkey=args.wallet_hotkey,
        wallet_path=args.wallet_path,
        api=args.api,
    )


if __name__ == "__main__":
    asyncio.run(main())
