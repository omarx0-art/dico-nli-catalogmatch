"""Dynamic batcher: turns concurrent single-pair requests into GPU/CPU batches.

This is the explicit queue required by the design: requests wait at most
`max_batch_wait_ms` for company, and the queue is bounded so overload is shed
as HTTP 503 instead of unbounded latency growth.
"""

from __future__ import annotations

import asyncio
from typing import Callable, Sequence


class OverloadedError(RuntimeError):
    """Raised when the bounded request queue is full."""


class DynamicBatcher:
    def __init__(
        self,
        infer: Callable[[Sequence[tuple[str, str]]], list[dict]],
        max_batch: int,
        max_wait_ms: int,
        max_queue: int,
    ) -> None:
        self.infer = infer
        self.max_batch = max(1, max_batch)
        self.max_wait_s = max(0, max_wait_ms) / 1000.0
        self._queue: asyncio.Queue[tuple[tuple[str, str], asyncio.Future]] = asyncio.Queue(
            maxsize=max(1, max_queue)
        )
        self._task: asyncio.Task | None = None
        self.batches = 0
        self.items = 0
        self.max_observed_batch = 0

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    @property
    def depth(self) -> int:
        return self._queue.qsize()

    async def submit(self, pair: tuple[str, str]) -> dict:
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        try:
            self._queue.put_nowait((pair, future))
        except asyncio.QueueFull as exc:
            raise OverloadedError("request queue is full") from exc
        return await future

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            pair, future = await self._queue.get()
            batch: list[tuple[tuple[str, str], asyncio.Future]] = [(pair, future)]
            deadline = loop.time() + self.max_wait_s
            while len(batch) < self.max_batch:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
                batch.append(item)

            pairs = [item[0] for item in batch]
            self.batches += 1
            self.items += len(pairs)
            self.max_observed_batch = max(self.max_observed_batch, len(pairs))
            try:
                results = await asyncio.to_thread(self.infer, pairs)
                for (_, waiter), result in zip(batch, results):
                    if not waiter.done():
                        waiter.set_result(result)
            except Exception as exc:  # pragma: no cover - defensive
                for _, waiter in batch:
                    if not waiter.done():
                        waiter.set_exception(exc)
