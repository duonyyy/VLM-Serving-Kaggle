"""Bounded ownership of blocking work: cancellation never unlocks a live thread."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from packages.contracts.control import ExecutionControl, execution_context


class ExecutionCapacityError(RuntimeError):
    pass


class ExecutionPool:
    def __init__(self, lock: asyncio.Lock | None = None, max_pending: int = 8):
        self.lock = lock if lock is not None else asyncio.Lock()
        self.max_pending = max_pending
        self.jobs: dict[asyncio.Task[Any], ExecutionControl] = {}
        self.closing = False

    def submit(self, control: ExecutionControl, function: Callable, *args: Any) -> asyncio.Task:
        if self.closing or len(self.jobs) >= self.max_pending:
            raise ExecutionCapacityError("Worker execution capacity exhausted")
        task = asyncio.create_task(self._run(control, function, args))
        self.jobs[task] = control
        task.add_done_callback(self._finished)
        return task

    def _finished(self, task: asyncio.Task) -> None:
        self.jobs.pop(task, None)
        if not task.cancelled():
            task.exception()  # Consume background failures after an HTTP waiter leaves.

    async def _run(self, control: ExecutionControl, function: Callable, args: tuple) -> Any:
        while self.lock.locked():
            control.check()
            await asyncio.sleep(min(0.02, control.remaining))
        control.check()
        async with self.lock:
            control.check()

            def invoke():
                with execution_context(control):
                    return function(*args)

            thread = asyncio.create_task(asyncio.to_thread(invoke))
            try:
                return await asyncio.shield(thread)
            except asyncio.CancelledError:
                control.cancel()
                # Even repeated coroutine cancellation cannot end thread ownership.
                while not thread.done():
                    try:
                        await asyncio.shield(thread)
                    except asyncio.CancelledError:
                        control.cancel()
                    except Exception:
                        break
                if not thread.cancelled():
                    thread.exception()
                raise

    async def close(self) -> None:
        self.closing = True
        for control in list(self.jobs.values()):
            control.cancel("worker_shutdown")
        # A non-cooperative backend must drain or be terminated by its supervisor.
        # Never claim it stopped just because a grace period elapsed.
        while self.jobs:
            tasks = list(self.jobs)
            try:
                await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
            except asyncio.CancelledError:
                continue
