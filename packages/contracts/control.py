"""Per-execution cooperative cancellation, safe to inspect from inference threads."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import threading
import time


class ExecutionStopped(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class ExecutionControl:
    def __init__(self, deadline: float):
        self.deadline = deadline
        self._cancelled = threading.Event()
        self.reason = "cancelled"

    def cancel(self, reason: str = "cancelled") -> None:
        self.reason = reason
        self._cancelled.set()

    @property
    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    @property
    def should_stop(self) -> bool:
        return self._cancelled.is_set() or self.remaining <= 0

    def check(self) -> None:
        if self.remaining <= 0:
            raise ExecutionStopped("deadline_exceeded")
        if self._cancelled.is_set():
            raise ExecutionStopped(self.reason)

    def wait(self, seconds: float) -> None:
        """Interruptible sleep used by the CPU adapter, not a claim of GPU abort."""
        self.check()
        self._cancelled.wait(min(seconds, self.remaining))
        self.check()


_control: ContextVar[ExecutionControl | None] = ContextVar("execution_control", default=None)


def current_control() -> ExecutionControl | None:
    return _control.get()


def check_execution() -> None:
    control = current_control()
    if control is not None:
        control.check()


@contextmanager
def execution_context(control: ExecutionControl):
    token = _control.set(control)
    try:
        control.check()
        yield
        control.check()
    finally:
        _control.reset(token)
