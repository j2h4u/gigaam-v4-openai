"""Admission of interactive and background transcriptions to the shared model."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from threading import Condition, Lock

from gigaam_service.config import AUDIO, SCHEDULING


class BackgroundBusyError(Exception):
    pass


def exceeds_dictation_upload(content_length: int | None) -> bool:
    """Tell from the declared request size that the upload cannot be a dictation."""
    return content_length is not None and content_length > SCHEDULING.dictation_body_bytes


def dictation(samples: int, *, native_wav: bool) -> bool:
    """Dictation is a native 16 kHz mono PCM16 WAV no longer than the dictation limit."""
    return native_wav and samples <= SCHEDULING.dictation_seconds * AUDIO.sample_rate


def next_ticket[T](interactive: Sequence[T], background: Sequence[T], *, active: bool) -> T | None:
    """Name the waiting ticket the free model admits next: interactive first, FIFO within each class."""
    if active:
        return None
    if interactive:
        return interactive[0]
    if background:
        return background[0]
    return None


class InferenceGate:
    def __init__(self) -> None:
        self._condition = Condition()
        self._waiting: tuple[deque[object], deque[object]] = (deque(), deque())
        self._active = False
        self._background = Lock()

    @contextmanager
    def job(self) -> Iterator[None]:
        """Hold the single background slot or raise BackgroundBusyError."""
        if not self._background.acquire(blocking=False):
            raise BackgroundBusyError
        try:
            yield
        finally:
            self._background.release()

    @contextmanager
    def hold(self, *, interactive: bool) -> Iterator[None]:
        ticket = object()
        queue = self._waiting[0 if interactive else 1]
        with self._condition:
            queue.append(ticket)
            try:
                self._condition.wait_for(lambda: next_ticket(*self._waiting, active=self._active) is ticket)
            except BaseException:
                queue.remove(ticket)
                self._condition.notify_all()
                raise
            queue.popleft()
            self._active = True
        try:
            yield
        finally:
            with self._condition:
                self._active = False
                self._condition.notify_all()


class RequestLease:
    """Holds a request's background reservation until the request closes the lease."""

    def __init__(self, gate: InferenceGate) -> None:
        self.gate = gate
        self._stack = ExitStack()
        self._reserved = False

    @property
    def reserved(self) -> bool:
        return self._reserved

    def reserve(self) -> None:
        if not self._reserved:
            self._stack.enter_context(self.gate.job())
            self._reserved = True

    def close(self) -> None:
        self._reserved = False
        self._stack.close()


def admit(lease: RequestLease, samples: int, *, native_wav: bool) -> bool:
    """Run dictation interactively; reserve the background slot for everything else and return False."""
    if lease.reserved or not dictation(samples, native_wav=native_wav):
        lease.reserve()
        return False
    return True
