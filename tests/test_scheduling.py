import threading
from collections import deque
from collections.abc import Callable

import pytest

from gigaam_service.config import AUDIO, SCHEDULING
from gigaam_service.scheduling import (
    BackgroundBusyError,
    InferenceGate,
    RequestLease,
    admit,
    dictation,
    exceeds_dictation_upload,
)

DICTATION_SAMPLES = SCHEDULING.dictation_seconds * AUDIO.sample_rate


def _admission_order(arrivals: list[tuple[str, bool]]) -> list[str]:
    """Queue every arrival behind a held model in the given order, then release and record grants."""
    gate = InferenceGate()
    order: list[str] = []
    queued = [threading.Event() for _ in arrivals]

    class ObservedQueue(deque[object]):
        def append(self, item: object) -> None:
            super().append(item)
            queued[sum(map(len, gate._waiting)) - 1].set()

    gate._waiting = (ObservedQueue(), ObservedQueue())

    def work(name: str, interactive: bool) -> None:
        with gate.hold(interactive=interactive):
            order.append(name)

    threads = []
    with gate.hold(interactive=False):
        for name, interactive in arrivals:
            thread = threading.Thread(target=work, args=(name, interactive))
            thread.start()
            threads.append(thread)
            assert queued[len(threads) - 1].wait(timeout=5)
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    return order


@pytest.mark.parametrize(
    "arrivals",
    [
        [("background-1", False), ("background-2", False), ("short-1", True), ("short-2", True)],
        [("background-1", False), ("short-1", True), ("background-2", False), ("short-2", True)],
        [("short-1", True), ("background-1", False), ("short-2", True), ("background-2", False)],
        [("short-1", True), ("short-2", True), ("background-1", False), ("background-2", False)],
    ],
)
def test_interactive_overtakes_waiting_background_fifo(arrivals: list[tuple[str, bool]]) -> None:
    assert _admission_order(arrivals) == ["short-1", "short-2", "background-1", "background-2"]


class _NoWaitCondition(threading.Condition):
    """Evaluates the admission predicate once and abandons the wait instead of blocking."""

    def wait_for[T](self, predicate: Callable[[], T], timeout: float | None = None) -> T:
        del timeout
        if result := predicate():
            return result
        raise TimeoutError


def test_abandoned_wait_leaves_no_ticket_behind() -> None:
    gate = InferenceGate()
    gate._condition = _NoWaitCondition()
    with gate.hold(interactive=False):
        for interactive in (True, False):
            with pytest.raises(TimeoutError), gate.hold(interactive=interactive):
                pass
        assert gate._waiting == (deque(), deque())
    with gate.hold(interactive=False):
        assert gate._active


def test_repeated_release_does_not_free_the_next_holder() -> None:
    gate = InferenceGate()
    first = gate.hold(interactive=True)
    first.__enter__()
    first.__exit__(None, None, None)
    with gate.hold(interactive=False):
        assert first.__exit__(None, None, None) is False
        assert gate._active
    assert not gate._active


def test_close_after_close_keeps_another_lease_reserved() -> None:
    gate = InferenceGate()
    first, second = RequestLease(gate), RequestLease(gate)
    first.reserve()
    first.close()
    second.reserve()
    first.close()
    assert second.reserved
    with pytest.raises(BackgroundBusyError), gate.job():
        pass
    second.close()


def test_reserve_after_close_takes_the_slot_again() -> None:
    gate = InferenceGate()
    lease = RequestLease(gate)
    lease.reserve()
    lease.close()
    lease.reserve()
    assert lease.reserved
    with pytest.raises(BackgroundBusyError), gate.job():
        pass
    lease.close()
    with gate.job():
        pass


def test_dictation_upload_bound_covers_pcm_and_envelope() -> None:
    assert SCHEDULING.dictation_body_bytes == 1200 * 32_000 + SCHEDULING.dictation_envelope_bytes


@pytest.mark.parametrize(
    ("content_length", "exceeds"),
    [
        (None, False),
        (0, False),
        (SCHEDULING.dictation_body_bytes, False),
        (SCHEDULING.dictation_body_bytes + 1, True),
    ],
)
def test_exceeds_dictation_upload_bound(content_length: int | None, exceeds: bool) -> None:
    assert exceeds_dictation_upload(content_length) is exceeds


@pytest.mark.parametrize(
    ("samples", "native_wav", "expected"),
    [
        (1, True, True),
        (DICTATION_SAMPLES, True, True),
        (DICTATION_SAMPLES + 1, True, False),
        (1, False, False),
        (DICTATION_SAMPLES, False, False),
    ],
)
def test_dictation_requires_native_wav_within_limit(samples: int, native_wav: bool, expected: bool) -> None:
    assert dictation(samples, native_wav=native_wav) is expected


def test_background_admission_and_release() -> None:
    gate = InferenceGate()
    first, second, short = RequestLease(gate), RequestLease(gate), RequestLease(gate)
    assert admit(first, DICTATION_SAMPLES + 1, native_wav=True) is False
    assert first.reserved
    with pytest.raises(BackgroundBusyError):
        admit(second, 1, native_wav=False)
    assert admit(short, DICTATION_SAMPLES, native_wav=True) is True
    assert not short.reserved
    first.close()
    assert admit(second, 1, native_wav=False) is False
    second.close()
    short.close()
    with gate.job():
        pass


def test_reserved_dictation_remains_background() -> None:
    gate = InferenceGate()
    lease = RequestLease(gate)
    lease.reserve()
    try:
        assert admit(lease, 1, native_wav=True) is False
        with pytest.raises(BackgroundBusyError), gate.job():
            pass
    finally:
        lease.close()


def test_lease_holds_one_reservation_until_close() -> None:
    gate = InferenceGate()
    lease = RequestLease(gate)
    lease.reserve()
    lease.reserve()
    with pytest.raises(BackgroundBusyError), gate.job():
        pass
    lease.close()
    assert not lease.reserved
    with gate.job():
        pass
    lease.close()
