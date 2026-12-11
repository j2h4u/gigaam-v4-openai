"""Stateful models of model admission and background reservation."""

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, precondition, rule

from gigaam_service.config import AUDIO, SCHEDULING
from gigaam_service.scheduling import BackgroundBusyError, InferenceGate, RequestLease, admit, next_ticket

DICTATION_SAMPLES = SCHEDULING.dictation_seconds * AUDIO.sample_rate

# Fixed, derandomized budget: the same event sequences run on every gate and finish in seconds.
MODEL_SETTINGS = settings(
    max_examples=200,
    stateful_step_count=40,
    derandomize=True,
    database=None,
    deadline=None,
    print_blob=False,
)


def _has_waiting(machine: AdmissionMachine) -> bool:
    return bool(machine.model_waiting)


def _has_holder(machine: AdmissionMachine) -> bool:
    return machine.model_active is not None


class AdmissionMachine(RuleBasedStateMachine):
    """Drives next_ticket through the gate's queue bookkeeping against an arrival-order model."""

    def __init__(self) -> None:
        super().__init__()
        self.queues: tuple[deque[int], deque[int]] = (deque(), deque())
        self.holders: set[int] = set()
        self.arrivals = 0
        # Model: arrival number -> interactive flag for every waiting ticket.
        self.model_waiting: dict[int, bool] = {}
        self.model_active: int | None = None

    @rule(interactive=st.booleans())
    def enqueue(self, *, interactive: bool) -> None:
        self.arrivals += 1
        self.queues[0 if interactive else 1].append(self.arrivals)
        self.model_waiting[self.arrivals] = interactive

    @precondition(_has_waiting)
    @rule(data=st.data())
    def cancel(self, data: st.DataObject) -> None:
        ticket = data.draw(st.sampled_from(sorted(self.model_waiting)))
        self.queues[0 if self.model_waiting.pop(ticket) else 1].remove(ticket)

    @rule()
    def grant(self) -> None:
        ticket = next_ticket(*self.queues, active=bool(self.holders))
        assert ticket == self.expected_grant()
        if ticket is None:
            return
        interactive = self.model_waiting.pop(ticket)
        granted = self.queues[0 if interactive else 1].popleft()
        assert granted == ticket
        self.holders.add(ticket)
        self.model_active = ticket

    @precondition(_has_holder)
    @rule()
    def release(self) -> None:
        self.holders.clear()
        self.model_active = None

    def expected_grant(self) -> int | None:
        if self.model_active is not None or not self.model_waiting:
            return None
        interactive = [ticket for ticket, flag in self.model_waiting.items() if flag]
        return min(interactive or self.model_waiting)

    @invariant()
    def one_active_holder(self) -> None:
        assert len(self.holders) <= 1
        assert self.holders == ({self.model_active} if self.model_active is not None else set())

    @invariant()
    def queues_hold_waiting_tickets_in_arrival_order(self) -> None:
        for interactive, queue in zip((True, False), self.queues, strict=True):
            assert list(queue) == sorted(t for t, flag in self.model_waiting.items() if flag is interactive)

    @invariant()
    def interactive_precedes_background(self) -> None:
        ticket = next_ticket(*self.queues, active=False)
        if any(self.model_waiting.values()):
            assert ticket is not None
            assert self.model_waiting[ticket]


class CountingGate(InferenceGate):
    def __init__(self) -> None:
        super().__init__()
        self.acquired = 0
        self.released = 0

    @contextmanager
    def job(self) -> Iterator[None]:
        with super().job():
            self.acquired += 1
            try:
                yield
            finally:
                self.released += 1


class ReservationMachine(RuleBasedStateMachine):
    """Drives real leases over one gate against a model of the single background slot."""

    leases = Bundle("leases")

    def __init__(self) -> None:
        super().__init__()
        self.gate = CountingGate()
        self.opened: list[RequestLease] = []
        self.model_owner: int | None = None
        self.model_releases = 0

    @rule(target=leases)
    def open_lease(self) -> int:
        self.opened.append(RequestLease(self.gate))
        return len(self.opened) - 1

    @rule(lease=leases)
    def reserve(self, lease: int) -> None:
        if self.model_owner not in {None, lease}:
            with pytest.raises(BackgroundBusyError):
                self.opened[lease].reserve()
            return
        self.opened[lease].reserve()
        self.model_owner = lease

    @rule(lease=leases, dictation=st.booleans(), native_wav=st.booleans())
    def admit_request(self, lease: int, *, dictation: bool, native_wav: bool) -> None:
        samples = DICTATION_SAMPLES if dictation else DICTATION_SAMPLES + 1
        if self.model_owner != lease and dictation and native_wav:
            assert admit(self.opened[lease], samples, native_wav=native_wav) is True
            return
        if self.model_owner not in {None, lease}:
            with pytest.raises(BackgroundBusyError):
                admit(self.opened[lease], samples, native_wav=native_wav)
            return
        assert admit(self.opened[lease], samples, native_wav=native_wav) is False
        self.model_owner = lease

    @rule(lease=leases)
    def close(self, lease: int) -> None:
        self.opened[lease].close()
        if self.model_owner == lease:
            self.model_owner = None
            self.model_releases += 1

    @invariant()
    def at_most_one_background_reservation(self) -> None:
        reserved = [index for index, lease in enumerate(self.opened) if lease.reserved]
        assert reserved == ([] if self.model_owner is None else [self.model_owner])
        assert self.gate._background.locked() is (self.model_owner is not None)

    @invariant()
    def reservation_released_exactly_once(self) -> None:
        assert self.gate.released == self.model_releases
        assert self.gate.acquired - self.gate.released == (self.model_owner is not None)

    def teardown(self) -> None:
        for lease in self.opened:
            lease.close()
        assert not self.gate._background.locked()
        assert self.gate.acquired == self.gate.released


TestAdmissionModel = AdmissionMachine.TestCase
TestAdmissionModel.settings = MODEL_SETTINGS
TestReservationModel = ReservationMachine.TestCase
TestReservationModel.settings = MODEL_SETTINGS
