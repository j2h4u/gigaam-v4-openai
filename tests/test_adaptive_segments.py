"""Hand-calculated examples of adaptive cuts and window commits."""

from dataclasses import replace

import pytest

from gigaam_service import gigaam_adapter as adapter


@pytest.fixture(autouse=True)
def sample_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=10))


@pytest.mark.parametrize(
    ("speech", "duration", "expected"),
    [
        ([], 120, ()),
        ([(0.0, 30.0)], 30, ((0, 300),)),
        # A pause at 29 s leaves only 2 s and must not split the tail.
        ([(0.0, 28.5), (29.5, 31.0)], 31, ((0, 310),)),
        # A 24 s pause is used before a forced cut in a 65 s group.
        ([(0.0, 23.5), (24.5, 65.0)], 65, ((0, 240), (240, 650))),
        # Longest target pause wins; equal lengths select the later one.
        ([(0.0, 24.5), (25.5, 28.5), (29.5, 55.0)], 55, ((0, 290), (290, 550))),
        ([(0.0, 24.8), (25.2, 28.0), (30.0, 55.0)], 55, ((0, 290), (290, 550))),
        # The first pause after 30 s wins, even if a later pause is longer.
        ([(0.0, 30.5), (31.5, 38.0), (40.0, 59.0)], 59, ((0, 310), (310, 590))),
        # Real gaps over 2 s create independent padded groups, including short groups.
        ([(1.0, 2.0), (7.0, 8.0)], 10, ((8, 22), (68, 82))),
        ([(1.0, 2.0), (4.0, 5.0)], 10, ((8, 52),)),
        ([(1.0, 2.0), (4.1, 5.0)], 10, ((8, 22), (39, 52))),
        # Recalculate after each cut, leaving the short final segment intact.
        ([(0.0, 28.5), (29.5, 57.5), (58.5, 85.0)], 85, ((0, 290), (290, 580), (580, 850))),
    ],
)
def test_adaptive_boundaries(
    speech: list[tuple[float, float]], duration: int, expected: tuple[tuple[int, int], ...]
) -> None:
    assert adapter._adaptive_boundaries(speech, [0.5] * (duration + 1), 1.0, duration * 10) == expected


@pytest.mark.parametrize(
    ("midpoint", "expected_cut"),
    [(24.9, 249), (25.0, 250), (25.1, 251), (29.9, 299), (30.0, 300), (30.1, 301)],
)
def test_pause_midpoint_sample_edges(midpoint: float, expected_cut: int) -> None:
    # Midpoint is one sample below, exactly on, or one sample above the 25/30 s edges.
    speech = [(0.0, midpoint - 0.1), (midpoint + 0.1, 65.0)]
    result = adapter._adaptive_boundaries(speech, [0.5] * 66, 1.0, 650)
    assert result[0][1] == expected_cut


@pytest.mark.parametrize(
    ("minima", "expected"),
    [([25, 35], 250), ([29, 31], 290), ([26, 30, 34], 300), ([45], 450)],
)
def test_forced_grid_minimum_ties_and_tail(minima: list[int], expected: int) -> None:
    probs = [0.9] * 66
    for index in minima:
        probs[index] = 0.1
    result = adapter._adaptive_boundaries([(0.0, 65.0)], probs, 1.0, 650)
    assert result == ((0, expected), (expected, 650))


@pytest.mark.parametrize(("midpoint", "expected"), [(49.9, 499), (50.0, 500), (50.1, 300)])
def test_five_second_tail_sample_edges(midpoint: float, expected: int) -> None:
    speech = [(0.0, midpoint - 0.1), (midpoint + 0.1, 55.0)]
    result = adapter._adaptive_boundaries(speech, [0.5] * 56, 1.0, 550)
    assert result == ((0, expected), (expected, 550))


def test_continuous_speech_has_no_synthetic_pause_and_hard_cap() -> None:
    probs = [0.9] * 121
    probs[37] = 0.1
    probs[75] = 0.1
    assert adapter._adaptive_boundaries([(0.0, 120.0)], probs, 1.0, 1200) == (
        (0, 370),
        (370, 750),
        (750, 1200),
    )


@pytest.mark.parametrize(
    ("boundaries", "final", "expected"),
    [
        ((), True, ((), None)),
        ((), False, ((), 1170)),
        (((600, 1169),), False, (((600, 1169),), 1170)),
        (((600, 1170),), False, (((600, 1170),), 1170)),
        (((600, 1171),), False, ((), 600)),
        (((0, 600), (600, 1171), (1180, 1200)), False, (((0, 600),), 600)),
        (((0, 600), (600, 1171), (1180, 1200)), True, (((0, 600), (600, 1171), (1180, 1200)), None)),
    ],
)
def test_adaptive_window(
    boundaries: tuple[tuple[int, int], ...],
    final: bool,
    expected: tuple[tuple[tuple[int, int], ...], int | None],
) -> None:
    assert adapter._adaptive_window(boundaries, 1200, final) == expected
