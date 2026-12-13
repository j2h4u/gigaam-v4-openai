"""Table tests for the pure long-form segmentation rules.

Expected values are worked out by hand from the configured seconds, not from the code.
"""

from dataclasses import replace

import pytest

from gigaam_service import gigaam_adapter as adapter


@pytest.mark.parametrize(
    ("sample_rate", "boundaries", "window", "expected"),
    [
        # The final window always consumes everything and keeps every boundary.
        (1, [(0.0, 50.0), (80.0, 100.0)], (100, True), (100, [(0.0, 50.0), (80.0, 100.0)])),
        # Speech ending inside the 10 s edge (95 > 90) is deferred to the next window.
        (1, [(10.0, 30.0), (80.0, 95.0)], (100, False), (80, [(10.0, 30.0)])),
        # Ending exactly at the edge is not inside it: advance to the edge.
        (1, [(10.0, 30.0), (40.0, 90.0)], (100, False), (90, [(10.0, 30.0), (40.0, 90.0)])),
        # Speech ending early still advances to the edge, never less.
        (1, [(10.0, 30.0)], (100, False), (90, [(10.0, 30.0)])),
        # Silence in a non-final window advances to the edge.
        (1, [], (100, False), (90, [])),
        # 2 Hz: the edge is 200 - 20 = 180 samples; the end rounds to 191, the start to 20.
        (2, [(10.2, 95.4)], (200, False), (20, [])),
    ],
)
def test_window_advance(
    monkeypatch: pytest.MonkeyPatch,
    sample_rate: int,
    boundaries: list[tuple[float, float]],
    window: tuple[int, bool],
    expected: tuple[int, list[tuple[float, float]]],
) -> None:
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=sample_rate))
    monkeypatch.setattr(adapter, "SCHEDULING", replace(adapter.SCHEDULING, window_edge_seconds=10))
    advance = adapter._window_advance(boundaries, *window)
    assert (advance, boundaries) == expected


@pytest.mark.parametrize(
    ("segments", "groups"),
    [
        ([], []),
        ([(0.0, 1.0)], [(0, 0)]),
        # Gap 2.4 is within merge gap 2.0 plus tolerance 0.5.
        ([(0.0, 1.0), (3.4, 4.0)], [(0, 1)]),
        # Gap 2.6 is beyond it.
        ([(0.0, 1.0), (3.6, 4.0)], [(0, 0), (1, 1)]),
        # Gaps 1, 7, 1, 7: two merged pairs and a lone tail.
        ([(0.0, 1.0), (2.0, 3.0), (10.0, 11.0), (12.0, 13.0), (20.0, 21.0)], [(0, 1), (2, 3), (4, 4)]),
    ],
)
def test_vad_groups(
    monkeypatch: pytest.MonkeyPatch, segments: list[tuple[float, float]], groups: list[tuple[int, int]]
) -> None:
    monkeypatch.setattr(
        adapter,
        "SCHEDULING",
        replace(adapter.SCHEDULING, merge_gap_seconds=2.0, vad_boundary_tolerance_seconds=0.5),
    )
    assert adapter._vad_groups(segments) == groups


@pytest.mark.parametrize(
    ("segments", "group", "duration", "boundaries"),
    [
        # 0.5 s padding on both sides; 6 s fits into one 10 s segment.
        ([(1.0, 3.0), (4.0, 6.0)], (0, 1), 100.0, [(0.5, 6.5)]),
        # Padding is clamped to the start and the end of the audio.
        ([(0.2, 3.0)], (0, 0), 3.3, [(0.0, 3.3)]),
        # Only the segments of the group count.
        ([(0.0, 1.0), (5.0, 6.0), (7.0, 8.0)], (1, 2), 100.0, [(4.5, 8.5)]),
        # 0.5..14.5 is 14 s: gaps 1, 2, 0.5 with midpoints 3.5, 7, 9.25; the widest gap wins.
        ([(1.0, 3.0), (4.0, 6.0), (8.0, 9.0), (9.5, 14.0)], (0, 3), 100.0, [(0.5, 7.0), (7.0, 14.5)]),
        # The 5 s gap has midpoint 11.5, 11 s after 0.5, so the first cut takes the 0.5 s gap at 2.25;
        # from 2.25 the 5 s gap is within reach.
        ([(1.0, 2.0), (2.5, 9.0), (14.0, 16.0)], (0, 2), 100.0, [(0.5, 2.25), (2.25, 11.5), (11.5, 16.5)]),
        # Equal 1 s gaps at midpoints 2.5 and 4.5: the later cut wins.
        ([(1.0, 2.0), (3.0, 4.0), (5.0, 12.0)], (0, 2), 100.0, [(0.5, 4.5), (4.5, 12.5)]),
    ],
)
def test_vad_group_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    segments: list[tuple[float, float]],
    group: tuple[int, int],
    duration: float,
    boundaries: list[tuple[float, float]],
) -> None:
    monkeypatch.setattr(
        adapter,
        "SCHEDULING",
        replace(adapter.SCHEDULING, vad_pad_seconds=0.5, segment_seconds=10, vad_boundary_tolerance_seconds=0.0),
    )
    assert adapter._vad_group_boundaries(segments, group, duration) == boundaries


def test_default_segment_limit() -> None:
    assert adapter.SCHEDULING.direct_seconds == 30
    assert adapter.SCHEDULING.segment_seconds == 30
    assert adapter.SCHEDULING.adaptive_segment_seconds == 50
    assert adapter._vad_group_boundaries([(0.0, 29.8)], (0, 0), 30.0) == [(0.0, 30.0)]
