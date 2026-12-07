import pytest

from exercise_rep_counter.annotation.phase_csv import PhaseInterval
from exercise_rep_counter.counting import count_repetitions
from exercise_rep_counter.counting.evaluate import (
    annotated_repetition_count,
    annotated_repetition_events,
)
from exercise_rep_counter.counting.event_matching import match_events
from exercise_rep_counter.counting.state_machine import repetition_event_indices


def test_counts_only_stable_down_up_cycles():
    phases = [
        "up",
        "up",
        "up",
        "down",
        "down",
        "down",
        "up",
        "up",
        "up",
        "down",
        "down",
        "down",
    ]

    assert count_repetitions(phases, min_stable_frames=3) == 1


def test_ignores_short_phase_flips():
    phases = ["down", "down", "down", "up", "down", "down", "up", "up", "up"]

    assert count_repetitions(phases, min_stable_frames=3) == 1


def test_requires_positive_stability_and_binary_labels():
    with pytest.raises(ValueError, match="positive"):
        count_repetitions(["down", "up"], min_stable_frames=0)
    with pytest.raises(ValueError, match="Unknown phase"):
        count_repetitions(["unknown"])


def test_transition_breaks_unstable_phase_streak_without_dropping_cycle():
    phases = [
        "down",
        "down",
        "down",
        "transition",
        "up",
        "up",
        "up",
    ]

    assert count_repetitions(phases, min_stable_frames=3) == 1


def test_transition_resets_candidate_streak():
    phases = ["down", "down", "transition", "down", "up", "up", "up"]

    assert count_repetitions(phases, min_stable_frames=3) == 0


def test_ground_truth_count_requires_both_binary_phases():
    intervals = [
        PhaseInterval("video1", 0, 4, "down", "1"),
        PhaseInterval("video1", 5, 9, "up", "1"),
        PhaseInterval("video1", 10, 14, "down", "2"),
        PhaseInterval("video1", 15, 19, "transition", "2"),
        PhaseInterval("video1", 20, 24, "transition", "0"),
    ]

    assert annotated_repetition_count(intervals, "video1") == 1


def test_repetition_events_report_stable_up_confirmation_indices():
    phases = ["down", "down", "down", "up", "up", "up"]

    assert repetition_event_indices(phases, min_stable_frames=3) == [5]


def test_annotated_events_use_complete_repetition_up_end_frames():
    intervals = [
        PhaseInterval("video1", 0, 4, "down", "1"),
        PhaseInterval("video1", 5, 9, "up", "1"),
        PhaseInterval("video1", 10, 14, "down", "2"),
        PhaseInterval("video1", 15, 19, "transition", "2"),
    ]

    assert annotated_repetition_events(intervals, "video1") == [9]


def test_event_matching_reports_missed_and_extra_events():
    result = match_events([101, 250], [100, 200], tolerance_frames=5)

    assert result == {
        "matches": [
            {"predicted_frame": 101, "annotated_frame": 100, "frame_error": 1}
        ],
        "missed_annotations": [200],
        "extra_predictions": [250],
    }
