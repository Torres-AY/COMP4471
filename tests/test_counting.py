import pytest

from exercise_rep_counter.annotation.phase_csv import PhaseInterval
from exercise_rep_counter.counting import count_repetitions
from exercise_rep_counter.counting.evaluate import annotated_repetition_count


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
        count_repetitions(["transition"])


def test_ground_truth_count_requires_both_binary_phases():
    intervals = [
        PhaseInterval("video1", 0, 4, "down", "1"),
        PhaseInterval("video1", 5, 9, "up", "1"),
        PhaseInterval("video1", 10, 14, "down", "2"),
        PhaseInterval("video1", 15, 19, "transition", "2"),
        PhaseInterval("video1", 20, 24, "transition", "0"),
    ]

    assert annotated_repetition_count(intervals, "video1") == 1
