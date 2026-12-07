"""Convert binary up/down phase predictions into repetition counts."""

from collections.abc import Iterable


def count_repetitions(
    phases: Iterable[str], min_stable_frames: int = 3
) -> int:
    """Count stable down-to-up cycles in a sequence of phase predictions."""

    if min_stable_frames <= 0:
        raise ValueError("min_stable_frames must be positive")

    candidate: str | None = None
    candidate_frames = 0
    stable_phase: str | None = None
    saw_down = False
    repetitions = 0

    for phase in phases:
        if phase not in {"down", "up"}:
            raise ValueError(f"Unknown phase {phase!r}; expected 'down' or 'up'")
        if phase == candidate:
            candidate_frames += 1
        else:
            candidate = phase
            candidate_frames = 1
        if candidate_frames < min_stable_frames or candidate == stable_phase:
            continue

        stable_phase = candidate
        if stable_phase == "down":
            saw_down = True
        elif saw_down:
            repetitions += 1
            saw_down = False

    return repetitions
