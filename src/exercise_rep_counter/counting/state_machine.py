"""Convert up/down/transition phase predictions into repetition counts."""

from collections.abc import Iterable


def repetition_event_indices(
    phases: Iterable[str], min_stable_frames: int = 3
) -> list[int]:
    """Return prediction indices where stable down-to-up cycles complete."""

    if min_stable_frames <= 0:
        raise ValueError("min_stable_frames must be positive")

    candidate: str | None = None
    candidate_frames = 0
    stable_phase: str | None = None
    saw_down = False
    events: list[int] = []

    for index, phase in enumerate(phases):
        if phase == "transition":
            candidate = None
            candidate_frames = 0
            continue
        if phase not in {"down", "up"}:
            raise ValueError(
                f"Unknown phase {phase!r}; expected 'down', 'up', or 'transition'"
            )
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
            events.append(index)
            saw_down = False

    return events


def count_repetitions(
    phases: Iterable[str], min_stable_frames: int = 3
) -> int:
    """Count stable down-to-up cycles, ignoring transition predictions."""

    return len(repetition_event_indices(phases, min_stable_frames))
