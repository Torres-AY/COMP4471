"""Match predicted repetition events to annotated completion frames."""

from collections.abc import Sequence


def match_events(
    predicted_frames: Sequence[int],
    annotated_frames: Sequence[int],
    tolerance_frames: int = 15,
) -> dict[str, object]:
    """Greedily match nearest unique events within a frame tolerance."""

    if tolerance_frames < 0:
        raise ValueError("tolerance_frames cannot be negative")

    candidates = sorted(
        (
            abs(predicted - annotated),
            predicted_index,
            annotated_index,
        )
        for predicted_index, predicted in enumerate(predicted_frames)
        for annotated_index, annotated in enumerate(annotated_frames)
        if abs(predicted - annotated) <= tolerance_frames
    )
    used_predictions: set[int] = set()
    used_annotations: set[int] = set()
    matches: list[dict[str, int]] = []
    for error, predicted_index, annotated_index in candidates:
        if predicted_index in used_predictions or annotated_index in used_annotations:
            continue
        used_predictions.add(predicted_index)
        used_annotations.add(annotated_index)
        matches.append(
            {
                "predicted_frame": int(predicted_frames[predicted_index]),
                "annotated_frame": int(annotated_frames[annotated_index]),
                "frame_error": int(predicted_frames[predicted_index] - annotated_frames[annotated_index]),
            }
        )
    matches.sort(key=lambda item: item["annotated_frame"])
    return {
        "matches": matches,
        "missed_annotations": [
            int(frame)
            for index, frame in enumerate(annotated_frames)
            if index not in used_annotations
        ],
        "extra_predictions": [
            int(frame)
            for index, frame in enumerate(predicted_frames)
            if index not in used_predictions
        ],
    }
