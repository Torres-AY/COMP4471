"""Evaluate phase-model repetition counts against annotated repetitions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from exercise_rep_counter.annotation.phase_csv import (
    PhaseInterval,
    read_phase_intervals,
)
from exercise_rep_counter.data.manifest import read_manifest
from exercise_rep_counter.features.mediapipe import load_engineered_features
from exercise_rep_counter.features.preprocessing import FeatureNormalizer
from exercise_rep_counter.features.windows import _windows
from exercise_rep_counter.models.gru import GRUClassifier
from .event_matching import match_events
from .state_machine import repetition_event_indices


def annotated_repetition_count(
    intervals: list[PhaseInterval], video_id: str
) -> int:
    """Count rep IDs with both annotated down and up phases."""

    phases_by_rep: dict[str, set[str]] = {}
    for interval in intervals:
        if interval.video_id != video_id or interval.rep_id in {"", "0"}:
            continue
        if interval.phase not in {"down", "up"}:
            continue
        phases_by_rep.setdefault(interval.rep_id, set()).add(interval.phase)
    return sum({"down", "up"}.issubset(phases) for phases in phases_by_rep.values())


def annotated_repetition_events(
    intervals: list[PhaseInterval], video_id: str
) -> list[int]:
    """Return the end frame of each complete annotated up phase."""

    phases_by_rep: dict[str, set[str]] = {}
    up_ends: dict[str, int] = {}
    for interval in intervals:
        if interval.video_id != video_id or interval.rep_id in {"", "0"}:
            continue
        if interval.phase not in {"down", "up"}:
            continue
        phases_by_rep.setdefault(interval.rep_id, set()).add(interval.phase)
        if interval.phase == "up":
            up_ends[interval.rep_id] = max(
                interval.end_frame, up_ends.get(interval.rep_id, interval.end_frame)
            )
    return sorted(
        up_ends[rep_id]
        for rep_id, phases in phases_by_rep.items()
        if {"down", "up"}.issubset(phases)
    )


def evaluate_split(
    manifest_path: str | Path,
    annotations_path: str | Path,
    data_root: str | Path,
    checkpoint_path: str | Path,
    split: str,
    min_stable_frames: int = 3,
    stride: int = 1,
    event_tolerance_frames: int = 15,
    device: str | None = None,
) -> dict[str, object]:
    """Run a binary or transition-aware phase model and report count errors."""

    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(
        checkpoint_path, map_location=selected_device, weights_only=True
    )
    label_to_id = checkpoint["label_to_id"]
    if not {"down", "up"}.issubset(label_to_id) or set(label_to_id) - {
        "down",
        "up",
        "transition",
    }:
        raise ValueError("The checkpoint labels must be down/up, optionally transition")

    model = GRUClassifier(
        input_dim=checkpoint["input_dim"], num_classes=len(label_to_id)
    ).to(selected_device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = FeatureNormalizer.load(
        Path(data_root) / "phase_normalization.npz"
    )
    records = [record for record in read_manifest(manifest_path) if record.split == split]
    if not records:
        raise ValueError(f"No manifest records found for split {split!r}")
    intervals = read_phase_intervals(annotations_path)
    window_length = int(checkpoint["window_length"])
    inverse_labels = {index: label for label, index in label_to_id.items()}
    per_video: list[dict[str, object]] = []

    for record in records:
        features = normalizer.transform(load_engineered_features(record.feature_path))
        windows, centers = _windows(features, window_length, stride)
        if not len(windows):
            raise ValueError(f"No prediction windows available for {record.sample_id}")
        with torch.no_grad():
            logits = model(torch.from_numpy(windows).to(selected_device))
            prediction_ids = logits.argmax(dim=1).cpu().tolist()
        predictions = [inverse_labels[index] for index in prediction_ids]
        event_indices = repetition_event_indices(predictions, min_stable_frames)
        predicted_events = [int(centers[index]) for index in event_indices]
        annotated_events = annotated_repetition_events(intervals, record.sample_id)
        event_report = match_events(
            predicted_events, annotated_events, event_tolerance_frames
        )
        predicted_count = len(predicted_events)
        actual_count = len(annotated_events)
        per_video.append(
            {
                "video_id": record.sample_id,
                "actual": actual_count,
                "predicted": predicted_count,
                "absolute_error": abs(predicted_count - actual_count),
                "annotated_event_frames": annotated_events,
                "predicted_event_frames": predicted_events,
                "event_matches": event_report["matches"],
                "missed_events": event_report["missed_annotations"],
                "extra_events": event_report["extra_predictions"],
            }
        )

    errors = [int(result["absolute_error"]) for result in per_video]
    exact = sum(error == 0 for error in errors)
    return {
        "split": split,
        "videos": len(per_video),
        "total_actual": sum(int(result["actual"]) for result in per_video),
        "total_predicted": sum(int(result["predicted"]) for result in per_video),
        "mae": float(np.mean(errors)),
        "exact_count_accuracy": exact / len(per_video),
        "event_tolerance_frames": event_tolerance_frames,
        "event_matches": sum(len(result["event_matches"]) for result in per_video),
        "missed_events": sum(len(result["missed_events"]) for result in per_video),
        "extra_events": sum(len(result["extra_events"]) for result in per_video),
        "per_video": per_video,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/metadata/kaggle_processed_manifest.csv"),
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/annotations/kaggle_phases.csv"),
    )
    parser.add_argument(
        "--data-root", type=Path, required=True,
        help="Directory containing phase_normalization.npz",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="test"
    )
    parser.add_argument("--min-stable-frames", type=int, default=3)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--event-tolerance-frames", type=int, default=15)
    parser.add_argument("--device")
    args = parser.parse_args()
    result = evaluate_split(
        manifest_path=args.manifest,
        annotations_path=args.annotations,
        data_root=args.data_root,
        checkpoint_path=args.checkpoint,
        split=args.split,
        min_stable_frames=args.min_stable_frames,
        stride=args.stride,
        event_tolerance_frames=args.event_tolerance_frames,
        device=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
