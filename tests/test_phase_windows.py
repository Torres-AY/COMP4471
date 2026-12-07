import numpy as np

from exercise_rep_counter.data.manifest import SampleRecord, write_manifest
from exercise_rep_counter.features.phase_windows import build_phase_windows


def test_phase_windows_can_ignore_transition_centers(tmp_path):
    features_path = tmp_path / "features.npz"
    np.savez(
        features_path,
        normalized_landmarks=np.zeros((60, 33, 4), dtype=np.float32),
    )
    manifest_path = tmp_path / "manifest.csv"
    write_manifest(
        [
            SampleRecord(
                sample_id="video1",
                dataset="test",
                subject_id="s1",
                exercise="pushup",
                source_path="video1.mp4",
                feature_path=str(features_path),
                num_frames=60,
                split="train",
            )
        ],
        manifest_path,
    )
    annotations_path = tmp_path / "annotations.csv"
    annotations_path.write_text(
        "video_id,start_frame,end_frame,phase,rep_id\n"
        "video1,0,19,down,1\n"
        "video1,20,29,transition,1\n"
        "video1,30,59,up,1\n",
        encoding="utf-8",
    )

    datasets, _ = build_phase_windows(
        manifest_path,
        annotations_path,
        window_length=10,
        stride=1,
        ignored_phases={"transition"},
    )

    assert set(datasets["train"].labels) == {"down", "up"}
    assert len(datasets["train"].labels) == 41
