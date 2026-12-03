"""Track provenance identifies the captured arrays, even after their source changes."""

import hashlib

import numpy as np
from interactionbench_codance.replay import PartnerReplay
from interactionbench_codance.tracks import PoseTrack, read_track


def test_pose_and_replay_identities_are_captured_with_the_arrays(tmp_path):
    path = tmp_path / "track.npz"
    np.savez(
        path,
        times_s=[0.0],
        positions=[[1, 2, 3]],
        quaternions=[[1, 0, 0, 0]],
        configurations=[[0.0]],
        velocities=[[0.0]],
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pose = PoseTrack(path)
    replay = PartnerReplay(path, 1, 1, ())
    _, _, captured = read_track(path, "times_s", positions=3)
    path.write_bytes(b"replaced after capture")
    assert captured == pose.sha256 == replay.sha256 == digest
    assert pose.at(0, interpolate=False)[0].tolist() == [1, 2, 3]
    assert replay.sample(0)[0].tolist() == [0.0]
