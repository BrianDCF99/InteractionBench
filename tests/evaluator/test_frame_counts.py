"""Frame counts of a clip (283 / 282 native frames at 59.94 Hz, 142 / 141 at 29.97 Hz) and the
interaction window on them (docs/frame_counts.md).
Made-up motion only; the counts, rates and window frames are the golden numbers.
"""

import json

import numpy as np
import pytest
from test_adapters import CFG
from test_ib_adapter import MODEL, STEP_NS, make_qpos, resync, write_fixture

from evalkit import ib_physics as IP
from evalkit.adapters.common import stride_indices
from evalkit.adapters.ib import convert_reference
from evalkit.scenarios.windows import find_contact_windows, window_mask

STEP_30 = 33_366_700  # 29.97 Hz


def clip_with(tmp_path, n, step_ns):
    """A fixture whose reference (and the human import beside it) has n native samples step_ns
    apart, converted by the adapter."""
    d = write_fixture(tmp_path)
    imp = d / "import" / "joint-motion.json"
    jm = json.loads(imp.read_text())
    times = [i * step_ns for i in range(n)]
    jm["times_ns"] = times
    for i, a in enumerate(sorted(jm["actors"])):
        jm["actors"][a]["positions"] = (
            np.arange(n)[:, None, None] * 0.001 + i + np.zeros((n, 22, 3))
        ).tolist()
    imp.write_text(json.dumps(jm))
    ref = json.loads((d / "reference.json").read_text())
    ref["times_ns"] = times
    for i, a in enumerate(sorted(ref["actors"])):
        ref["actors"][a]["qpos"] = make_qpos(n, i).tolist()
    (d / "reference.json").write_text(json.dumps(ref))
    resync(d)
    return d, convert_reference(
        d / "reference.json", d / MODEL, d / "import", CFG, clip_id="999", method="ib_gmr"
    )


@pytest.mark.parametrize(
    "native, step, kept, last_native, stride",
    [
        (
            283,
            STEP_NS,
            142,
            282,
            2,
        ),  # Brian's 283-frame clip at 59.94 Hz: every 2nd frame, 142 frames, the last native frame is used  # noqa: E501 (retained literal/expectation)
        (
            282,
            STEP_NS,
            141,
            280,
            2,
        ),  # a 282-frame run: 141 frames, the last native frame (281) is dropped
        (
            284,
            STEP_NS,
            142,
            282,
            2,
        ),  # 284 native frames: 142 kept, the last native frame (283) is dropped
        (142, STEP_30, 142, 141, 1),  # a 142-frame run already at 29.97 Hz: nothing dropped
        (141, STEP_30, 141, 140, 1),
    ],
)
def test_native_frame_count_to_kept_frames(tmp_path, native, step, kept, last_native, stride):
    d, clip = clip_with(tmp_path, native, step)
    assert (
        clip.n_frames == kept
        and clip.pos_r1.shape[0] == kept
        and clip.pos_h1.shape[0] == kept
        and clip.qpos_r2.shape[0] == kept
    )
    assert clip.fps == pytest.approx(1e9 / (step * stride), rel=1e-9) and clip.fps == pytest.approx(
        29.97, abs=1e-3
    )
    prov = json.loads(clip.provenance)
    assert (
        prov["stride"] == stride
        and prov["robot_frames_native"] == native
        and prov["robot_frames_used"] == {"first": 0, "last": last_native, "n": kept}
    )
    q = make_qpos(native, 0)
    np.testing.assert_allclose(clip.qpos_r1[0], q[0])
    np.testing.assert_allclose(
        clip.qpos_r1[-1], q[last_native]
    )  # frame i = native frame i * stride
    np.testing.assert_array_equal(stride_indices(native, stride)[[0, -1]], [0, last_native])
    assert clip.pos_h1[-1, 0, 0] == pytest.approx(
        0.001 * last_native
    )  # the human is cut the same way


@pytest.mark.parametrize(
    "frames, rate, window_frames, start_s, end_s",
    [
        (141, 29.97, 73, 2.27, 4.70),  # docs/frame_counts.md: the GMR run, [68, 141)
        (142, 30.0, 74, 2.27, 4.73),  # the OmniRetarget run at 30.0 Hz, [68, 142)
        (142, 29.97, 74, 2.27, 4.74),
    ],
)  # a 142-frame run at 29.97 Hz (the human, or a 283-frame run kept every 2nd frame)
def test_window_golden_frames_and_times(frames, rate, window_frames, start_s, end_s):
    d = np.concatenate(
        [np.full(68, 1.0), np.full(frames - 68, 0.1)]
    )  # hands together from frame 68 to the end
    (w,) = find_contact_windows(d, 0.35, 5, 0.05)
    assert (
        w == (68, frames)
        and w[1] - w[0] == window_frames
        and window_mask(frames, [w]).sum() == window_frames
    )
    assert w[0] / rate == pytest.approx(start_s, abs=0.005) and w[1] / rate == pytest.approx(
        end_s, abs=0.005
    )


def test_one_frame_count_difference_changes_the_window_by_exactly_one_frame():
    for_141 = find_contact_windows(
        np.concatenate([np.full(68, 1.0), np.full(73, 0.1)]), 0.35, 5, 0.05
    )
    for_142 = find_contact_windows(
        np.concatenate([np.full(68, 1.0), np.full(74, 0.1)]), 0.35, 5, 0.05
    )
    assert for_141 == [(68, 141)] and for_142 == [(68, 142)]


@pytest.mark.parametrize(
    "last_state_s, observed, complete",
    [
        (4.705, 142, True),  # states to 4.705 s cover the last kept frame (282 / 59.94 = 4.7047 s)
        (4.700, 141, False),
    ],
)  # the last state is 4.7 ms before the last kept frame: more than half the 5 ms sampling interval
def test_outcome_coverage_of_a_283_frame_clip(last_state_s, observed, complete):
    idx = np.arange(0, 283, 2)
    t_keep = idx * STEP_NS / 1e9
    st = np.arange(0, last_state_s + 1e-9, 0.005)
    al = IP.align_samples(t_keep, st, 29.97)
    assert (
        al["frames_total"] == 142
        and al["frames_observed"] == observed
        and al["complete"] is complete
    )
    assert al["max_sample_time_error_ms"] <= al["tolerance_ms"] and al["sample_index"][0] == 0
    assert st[al["sample_index"][-1]] == pytest.approx(t_keep[observed - 1], abs=0.0025 + 1e-9)
