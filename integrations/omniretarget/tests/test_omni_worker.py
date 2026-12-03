"""The worker reads effective joint limits from compiled models."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from omni_fixtures import (
    G1_JOINTS,
    UPSTREAM_MODEL,
    g1_layout_xml,
    install_fake_holosoma,
    write_worker_request,
)

mujoco = pytest.importorskip("mujoco")

from interactionbench_omni.worker import (  # noqa: E402
    PROTOCOL_VERSION,
    _compute_bound_overrides,
    _parse_physical_limits,
)


def test_omni_uses_compiled_joint_limits(tmp_path: Path) -> None:
    degrees = tmp_path / "degrees.xml"
    degrees.write_text(g1_layout_xml(angle="degree", ranges={G1_JOINTS[0]: (-90.0, 90.0)}))
    limits = _parse_physical_limits(degrees)
    assert set(limits) == {G1_JOINTS[0]}
    assert limits[G1_JOINTS[0]]["range"] == pytest.approx((-math.pi / 2, math.pi / 2))
    assert limits[G1_JOINTS[0]]["axis"] == (0.0, 1.0, 0.0)
    assert limits[G1_JOINTS[0]]["qposadr"] == 7


def test_default_classes_and_includes_are_honoured(tmp_path: Path) -> None:
    (tmp_path / "limits.xml").write_text(
        """
<mujoco>
  <default><default class="tight"><joint limited="true" range="-0.5 0.5"/></default></default>
</mujoco>
"""
    )
    model = tmp_path / "model.xml"
    model.write_text(
        g1_layout_xml()
        .replace("<worldbody>", '<include file="limits.xml"/><worldbody>')
        .replace(
            f'<joint name="{G1_JOINTS[3]}" type="hinge" axis="0 1 0"/>',
            f'<joint name="{G1_JOINTS[3]}" type="hinge" axis="0 1 0" class="tight"/>',
        )
    )
    limits = _parse_physical_limits(model)
    assert set(limits) == {G1_JOINTS[3]}
    assert limits[G1_JOINTS[3]]["range"] == pytest.approx((-0.5, 0.5))


def test_unlimited_joints_contribute_no_bound(tmp_path: Path) -> None:
    model = tmp_path / "free.xml"
    model.write_text(g1_layout_xml())
    assert _parse_physical_limits(model) == {}


def _upstream(tmp_path: Path, **kwargs):
    path = tmp_path / "upstream.xml"
    path.write_text(g1_layout_xml(**kwargs))
    return mujoco.MjModel.from_xml_path(str(path))


def test_bounds_intersect_physical_upstream_and_manual(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path, ranges={G1_JOINTS[0]: (-2.0, 2.0)})
    physical = {G1_JOINTS[0]: {"range": (-1.0, 3.0), "axis": (0.0, 1.0, 0.0), "qposadr": 7}}
    lb, ub, audit = _compute_bound_overrides(upstream, physical, {7: -1.5}, {7: 1.5})
    assert lb["7"] == -1.0 and ub["7"] == 1.5
    assert audit[G1_JOINTS[0]]["lb_was_tightened"] is True
    assert audit[G1_JOINTS[0]]["ub_was_tightened"] is True


def test_axis_coordinate_and_intersection_errors(tmp_path: Path) -> None:
    upstream = _upstream(tmp_path, ranges={G1_JOINTS[0]: (-2.0, 2.0)})
    with pytest.raises(ValueError, match="Axis mismatch"):
        _compute_bound_overrides(
            upstream,
            {G1_JOINTS[0]: {"range": (-1.0, 1.0), "axis": (1.0, 0.0, 0.0), "qposadr": 7}},
            {},
            {},
        )
    with pytest.raises(ValueError, match="Coordinate mismatch"):
        _compute_bound_overrides(
            upstream,
            {G1_JOINTS[0]: {"range": (-1.0, 1.0), "axis": (0.0, 1.0, 0.0), "qposadr": 8}},
            {},
            {},
        )
    with pytest.raises(ValueError, match="Empty joint limit intersection"):
        _compute_bound_overrides(
            upstream,
            {G1_JOINTS[0]: {"range": (2.5, 3.0), "axis": (0.0, 1.0, 0.0), "qposadr": 7}},
            {},
            {},
        )
    with pytest.raises(ValueError, match="not found in upstream"):
        _compute_bound_overrides(
            upstream,
            {"ghost": {"range": (0.0, 1.0), "axis": (0.0, 1.0, 0.0), "qposadr": 7}},
            {},
            {},
        )


def test_worker_rejects_other_protocol_versions(tmp_path: Path) -> None:
    import json

    import numpy as np
    from interactionbench_omni.worker import main

    request = {
        "protocol_version": 1,
        "actor_ids": ["a", "b"],
        "actor_prefixes": {"a": "p1_", "b": "p2_"},
        "physical_model_path": "legacy.xml",
    }
    (tmp_path / "request.json").write_text(json.dumps(request))
    np.savez(tmp_path / "request.npz", times=np.zeros(1))
    assert PROTOCOL_VERSION == 2
    assert main(tmp_path) == 2
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["status"] == "fatal" and "protocol_version 1" in result["error"]
    assert result["protocol_version"] == 2
    assert len(result["worker_sha256"]) == 64
    assert str(tmp_path) not in json.dumps(result)


# ---------------------------------------------------------------------------
# main() against stand-in holosoma modules
# ---------------------------------------------------------------------------


@pytest.fixture
def run_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run main() on a generated request; holosoma is a stand-in written per test."""
    import sys

    from interactionbench_omni.worker import main

    def purge() -> None:
        for name in [m for m in sys.modules if m.split(".")[0] == "holosoma_retargeting"]:
            del sys.modules[name]

    monkeypatch.setattr(sys, "path", list(sys.path))
    runs: list[str] = []

    def run(modes: str, height: float = 1.32) -> tuple[int, dict, Path]:
        import json

        purge()  # fresh stand-in modules, so each run counts its own retargeters
        runs.append(modes)
        holosoma = tmp_path / "holosoma"
        install_fake_holosoma(holosoma, modes, height)
        work = tmp_path / f"work{len(runs)}"
        write_worker_request(work, holosoma)
        code = main(work)
        return code, json.loads((work / "result.json").read_text()), work

    yield run
    purge()


def test_worker_success_records_completed_patch_check_and_times(run_worker) -> None:
    import json

    import numpy as np

    code, result, work = run_worker("ok,ok")
    assert code == 0 and result["status"] == "ok"
    assert result["patch_verified"] is True
    for meta in result["actor_meta"].values():
        assert meta["patch_check"] == "passed" and meta["patch_verified"] is True
        assert meta["phase"] == "done"
        assert meta["completed_phases"] == [
            "import_upstream",
            "prepare_inputs",
            "build_retargeter",
            "patch_check",
            "solve",
            "validate_output",
        ]
    with np.load(work / "result.npz") as npz:
        assert sorted(npz.files) == ["qpos_0", "qpos_1", "times"]
        with np.load(work / "request.npz") as request:
            assert np.array_equal(npz["times"], request["times"])
        assert npz["qpos_0"].shape == (3, 36)
    assert result["normalization"]["robot_height_m"] == 1.32
    bounds = result["bounds"]
    assert bounds["upstream_model"] == UPSTREAM_MODEL
    assert "physical_model_path" not in bounds["per_actor"]["a"]
    assert "holosoma_root" not in result and "physical_model_paths" not in result
    assert str(work.parent) not in json.dumps(result)


def test_worker_failures_before_and_after_the_patch_check(run_worker) -> None:
    code, result, work = run_worker("construct_error,solve_error")
    assert code == 1 and result["status"] == "failed"
    before, after = result["actor_meta"]["a"], result["actor_meta"]["b"]
    assert before["status"] == "failed" and before["error_type"] == "ValueError"
    assert before["phase"] == "build_retargeter"
    assert before["patch_check"] == "not_run" and before["patch_verified"] is False
    assert after["error_type"] == "ValueError" and "QP infeasible" in after["error"]
    assert after["phase"] == "solve" and "patch_check" in after["completed_phases"]
    assert after["patch_check"] == "passed" and after["patch_verified"] is True
    assert result["patch_verified"] is False
    assert set(result["actor_errors"]) == {"a", "b"}
    assert not (work / "result.npz").exists()


def test_worker_reports_failed_and_incomplete_patch_checks(run_worker) -> None:
    import numpy as np

    code, result, work = run_worker("unpatched,patch_check_error")
    assert code == 1
    failed, incomplete = result["actor_meta"]["a"], result["actor_meta"]["b"]
    assert failed["patch_check"] == "failed" and failed["patch_verified"] is False
    assert failed["phase"] == "patch_check" and "patch not applied" in failed["error"]
    assert incomplete["patch_check"] == "incomplete" and incomplete["patch_verified"] is False
    assert incomplete["error_type"] == "IndexError"
    assert result["patch_verified"] is False
    assert not (work / "result.npz").exists()

    code, result, work = run_worker("ok,unpatched")
    assert code == 1 and result["patch_verified"] is False
    assert result["actor_meta"]["a"]["patch_check"] == "passed"
    with np.load(work / "result.npz") as npz:
        assert sorted(npz.files) == ["qpos_0", "times"]


def test_worker_does_not_catch_keyboard_interrupt(run_worker) -> None:
    with pytest.raises(KeyboardInterrupt):
        run_worker("interrupt,ok")


def test_worker_rejects_upstream_robot_height_mismatch_before_solving(run_worker) -> None:
    code, result, _ = run_worker("solve_error,solve_error", height=1.25)
    assert code == 2 and result["status"] == "fatal"
    assert "ROBOT_HEIGHT 1.25" in result["error"] and "1.32" in result["error"]


def test_inactive_patch_columns_flags_only_hinge_and_slide(tmp_path: Path) -> None:
    import numpy as np
    from interactionbench_omni.worker import _inactive_patch_columns

    path = tmp_path / "g1.xml"
    path.write_text(g1_layout_xml())
    model = mujoco.MjModel.from_xml_path(str(path))
    transform = np.zeros((model.nv, model.nq))
    for joint in range(1, model.njnt):
        transform[model.jnt_dofadr[joint], model.jnt_qposadr[joint]] = 1.0
    assert _inactive_patch_columns(model, transform) == []
    transform[model.jnt_dofadr[4], model.jnt_qposadr[4]] = 0.0
    assert _inactive_patch_columns(model, transform) == [
        {"joint": 4, "dofadr": int(model.jnt_dofadr[4]), "qposadr": int(model.jnt_qposadr[4])}
    ]
