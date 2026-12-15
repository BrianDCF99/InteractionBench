"""An old core must never silently skip the plugin's force hook."""
from pathlib import Path

import pytest
from interactionbench_assisted_pd.settings import parse_settings
from interactionbench_assisted_pd.simulation import AssistedMujocoSimulation

from interactionbench.api import InteractionBenchError
from interactionbench.mujoco_simulation import MujocoSimulation


def test_old_core_is_rejected_before_any_trial_can_run(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(MujocoSimulation, '_before_step', None)
    settings=parse_settings({'reference':'reference.json'})
    with pytest.raises(InteractionBenchError,match='matching InteractionBench'):
        AssistedMujocoSimulation({},5_000_000,settings,tmp_path/'reference.json')
