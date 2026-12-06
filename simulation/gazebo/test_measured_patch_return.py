"""Regression on a recorded maze return, without launching Gazebo."""
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
REPORT = HERE / "baselines" / "maze-v1-20261130"
CRATE = "tile_atrium/potting_crate"
CAN = "tile_atrium/watering_can"


def test_return_prefix_and_terminal_results_are_not_interchangeable():
    terminal = json.loads((REPORT / "patch-correspondences.json").read_text())[0]
    causal = json.loads((REPORT / "patch-return-prefix.json").read_text())
    assert causal["cutoff"] == terminal["cutoff"]
    assert [c["received_at"] for c in causal["captures"]] == [107, 108, 123, 124]
    assert all(c["all_historical"] and c["retained"] <= c["received_at"] for c in causal["captures"])
    for name in (CRATE, CAN):
        parts = terminal["qualified_return_follows"][name]
        expected, = set.intersection(*(set(s) for s in parts.values()))
        views = causal["targets"][name]
        assert not views["same_id_on_all_four"]
        assert sum(expected in v for robot in views["views"].values() for v in robot.values()) == 3
    assert not causal["wrong_ids_at_test_captures"]
    for name, target in causal["targets"].items():
        if "terracotta_" in name:
            assert not any(v for robot in target["views"].values() for v in robot.values())


def test_reproduce_latest_frozen_geometry_patch_reports_when_recording_installed(monkeypatch):
    expected = json.loads((REPORT / "patch-correspondences.json").read_text())[0]
    source = HERE / ".runtime" / expected["run"]
    evidence = HERE.parents[1] / "crossmaps_dino_experimental" / ".runtime" / "collaboration" / ("benchmark-" + expected["run"]) / "evidence"
    if not (source / "probe-estimator-cutoff.json").is_file() or not evidence.is_dir():
        pytest.skip("Optional raw optical recording not installed")
    monkeypatch.syspath_prepend(str(HERE / "probes"))
    monkeypatch.syspath_prepend(str(HERE.parents[1] / "crossmaps_dino_experimental"))
    from score_surface_correspondence import run
    result = run(source)
    for key in ("cutoff", "same_named_parts", "counts", "qualified_return_follows",
                "follow_points_from_named_origin", "all_point_outcomes"):
        assert result[key] == expected[key], key
