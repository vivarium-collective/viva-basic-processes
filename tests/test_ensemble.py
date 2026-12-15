"""Ensemble primitive: pure sweep/reduce helpers, the shared run_cell unit, the
CellRunStep/EnsembleGatherStep, and the serial run_ensemble — exercised against a
trivial registered generator whose emitted observable just echoes a swept param."""

from __future__ import annotations

import pytest
from process_bigraph import Composite, allocate_core
from process_bigraph.composite_generator import composite_generator

from viva_basic_processes.ensemble import (
    CellRunStep,
    build_ensemble,
    cell_id,
    expand_sweep,
    reduce_series,
    run_cell,
    run_ensemble,
)


# A trivial composite generator: one swept param `level` echoed into an emitted
# store, driven by a Tick clock so the emitter fires. The endpoint observable is
# `level` itself, so a cell's reduced value is exactly its swept level — which
# makes the grid's correctness checkable by inspection.
@composite_generator(
    name="ensemble_test_level",
    parameters={"level": {"type": "float", "default": 0.0}},
)
def _make_test_level(core=None, *, level=0.0):
    return {
        "level": float(level),
        "t": 0.0,
        "clock": {
            "_type": "process",
            "address": "local:Tick",
            "interval": 1.0,
            "inputs": {"t": ["t"]},
            "outputs": {"t": ["t"]},
        },
        "emitter": {
            "_type": "step",
            "address": "local:RAMEmitter",
            "config": {"emit": {"level": "float", "global_time": "float"}},
            "inputs": {"level": ["level"], "global_time": ["global_time"]},
        },
    }


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #

def test_expand_sweep_single_axis():
    assert expand_sweep({"severity": [0, 1, 3]}) == [
        {"severity": 0}, {"severity": 1}, {"severity": 3},
    ]


def test_expand_sweep_cartesian_product():
    cells = expand_sweep({"severity": [0, 3], "dose": [1, 2]})
    assert cells == [
        {"severity": 0, "dose": 1}, {"severity": 0, "dose": 2},
        {"severity": 3, "dose": 1}, {"severity": 3, "dose": 2},
    ]


def test_expand_sweep_empty_is_one_base_cell():
    assert expand_sweep({}) == [{}]


def test_expand_sweep_rejects_empty_axis():
    with pytest.raises(ValueError, match="no values"):
        expand_sweep({"severity": []})


@pytest.mark.parametrize(("how", "expected"), [
    ("final", 4.0), ("last", 4.0), ("first", 1.0), ("min", 1.0),
    ("max", 5.0), ("mean", 3.0), ("sum", 15.0),
])
def test_reduce_series(how, expected):
    assert reduce_series([1.0, 2.0, 3.0, 5.0, 4.0], how) == expected


def test_reduce_series_rejects_unknown_and_empty():
    with pytest.raises(ValueError, match="unknown reducer"):
        reduce_series([1.0], "median")
    with pytest.raises(ValueError, match="empty series"):
        reduce_series([], "final")


def test_cell_id_is_stable_and_order_independent():
    assert cell_id({"severity": 3, "dose": 1}) == cell_id({"dose": 1, "severity": 3})
    assert cell_id({}) == "base"


# --------------------------------------------------------------------------- #
# The shared cell unit + the Step
# --------------------------------------------------------------------------- #

def test_run_cell_builds_runs_and_reduces_the_observable():
    out = run_cell("ensemble_test_level", {"level": 3.0}, "level", reduce="final", steps=5)
    assert out["value"] == 3.0
    assert out["cell_id"] == "level=3.0"
    assert out["n_samples"] >= 1


def test_run_cell_rejects_unknown_generator():
    with pytest.raises(ValueError, match="no registered composite generator"):
        run_cell("no_such_generator", {}, "level")


def test_cell_run_step_instantiates_and_runs():
    core = allocate_core()
    step = CellRunStep(
        {"generator": "ensemble_test_level", "params": {"level": 2.0},
         "observable": "level", "reduce": "final", "steps": 3},
        core=core,
    )
    assert step.update({})["result"]["value"] == 2.0


# --------------------------------------------------------------------------- #
# The runner + the composite document
# --------------------------------------------------------------------------- #

def test_run_ensemble_serial_assembles_the_grid():
    grid = run_ensemble(
        "ensemble_test_level", {"level": [0.0, 1.0, 3.0]}, "level",
        reduce="final", steps=4, executor="serial",
    )
    assert grid["n_cells"] == 3
    assert [c["value"] for c in grid["cells"]] == [0.0, 1.0, 3.0]
    assert grid["value_min"] == 0.0 and grid["value_max"] == 3.0
    assert grid["value_spread"] == 3.0
    assert grid["axes"] == ["level"]


def test_build_ensemble_emits_a_composite_of_cells_plus_gather():
    doc = build_ensemble("ensemble_test_level", {"level": [0.0, 2.0]}, "level", steps=3)
    cell_nodes = [k for k in doc if k.startswith("cell_")]
    assert len(cell_nodes) == 2
    assert doc["gather"]["address"] == "local:EnsembleGatherStep"
    # each cell writes into the shared results map under its own id
    assert doc["cell_level=0.0"]["outputs"]["result"] == ["results", "level=0.0"]
    assert doc["gather"]["inputs"]["results"] == ["results"]


def test_build_ensemble_runs_as_a_composite_and_gathers_the_grid():
    doc = build_ensemble("ensemble_test_level", {"level": [1.0, 4.0]}, "level",
                         reduce="final", steps=3)
    core = allocate_core()
    sim = Composite({"state": doc}, core=core)
    sim.run(0.0)  # steps are one-shot; a zero-interval run fires every step once
    grid = sim.state["grid"]
    vals = sorted(c["value"] for c in grid["cells"])
    assert vals == [1.0, 4.0]
    assert grid["n_cells"] == 2
