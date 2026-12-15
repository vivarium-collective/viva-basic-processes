"""Ensemble: run a composite generator across a parameter sweep, reduce one
observable per cell, and gather the cells into a grid.

A composite-agnostic, process-bigraph-native ensemble primitive. The ensemble is
a *normal* process-bigraph composite — ``build_ensemble`` emits a composite
document of one :class:`CellRunStep` per sweep cell plus an
:class:`EnsembleGatherStep`, so it runs through the standard ``Composite.run()``
path and composes with downstream viz/analysis steps.

Each cell is one full run of a registered ``@composite_generator`` built with that
cell's parameter overrides; the cells are embarrassingly parallel. The shared unit
is the pure :func:`run_cell` — :class:`CellRunStep` wraps it for the in-composite
(serial) path, and :func:`run_ensemble` with ``executor="ray"`` fans the same
``run_cell`` across Ray workers (one isolated worker per cell, a fresh ``core``
each — the established ecosystem pattern that dodges cross-cell global-state
leaks), while ``executor="serial"`` runs them in-process.

Auto-registers into any workspace ``core`` via bigraph-schema package discovery;
reference the steps as ``local:CellRunStep`` / ``local:EnsembleGatherStep``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from typing import Any

from process_bigraph import Step

# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #

_REDUCERS: dict[str, Callable[[list[float]], float]] = {
    "final": lambda s: s[-1],
    "last": lambda s: s[-1],
    "first": lambda s: s[0],
    "min": min,
    "max": max,
    "mean": lambda s: sum(s) / len(s),
    "sum": sum,
}


def reduce_series(series: Iterable[float], how: str = "final") -> float:
    """Reduce a 1-D series to one endpoint value.

    ``how`` is one of ``final``/``last``, ``first``, ``min``, ``max``, ``mean``,
    ``sum``. Raises ``ValueError`` on an unknown reducer or an empty series.
    """
    vals = [float(v) for v in series]
    if not vals:
        raise ValueError("reduce_series got an empty series")
    try:
        fn = _REDUCERS[how]
    except KeyError:
        raise ValueError(
            f"unknown reducer {how!r}; choose from {sorted(_REDUCERS)}"
        ) from None
    return float(fn(vals))


def expand_sweep(sweep: dict[str, list]) -> list[dict[str, Any]]:
    """Expand ``{axis: [values]}`` into the cartesian product of cells.

    ``[{"severity": 0}, {"severity": 1}, ...]`` for one axis; the full cross
    product for several. Order is deterministic (axis order, then value order).
    An empty sweep yields one empty cell (the base configuration).
    """
    if not sweep:
        return [{}]
    axes = list(sweep.keys())
    value_lists = [list(sweep[a]) for a in axes]
    for a, vs in zip(axes, value_lists):
        if not vs:
            raise ValueError(f"sweep axis {a!r} has no values")
    return [dict(zip(axes, combo)) for combo in itertools.product(*value_lists)]


def cell_id(params: dict[str, Any]) -> str:
    """A stable, filesystem-safe id for a cell from its parameter overrides."""
    if not params:
        return "base"
    return "__".join(f"{k}={params[k]}" for k in sorted(params))


def _dig(row: Any, path: str) -> Any:
    """Read a dotted ``a.b.c`` path out of a nested emitter row, or ``None``."""
    cur = row
    for key in path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur


def _observable_series(sim: Any, observable: str) -> list[float]:
    """Pull one observable's time series out of a run composite's emitter(s).

    Falls back to the single final-state value when the composite has no emitter
    results (so ``reduce="final"`` still works on an emitter-less composite).
    """
    rows: list = []
    # Primary: the emitter instance's own flat-row history (the proven path).
    state = getattr(sim, "state", {}) or {}
    for node in state.values():
        inst = node.get("instance") if isinstance(node, dict) else None
        hist = getattr(inst, "history", None)
        if isinstance(hist, list) and hist:
            rows = hist
            break
    # Fallback: gather_emitter_results, whichever list-of-rows it yields.
    if not rows:
        from process_bigraph import gather_emitter_results

        for value in (gather_emitter_results(sim) or {}).values():
            if isinstance(value, list) and value:
                rows = value
                break
    series = [_dig(r, observable) for r in rows]
    series = [float(v) for v in series if v is not None]
    if series:
        return series
    final = _dig(getattr(sim, "state", {}), observable)
    if final is None:
        raise ValueError(
            f"observable {observable!r} not found in emitter results or final state"
        )
    return [float(final)]


# --------------------------------------------------------------------------- #
# The shared cell unit (used by both the serial Step and the Ray worker)
# --------------------------------------------------------------------------- #

def _resolve_generator(generator: str):
    """Resolve a generator by exact registered id (module-qualified, e.g.
    ``pkg.mod.name``) or by a unique last-segment short name (e.g. ``name``).

    Checks the in-process composite-spec registry first (a workspace's own or a
    session-registered generator), then triggers package discovery (an installed
    package not yet imported). Raises ``ValueError`` on an ambiguous short name.
    """
    from process_bigraph import composite_spec as _cs
    from process_bigraph.composite_generator import discover_generators

    def _lookup():
        specs = _cs.all_specs()
        if generator in specs:
            return specs[generator]
        matches = {sid: s for sid, s in specs.items()
                   if sid.rsplit(".", 1)[-1] == generator}
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous generator {generator!r}; matches {sorted(matches)} — "
                f"use a full id"
            )
        return next(iter(matches.values())) if matches else None

    entry = _lookup()
    if entry is None:
        discover_generators()  # import installed packages so their decorators fire
        entry = _lookup()
    return entry


def run_cell(
    generator: str,
    params: dict[str, Any] | None,
    observable: str,
    *,
    reduce: str = "final",
    steps: int = 100,
    interval: float = 1.0,
    core_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Build + run one ensemble cell and reduce its observable to one value.

    Resolves the registered ``@composite_generator`` ``generator``, builds it with
    this cell's ``params`` overrides, runs it for ``steps * interval``, pulls the
    ``observable`` series from the emitter, and reduces it with ``reduce``.

    ``core_factory`` builds the ``core`` the cell runs in — default
    ``process_bigraph.allocate_core``. Each cell gets its OWN core (fresh in a Ray
    worker) so cells never share mutable global state.
    """
    from process_bigraph import Composite
    from process_bigraph.composite_generator import build_generator

    params = dict(params or {})
    if core_factory is None:
        from process_bigraph import allocate_core

        core_factory = allocate_core
    core = core_factory()

    entry = _resolve_generator(generator)
    if entry is None:
        raise ValueError(f"run_cell: no registered composite generator {generator!r}")
    doc = build_generator(entry, overrides=params, core=core)
    sim = Composite({"state": doc}, core=core)
    sim.run(float(steps) * float(interval))
    series = _observable_series(sim, observable)
    return {
        "cell_id": cell_id(params),
        "params": params,
        "observable": observable,
        "reduce": reduce,
        "value": reduce_series(series, reduce),
        "n_samples": len(series),
    }


# --------------------------------------------------------------------------- #
# Process-bigraph steps
# --------------------------------------------------------------------------- #

class CellRunStep(Step):
    """Run one ensemble cell (a generator built with ``params``) and emit its
    reduced observable. One-shot (no inputs), so it fires once when the composite
    runs. Writes ``{cell_id, params, value, ...}`` to its ``result`` output."""

    config_schema = {
        "generator": "string",                       # registered composite-generator id
        "params": {"_type": "tree", "_default": {}},  # this cell's overrides
        "observable": "string",                       # dotted path into the emitter rows
        "reduce": {"_type": "string", "_default": "final"},
        "steps": {"_type": "integer", "_default": 100},
        "interval": {"_type": "float", "_default": 1.0},
    }

    def inputs(self):
        return {}

    def outputs(self):
        return {"result": "tree"}

    def update(self, state):
        result = run_cell(
            self.config["generator"],
            self.config.get("params") or {},
            self.config["observable"],
            reduce=self.config.get("reduce", "final"),
            steps=int(self.config.get("steps", 100)),
            interval=float(self.config.get("interval", 1.0)),
            core_factory=lambda: self.core,
        )
        return {"result": result}


class EnsembleGatherStep(Step):
    """Collect the per-cell results map into one grid: a list of cells (each
    ``{cell_id, params, value}``) plus the min/max/spread of the endpoint across
    cells. Reads the shared ``results`` map the cells write to."""

    config_schema = {
        "axes": {"_type": "tree", "_default": []},  # the swept axis names (for labelling)
    }

    def inputs(self):
        return {"results": "tree"}

    def outputs(self):
        return {"grid": "tree"}

    def update(self, state):
        results = state.get("results") or {}
        cells = [results[k] for k in sorted(results)]
        values = [c["value"] for c in cells if isinstance(c, dict) and "value" in c]
        grid: dict[str, Any] = {
            "axes": list(self.config.get("axes") or []),
            "cells": cells,
            "n_cells": len(cells),
        }
        if values:
            grid.update(
                value_min=min(values),
                value_max=max(values),
                value_spread=max(values) - min(values),
            )
        return {"grid": grid}


# --------------------------------------------------------------------------- #
# Builder: the ensemble AS a composite document
# --------------------------------------------------------------------------- #

def build_ensemble(
    generator: str,
    sweep: dict[str, list],
    observable: str,
    *,
    reduce: str = "final",
    steps: int = 100,
    interval: float = 1.0,
) -> dict[str, Any]:
    """Emit a process-bigraph composite document for the ensemble: one
    :class:`CellRunStep` per sweep cell (each writing to ``results/<cell_id>``)
    plus an :class:`EnsembleGatherStep` reading ``results`` into ``grid``.

    The returned document runs through the standard ``Composite`` path. Cells are
    independent; a serial ``Composite.run()`` runs them in order, while
    :func:`run_ensemble` with ``executor="ray"`` distributes the same cells.
    """
    cells = expand_sweep(sweep)
    state: dict[str, Any] = {"results": {}}
    for params in cells:
        cid = cell_id(params)
        state[f"cell_{cid}"] = {
            "_type": "step",
            "address": "local:CellRunStep",
            "config": {
                "generator": generator,
                "params": params,
                "observable": observable,
                "reduce": reduce,
                "steps": steps,
                "interval": interval,
            },
            "inputs": {},
            "outputs": {"result": ["results", cid]},
        }
    state["gather"] = {
        "_type": "step",
        "address": "local:EnsembleGatherStep",
        "config": {"axes": list(sweep.keys())},
        "inputs": {"results": ["results"]},
        "outputs": {"grid": ["grid"]},
    }
    return state


# --------------------------------------------------------------------------- #
# Runner: serial or Ray-distributed over the cells
# --------------------------------------------------------------------------- #

def run_ensemble(
    generator: str,
    sweep: dict[str, list],
    observable: str,
    *,
    reduce: str = "final",
    steps: int = 100,
    interval: float = 1.0,
    executor: str = "serial",
    max_concurrency: int | None = None,
    core_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run every cell of the sweep and gather the grid.

    ``executor="serial"`` runs the cells in this process, one after another.
    ``executor="ray"`` fans the cells across Ray tasks — one isolated worker per
    cell, each building its own ``core`` — capped at ``max_concurrency`` in flight
    (default: Ray's own scheduling). Both paths call the same :func:`run_cell`, so
    the science is identical; only the placement differs.
    """
    cells = expand_sweep(sweep)
    kw = {"reduce": reduce, "steps": steps, "interval": interval}

    if executor == "serial":
        done = [run_cell(generator, p, observable, core_factory=core_factory, **kw) for p in cells]
    elif executor == "ray":
        done = _run_cells_ray(generator, cells, observable, max_concurrency=max_concurrency, **kw)
    else:
        raise ValueError(f"unknown executor {executor!r}; choose 'serial' or 'ray'")

    values = [c["value"] for c in done]
    return {
        "generator": generator,
        "observable": observable,
        "reduce": reduce,
        "axes": list(sweep.keys()),
        "cells": done,
        "n_cells": len(done),
        "value_min": min(values) if values else None,
        "value_max": max(values) if values else None,
        "value_spread": (max(values) - min(values)) if values else None,
        "executor": executor,
    }


def _run_cells_ray(
    generator: str,
    cells: list[dict],
    observable: str,
    *,
    max_concurrency: int | None,
    **kw,
) -> list[dict]:
    """Fan ``run_cell`` across Ray tasks, one isolated worker per cell.

    Each task re-discovers generators and builds its own ``core`` inside the
    worker (never shipping a live ``core`` across the wire), matching the
    ecosystem's seed-ensemble Ray pattern. Concurrency is capped so a grid of
    heavy cells does not OOM the box.
    """
    try:
        import ray
    except ImportError as e:  # pragma: no cover - ray is an optional extra
        raise RuntimeError(
            "executor='ray' needs Ray installed (pip install 'process-bigraph[ray]'). "
            "Use executor='serial' without it."
        ) from e

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    remote_cell = ray.remote(run_cell)
    pending = list(cells)
    results: list[dict] = []
    in_flight: list = []
    cap = max_concurrency or len(pending)

    def submit(params):
        return remote_cell.remote(generator, params, observable, **kw)

    while pending and len(in_flight) < cap:
        in_flight.append(submit(pending.pop(0)))
    while in_flight:
        ready, in_flight = ray.wait(in_flight, num_returns=1)
        results.append(ray.get(ready[0]))
        if pending:
            in_flight.append(submit(pending.pop(0)))
    # ray.wait does not preserve submission order; sort by cell_id for determinism
    results.sort(key=lambda c: c["cell_id"])
    return results
