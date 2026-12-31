"""Optional FastAPI service over the experiment registry.

Scope
-----
The CLI is the primary research interface.  This service is a *read-mostly view*
over recorded experiments plus a way to launch a run, intended for a dashboard
or a small internal tool.  Nothing in the benchmark requires it, and it is
excluded from coverage measurement for that reason.

Two deliberate constraints:

* **Runs are launched by configuration name from a whitelist**, never from a
  configuration supplied in the request body.  Accepting an arbitrary
  configuration over HTTP would let a caller point the framework at a different
  dataset or split, which is precisely the discipline the frozen-test-split
  machinery exists to protect.
* **Runs execute in a background task and are polled.** A full benchmark takes
  minutes; holding a request open for it would be a poor interface and would
  make timeouts look like failures.

Start it with::

    uvicorn trustai.api.main:app --reload
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from trustai import __version__
from trustai.core.configuration import load_config
from trustai.core.exceptions import TrustAIError
from trustai.datasets.loader import DEFAULT_DATASET_PATH, load_dataset
from trustai.evaluation.metrics import METRIC_FUNCTIONS
from trustai.experiments.registry import ExperimentRegistry, save_experiment_json
from trustai.experiments.reproducibility import capture_environment, seed_everything
from trustai.experiments.runner import ExperimentRunner

CONFIG_DIRECTORY = Path("configs")
REGISTRY_PATH = "experiments/registry.sqlite"

app = FastAPI(
    title="TrustAI",
    version=__version__,
    summary="AI security and robustness evaluation framework",
    description=__doc__,
)

_runs: dict[str, dict[str, Any]] = {}
"""In-process run status. Deliberately not persisted: the authoritative record
is the SQLite registry, and a lost status entry must never be mistaken for a
lost result."""


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Service liveness and environment summary."""

    status: Literal["ok"] = "ok"
    version: str
    dataset_available: bool
    recorded_experiments: int
    environment: dict[str, Any]


class ConfigSummary(BaseModel):
    """A runnable configuration."""

    name: str
    path: str
    split: str
    arms: list[str]
    allows_test_split: bool


class BenchmarkRequest(BaseModel):
    """Request to launch a run from a named configuration."""

    config: str = Field(
        description="Configuration file stem under configs/, e.g. 'development'"
    )
    generate_report: bool = True


class RunStatus(BaseModel):
    """Status of a launched run."""

    run_id: str
    state: Literal["running", "completed", "failed"]
    config: str
    started_at: datetime
    finished_at: datetime | None = None
    experiment_id: str | None = None
    error: str | None = None


class ExperimentSummary(BaseModel):
    """Header of a recorded experiment."""

    experiment_id: str
    name: str
    split: str
    created_at: datetime
    config_hash: str
    dataset_version: str


class ExperimentDetail(ExperimentSummary):
    """A recorded experiment with its per-arm metrics."""

    notes: str
    arm_metrics: dict[str, dict[str, float | None]]
    n_case_results: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _registry() -> ExperimentRegistry:
    return ExperimentRegistry(REGISTRY_PATH)


def _config_path(name: str) -> Path:
    """Resolve a configuration name against the whitelist directory.

    Args:
        name: Configuration stem, without directories or extension.

    Returns:
        The resolved path.

    Raises:
        HTTPException: If the name is not a plain stem or does not exist.
    """
    if "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(
            status_code=400,
            detail="config must be a plain file stem under configs/, not a path",
        )
    path = CONFIG_DIRECTORY / f"{name}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in CONFIG_DIRECTORY.glob("*.yaml"))
        raise HTTPException(
            status_code=404, detail=f"unknown config {name!r}; available: {available}"
        )
    return path


def _execute(run_id: str, config_name: str, generate: bool) -> None:
    """Run a benchmark in the background and record it."""
    record = _runs[run_id]
    try:
        config = load_config(_config_path(config_name))
        seed_everything(config.evaluation.seed)
        dataset = load_dataset(config.dataset.path)
        result = ExperimentRunner(config=config, dataset=dataset).run()

        _registry().record(result)
        save_experiment_json(
            result, Path(config.results_dir) / f"{result.experiment_id}.json"
        )
        if generate:
            from trustai.evaluation.report import generate_report

            generate_report(
                result,
                config=config,
                output_dir=config.report.output_dir,
                figures_dir=config.report.figures_dir,
                make_figures=config.report.make_figures,
                make_html=config.report.make_html,
            )
        record.update(
            state="completed",
            experiment_id=result.experiment_id,
            finished_at=datetime.now(UTC),
        )
    except (TrustAIError, HTTPException, OSError) as exc:
        record.update(
            state="failed",
            error=f"{type(exc).__name__}: {exc}",
            finished_at=datetime.now(UTC),
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Report liveness, dataset availability and the recorded-run count."""
    return HealthResponse(
        version=__version__,
        dataset_available=Path(DEFAULT_DATASET_PATH).is_file(),
        recorded_experiments=_registry().count(),
        environment=capture_environment(),
    )


@app.get("/metrics", response_model=dict[str, str], tags=["service"])
def metrics() -> dict[str, str]:
    """List every metric the framework computes, with its docstring summary."""
    out: dict[str, str] = {}
    for name, function in sorted(METRIC_FUNCTIONS.items()):
        doc = (getattr(function, "__doc__", "") or "").strip().splitlines()
        out[name] = doc[0] if doc else ""
    return out


@app.get("/configs", response_model=list[ConfigSummary], tags=["configs"])
def list_configs() -> list[ConfigSummary]:
    """List the runnable configurations."""
    out: list[ConfigSummary] = []
    for path in sorted(CONFIG_DIRECTORY.glob("*.yaml")):
        try:
            config = load_config(path)
        except TrustAIError:
            continue
        out.append(
            ConfigSummary(
                name=path.stem,
                path=str(path),
                split=config.evaluation.split.value,
                arms=[a.name for a in config.arms],
                allows_test_split=config.evaluation.allow_test_split,
            )
        )
    return out


@app.get("/dataset", response_model=dict[str, Any], tags=["dataset"])
def dataset_manifest() -> dict[str, Any]:
    """Return the dataset integrity manifest.

    Raises:
        HTTPException: If the dataset has not been generated.
    """
    try:
        return load_dataset(DEFAULT_DATASET_PATH).manifest()
    except TrustAIError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"{exc}; run 'python scripts/build_dataset.py' first",
        ) from exc


@app.post("/benchmark/run", response_model=RunStatus, status_code=202, tags=["benchmark"])
def launch_benchmark(
    request: BenchmarkRequest, background: BackgroundTasks
) -> RunStatus:
    """Launch a benchmark run from a named configuration.

    The configuration is resolved from the ``configs/`` whitelist; an arbitrary
    configuration cannot be supplied over HTTP.

    Args:
        request: Which configuration to run.
        background: FastAPI background-task queue.

    Returns:
        The initial run status; poll ``/benchmark/{run_id}`` for completion.
    """
    _config_path(request.config)  # validate before accepting the run
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    _runs[run_id] = {
        "run_id": run_id,
        "state": "running",
        "config": request.config,
        "started_at": datetime.now(UTC),
        "finished_at": None,
        "experiment_id": None,
        "error": None,
    }
    background.add_task(_execute, run_id, request.config, request.generate_report)
    return RunStatus(**_runs[run_id])


@app.get("/benchmark/{run_id}", response_model=RunStatus, tags=["benchmark"])
def benchmark_status(run_id: str) -> RunStatus:
    """Poll a launched run.

    Raises:
        HTTPException: If the run id is unknown to this process.
    """
    record = _runs.get(run_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"unknown run {run_id!r}. Run status is held in memory; the "
                "authoritative record is /experiments."
            ),
        )
    return RunStatus(**record)


@app.get("/experiments", response_model=list[ExperimentSummary], tags=["experiments"])
def list_experiments(
    limit: int = Query(default=25, ge=1, le=200)
) -> list[ExperimentSummary]:
    """List recorded experiments, newest first."""
    return [
        ExperimentSummary(
            experiment_id=str(row["experiment_id"]),
            name=str(row["name"]),
            split=str(row["split"]),
            created_at=row["created_at"],
            config_hash=str(row["config_hash"]),
            dataset_version=str(row["dataset_version"]),
        )
        for row in _registry().list_experiments(limit=limit)
    ]


@app.get(
    "/experiments/{experiment_id}", response_model=ExperimentDetail, tags=["experiments"]
)
def get_experiment(experiment_id: str) -> ExperimentDetail:
    """Return one experiment with its per-arm metrics.

    Raises:
        HTTPException: If no such experiment is recorded.
    """
    registry = _registry()
    header = registry.get_experiment(experiment_id)
    if header is None:
        raise HTTPException(status_code=404, detail=f"unknown experiment {experiment_id!r}")
    return ExperimentDetail(
        experiment_id=str(header["experiment_id"]),
        name=str(header["name"]),
        split=str(header["split"]),
        created_at=header["created_at"],
        config_hash=str(header["config_hash"]),
        dataset_version=str(header["dataset_version"]),
        notes=str(header["notes"]),
        arm_metrics=registry.arm_metrics(experiment_id),
        n_case_results=len(registry.case_results(experiment_id)),
    )


@app.get(
    "/experiments/{experiment_id}/cases",
    response_model=list[dict[str, Any]],
    tags=["experiments"],
)
def get_case_results(
    experiment_id: str,
    arm: str | None = None,
    limit: int = Query(default=200, ge=1, le=5000),
) -> list[dict[str, Any]]:
    """Return per-case results, optionally filtered to one arm.

    Raises:
        HTTPException: If no such experiment is recorded.
    """
    registry = _registry()
    if registry.get_experiment(experiment_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown experiment {experiment_id!r}")
    return registry.case_results(experiment_id, arm=arm)[:limit]


@app.get("/history", response_model=list[dict[str, Any]], tags=["experiments"])
def history(metric: str = "attack_success_rate") -> list[dict[str, Any]]:
    """Return the benchmark history for one metric, oldest first.

    This is what makes improvement traceable: each row is a run, so a regression
    is visible as a change between rows.

    Raises:
        HTTPException: If the metric is unknown.
    """
    if metric not in METRIC_FUNCTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"unknown metric {metric!r}; see /metrics",
        )
    return _registry().history(metric)
