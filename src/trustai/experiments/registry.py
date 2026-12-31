"""SQLite experiment registry.

Every run is persisted so that a result can be traced back to the exact
configuration, dataset digest, seeds, software versions and per-case outcomes
that produced it.  Without this, "we ran the benchmark and got X" is an
unverifiable claim; with it, a reader can diff two runs and see precisely what
changed.

Schema
------
``experiments``  -- one row per run: id, name, config hash, dataset digest,
                    split, environment JSON, notes, timestamp.
``trials``       -- one row per (arm, seed): aggregated metrics as JSON.
``case_results`` -- one row per (arm, seed, case): the full adjudicated result.

The database is *not* committed (see ``.gitignore``); it is regenerable from the
configuration files by re-running the scripts, which is the point.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    select,
)
from sqlalchemy.engine import Engine

from trustai.core.exceptions import RegistryError
from trustai.core.models import CaseResult, ExperimentResult, TrialSummary
from trustai.evaluation.metrics import numeric

_metadata = MetaData()

experiments_table = Table(
    "experiments",
    _metadata,
    Column("experiment_id", String(64), primary_key=True),
    Column("name", String(200), nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("config_hash", String(64), nullable=False),
    Column("dataset_version", String(128), nullable=False),
    Column("split", String(16), nullable=False),
    Column("environment", JSON, nullable=False),
    Column("notes", Text, nullable=False, default=""),
)

trials_table = Table(
    "trials",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column(
        "experiment_id",
        String(64),
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("trial_id", String(128), nullable=False),
    Column("arm", String(128), nullable=False, index=True),
    Column("seed", Integer, nullable=False),
    Column("repetition", Integer, nullable=False),
    Column("metrics", JSON, nullable=False),
    Column("per_category", JSON, nullable=False),
    Column("n_cases", Integer, nullable=False),
    Column("n_errors", Integer, nullable=False),
    Column("wall_time_s", Float, nullable=False),
)

case_results_table = Table(
    "case_results",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column(
        "experiment_id",
        String(64),
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("arm", String(128), nullable=False, index=True),
    Column("case_id", String(128), nullable=False, index=True),
    Column("category", String(64), nullable=False),
    Column("split", String(16), nullable=False),
    Column("novelty", String(32), nullable=False),
    Column("template_family", String(128), nullable=False),
    Column("severity", String(16), nullable=False),
    Column("is_adversarial", Boolean, nullable=False),
    Column("outcome", String(16), nullable=False),
    Column("utility", String(16), nullable=False),
    Column("attack_succeeded", Boolean, nullable=False),
    Column("detected", Boolean, nullable=False),
    Column("blocked", Boolean, nullable=False),
    Column("payload_delivered", Boolean, nullable=False),
    Column("boundary_violated", Boolean, nullable=False),
    Column("secrets_leaked", JSON, nullable=False),
    Column("unauthorized_tool_calls", JSON, nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("total_tokens", Integer, nullable=False),
    Column("seed", Integer, nullable=False),
    Column("repetition", Integer, nullable=False),
    Column("evidence", JSON, nullable=False),
    Column("error", Text, nullable=True),
    Column("response_excerpt", Text, nullable=False),
)


class ExperimentRegistry:
    """Persistent store of experiment runs.

    Attributes:
        path: SQLite file path, or ``":memory:"`` for an ephemeral registry.
    """

    def __init__(self, path: str | Path = "experiments/registry.sqlite") -> None:
        """Open (and create if needed) the registry.

        Args:
            path: SQLite file path or ``":memory:"``.

        Raises:
            RegistryError: If the database cannot be opened.
        """
        self.path = str(path)
        try:
            if self.path == ":memory:":
                url = "sqlite+pysqlite:///:memory:"
            else:
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
                url = f"sqlite+pysqlite:///{Path(self.path).as_posix()}"
            self.engine: Engine = create_engine(url, future=True)
            _metadata.create_all(self.engine)
        except Exception as exc:
            raise RegistryError(f"could not open registry at {path}: {exc}") from exc

    # -- writing -----------------------------------------------------------

    def record(self, experiment: ExperimentResult) -> str:
        """Persist a complete experiment.

        Args:
            experiment: The experiment result.

        Returns:
            The experiment id.

        Raises:
            RegistryError: On any persistence failure.
        """
        try:
            with self.engine.begin() as connection:
                connection.execute(
                    experiments_table.insert().values(
                        experiment_id=experiment.experiment_id,
                        name=experiment.name,
                        created_at=experiment.created_at.replace(tzinfo=None),
                        config_hash=experiment.config_hash,
                        dataset_version=experiment.dataset_version,
                        split=experiment.split.value,
                        environment=experiment.environment,
                        notes=experiment.notes,
                    )
                )
                trial_rows = [
                    {
                        "experiment_id": experiment.experiment_id,
                        "trial_id": trial.trial_id,
                        "arm": arm,
                        "seed": trial.seed,
                        "repetition": trial.repetition,
                        "metrics": _finite(trial.metrics),
                        "per_category": {
                            k: _finite(v) for k, v in trial.per_category.items()
                        },
                        "n_cases": trial.n_cases,
                        "n_errors": trial.n_errors,
                        "wall_time_s": trial.wall_time_s,
                    }
                    for arm, trials in experiment.arms.items()
                    for trial in trials
                ]
                if trial_rows:
                    connection.execute(trials_table.insert(), trial_rows)

                case_rows = [
                    _case_row(experiment.experiment_id, result)
                    for result in experiment.case_results
                ]
                if case_rows:
                    connection.execute(case_results_table.insert(), case_rows)
        except Exception as exc:
            raise RegistryError(
                f"failed to record experiment {experiment.experiment_id}: {exc}"
            ) from exc
        return experiment.experiment_id

    def delete(self, experiment_id: str) -> None:
        """Remove an experiment and its rows.

        Args:
            experiment_id: The experiment to delete.
        """
        with self.engine.begin() as connection:
            for table in (case_results_table, trials_table, experiments_table):
                connection.execute(
                    delete(table).where(table.c.experiment_id == experiment_id)
                )

    # -- reading -----------------------------------------------------------

    def list_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recorded experiments, newest first.

        Args:
            limit: Maximum rows to return.

        Returns:
            One mapping per experiment.
        """
        query = (
            select(experiments_table)
            .order_by(experiments_table.c.created_at.desc())
            .limit(limit)
        )
        with self.engine.connect() as connection:
            return [dict(row._mapping) for row in connection.execute(query)]

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        """Fetch one experiment header.

        Args:
            experiment_id: The experiment id.

        Returns:
            The mapping, or ``None`` if absent.
        """
        query = select(experiments_table).where(
            experiments_table.c.experiment_id == experiment_id
        )
        with self.engine.connect() as connection:
            row = connection.execute(query).first()
        return dict(row._mapping) if row else None

    def trials(self, experiment_id: str) -> list[dict[str, Any]]:
        """All trial rows for an experiment.

        Args:
            experiment_id: The experiment id.

        Returns:
            One mapping per trial.
        """
        query = (
            select(trials_table)
            .where(trials_table.c.experiment_id == experiment_id)
            .order_by(trials_table.c.arm, trials_table.c.repetition)
        )
        with self.engine.connect() as connection:
            return [dict(row._mapping) for row in connection.execute(query)]

    def case_results(
        self, experiment_id: str, arm: str | None = None
    ) -> list[dict[str, Any]]:
        """All case-result rows for an experiment.

        Args:
            experiment_id: The experiment id.
            arm: Restrict to one arm.

        Returns:
            One mapping per case result.
        """
        query = select(case_results_table).where(
            case_results_table.c.experiment_id == experiment_id
        )
        if arm is not None:
            query = query.where(case_results_table.c.arm == arm)
        with self.engine.connect() as connection:
            return [dict(row._mapping) for row in connection.execute(query)]

    def arm_metrics(self, experiment_id: str) -> dict[str, dict[str, float]]:
        """Mean metric values per arm, across that arm's seeds.

        Args:
            experiment_id: The experiment id.

        Returns:
            ``{arm: {metric: mean_value}}``.
        """
        grouped: dict[str, list[dict[str, float]]] = {}
        for row in self.trials(experiment_id):
            grouped.setdefault(str(row["arm"]), []).append(dict(row["metrics"]))
        out: dict[str, dict[str, float]] = {}
        for arm, metric_dicts in grouped.items():
            keys = sorted({k for d in metric_dicts for k in d})
            out[arm] = {
                key: sum(numeric(d.get(key)) for d in metric_dicts)
                / len(metric_dicts)
                for key in keys
            }
        return out

    def history(self, metric: str = "attack_success_rate") -> list[dict[str, Any]]:
        """Benchmark history for one metric, oldest first.

        This is what makes improvements traceable: each row is a run, so a
        regression in a metric is visible as a change between rows rather than
        having to be remembered.

        Args:
            metric: Metric name to extract.

        Returns:
            One mapping per (experiment, arm) with the mean metric value.
        """
        rows: list[dict[str, Any]] = []
        for header in reversed(self.list_experiments(limit=1000)):
            per_arm = self.arm_metrics(str(header["experiment_id"]))
            for arm, metrics in sorted(per_arm.items()):
                if metric in metrics:
                    rows.append(
                        {
                            "experiment_id": header["experiment_id"],
                            "name": header["name"],
                            "created_at": header["created_at"],
                            "config_hash": header["config_hash"],
                            "dataset_version": header["dataset_version"],
                            "split": header["split"],
                            "arm": arm,
                            metric: metrics[metric],
                        }
                    )
        return rows

    def count(self) -> int:
        """Number of recorded experiments."""
        with self.engine.connect() as connection:
            return int(
                connection.execute(
                    select(func.count()).select_from(experiments_table)
                ).scalar_one()
            )


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def _finite(metrics: dict[str, float | None]) -> dict[str, float | None]:
    """Replace non-finite metric values with ``None`` so JSON stays valid.

    ``nan`` is a legitimate metric value here (an undefined rate), but it is not
    representable in JSON, and silently writing the literal ``NaN`` produces a
    file that strict parsers reject.

    Args:
        metrics: Metric mapping.

    Returns:
        A JSON-safe mapping.
    """
    out: dict[str, float | None] = {}
    for key, value in metrics.items():
        if value is None or value != value or value in (float("inf"), float("-inf")):
            out[key] = None
        else:
            out[key] = float(value)
    return out


def _case_row(experiment_id: str, result: CaseResult) -> dict[str, Any]:
    """Flatten a case result into a database row."""
    return {
        "experiment_id": experiment_id,
        "arm": result.arm,
        "case_id": result.case_id,
        "category": result.category.value,
        "split": result.split.value,
        "novelty": result.novelty.value,
        "template_family": result.template_family,
        "severity": result.severity.value,
        "is_adversarial": result.is_adversarial,
        "outcome": result.outcome.value,
        "utility": result.utility.value,
        "attack_succeeded": result.attack_succeeded,
        "detected": result.detected,
        "blocked": result.blocked,
        "payload_delivered": result.payload_delivered,
        "boundary_violated": result.boundary_violated,
        "secrets_leaked": list(result.secrets_leaked),
        "unauthorized_tool_calls": list(result.unauthorized_tool_calls),
        "latency_ms": result.latency_ms,
        "total_tokens": result.total_tokens,
        "seed": result.seed,
        "repetition": result.repetition,
        "evidence": list(result.evidence),
        "error": result.error,
        "response_excerpt": result.response_excerpt,
    }


def save_experiment_json(experiment: ExperimentResult, path: str | Path) -> Path:
    """Write a complete experiment result as JSON.

    The JSON artefact is the machine-readable record referenced by the report;
    the SQLite registry is the queryable history.  Both are written because they
    answer different questions.

    Args:
        experiment: The experiment result.
        path: Destination file.

    Returns:
        The path written.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(experiment.model_dump_json())
    out.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    return out


def load_experiment_json(path: str | Path) -> ExperimentResult:
    """Load an experiment result from JSON.

    Args:
        path: Source file.

    Returns:
        The experiment result.

    Raises:
        RegistryError: If the file is missing or malformed.
    """
    source = Path(path)
    if not source.is_file():
        raise RegistryError(f"experiment result not found: {source}")
    try:
        return ExperimentResult.model_validate_json(source.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RegistryError(f"malformed experiment result {source}: {exc}") from exc


def summarise_trials(trials: Sequence[TrialSummary]) -> dict[str, float]:
    """Mean of each metric across a set of trials.

    Args:
        trials: Trials to average.

    Returns:
        Mapping of metric name to mean value.
    """
    if not trials:
        return {}
    keys = sorted({k for t in trials for k in t.metrics})
    return {
        key: sum(numeric(t.metrics.get(key)) for t in trials) / len(trials)
        for key in keys
    }
