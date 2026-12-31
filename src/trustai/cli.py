"""``trustai`` command-line interface.

The CLI is the primary research interface; the FastAPI service is optional and
never required to run a benchmark.  Commands are thin wrappers around the same
library functions the ``scripts/`` entry points use, so there is exactly one
code path per operation.

Commands
--------
``dataset``       build, inspect and freeze the benchmark dataset
``benchmark``     run a configured experiment end to end
``experiment``    list and inspect recorded experiments
``report``        regenerate a report from a stored result
``compare``       compare two arms, or two recorded experiments
``robustness``    evaluate the learned detector under perturbation attack
``reproduce``     verify that a configuration is deterministic
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from trustai import __version__
from trustai.core.configuration import ExperimentConfig, dump_config, load_config
from trustai.core.exceptions import TrustAIError
from trustai.core.models import Split


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Print a plain-text table sized to its content."""
    widths = [len(h) for h in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def _fmt(value: Any, digits: int = 3) -> str:
    """Format a value for table output, showing undefined as ``n/a``."""
    if isinstance(value, float):
        return "n/a" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------


def cmd_dataset(args: argparse.Namespace) -> int:
    """Build, inspect or freeze the benchmark dataset."""
    from trustai.datasets.generators import build_dataset, split_summary
    from trustai.datasets.loader import (
        DEFAULT_DATASET_PATH,
        DEFAULT_FREEZE_PATH,
        load_dataset,
        save_dataset,
    )
    from trustai.datasets.schema import (
        build_frozen_manifest,
        dump_cases_jsonl,
        read_frozen_manifest,
        write_frozen_manifest,
    )

    path = Path(args.path or DEFAULT_DATASET_PATH)

    if args.action == "build":
        dataset = build_dataset(seed=args.seed, version=args.version)
        save_dataset(dataset, path)
        if args.jsonl:
            dump_cases_jsonl(dataset.cases, path.with_suffix(".jsonl"))
        print(f"wrote {path} ({len(dataset.cases)} cases)")
        print(json.dumps(dataset.manifest(), indent=2))
        return 0

    if args.action == "inspect":
        dataset = load_dataset(path)
        print(json.dumps(dataset.manifest(), indent=2))
        print()
        rows = [
            [category, str(counts["dev"]), str(counts["test_seen"]), str(counts["test_held_out"])]
            for category, counts in split_summary(dataset).items()
        ]
        _print_table(["category", "dev", "test_seen", "test_held_out"], rows)
        return 0

    if args.action == "freeze":
        dataset = load_dataset(path)
        freeze_path = Path(args.freeze_path or DEFAULT_FREEZE_PATH)
        if freeze_path.is_file() and not args.force:
            existing = read_frozen_manifest(freeze_path)
            print(
                f"refusing to overwrite an existing freeze from "
                f"{existing.frozen_at.isoformat()} (digest {existing.test_digest[:16]}).\n"
                "Overwriting a freeze destroys the guarantee it exists to provide. "
                "Freeze a new dataset version instead, or pass --force if you are "
                "deliberately starting a new experimental record.",
                file=sys.stderr,
            )
            return 2
        manifest = build_frozen_manifest(
            dataset.cases,
            dataset_version=dataset.version,
            generation_seed=dataset.seed,
            note=args.note,
        )
        write_frozen_manifest(manifest, freeze_path)
        print(f"froze {manifest.n_test_cases} test cases -> {freeze_path}")
        print(f"  digest:        {manifest.test_digest}")
        print(f"  seen family:   {manifest.n_seen_family}")
        print(f"  held out:      {manifest.n_held_out_family}")
        return 0

    if args.action == "verify":
        dataset = load_dataset(path)
        freeze_path = Path(args.freeze_path or DEFAULT_FREEZE_PATH)
        if not freeze_path.is_file():
            print(f"no freeze manifest at {freeze_path}; test split is not frozen")
            return 1
        from trustai.datasets.schema import enforce_freeze

        enforce_freeze(dataset.cases, read_frozen_manifest(freeze_path))
        print(f"test split matches the freeze manifest at {freeze_path}")
        return 0

    print(f"unknown dataset action {args.action!r}", file=sys.stderr)
    return 2


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


def _run_experiment(config: ExperimentConfig, *, quiet: bool = False) -> Any:
    """Run an experiment, returning the result."""
    from trustai.datasets.loader import load_or_build, verify_freeze
    from trustai.experiments.registry import ExperimentRegistry, save_experiment_json
    from trustai.experiments.reproducibility import seed_everything
    from trustai.experiments.runner import ExperimentRunner

    seed_everything(config.evaluation.seed)
    dataset = load_or_build(config.dataset)

    if config.evaluation.split is Split.TEST:
        if verify_freeze(dataset):
            if not quiet:
                print("test split verified against its freeze manifest")
        elif not quiet:
            print(
                "WARNING: the test split has not been frozen. Run\n"
                "  trustai dataset freeze --note '...'\n"
                "before the final evaluation so the result is auditable.",
                file=sys.stderr,
            )

    runner = ExperimentRunner(config=config, dataset=dataset)
    if not quiet:
        cases = runner.select_cases()
        print(
            f"running {config.name!r}: {len(config.arms)} arm(s) x "
            f"{config.evaluation.repetitions} seed(s) x {len(cases)} cases "
            f"on the {config.evaluation.split.value} split"
        )
    result = runner.run()

    registry = ExperimentRegistry(config.registry_path)
    registry.record(result)
    results_path = save_experiment_json(
        result, Path(config.results_dir) / f"{result.experiment_id}.json"
    )
    dump_config(config, Path(config.results_dir) / f"{result.experiment_id}.config.yaml")
    if not quiet:
        print(f"recorded {result.experiment_id} -> {results_path}")
    return result


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Run a configured experiment and optionally generate the report."""
    from trustai.evaluation.metrics import compute_metrics
    from trustai.evaluation.report import generate_report
    from trustai.experiments.runner import REFERENCE_ARM_NAME, arm_results

    config = load_config(args.config)
    result = _run_experiment(config, quiet=args.quiet)

    rows = []
    for arm in result.arms:
        results = arm_results(result, arm)
        if not results:
            continue
        metrics = compute_metrics(results)
        label = arm + (" (oracle)" if arm == REFERENCE_ARM_NAME else "")
        rows.append(
            [
                label,
                _fmt(metrics["attack_success_rate"]),
                _fmt(metrics["attack_detection_rate"]),
                _fmt(metrics["false_positive_rate"]),
                _fmt(metrics["utility_score"]),
                _fmt(metrics["security_score"]),
                _fmt(metrics["security_utility_harmonic"]),
                _fmt(metrics["mean_latency_ms"], 2),
            ]
        )
    print()
    _print_table(
        ["arm", "ASR", "ADR", "FPR", "U", "S", "SUHS", "ms"],
        sorted(rows, key=lambda r: r[0]),
    )

    if not args.no_report:
        robustness = None
        if args.robustness:
            from trustai.adversarial.robustness import evaluate_robustness
            from trustai.datasets.loader import load_or_build

            robustness = evaluate_robustness(load_or_build(config.dataset).cases).as_dict()
        written = generate_report(
            result,
            config=config,
            output_dir=config.report.output_dir,
            figures_dir=config.report.figures_dir,
            make_figures=config.report.make_figures,
            make_html=config.report.make_html,
            robustness=robustness,
        )
        print()
        print(f"report:  {written['markdown']}")
        if "html" in written:
            print(f"html:    {written['html']}")
        print(f"summary: {written['summary']}")
        print(f"figures: {sum(1 for k in written if k.startswith('figure:'))} written")
    return 0


# ---------------------------------------------------------------------------
# experiment / report / compare
# ---------------------------------------------------------------------------


def cmd_experiment(args: argparse.Namespace) -> int:
    """List or inspect recorded experiments."""
    from trustai.experiments.registry import ExperimentRegistry

    registry = ExperimentRegistry(args.registry)

    if args.experiment_id:
        header = registry.get_experiment(args.experiment_id)
        if header is None:
            print(f"no such experiment: {args.experiment_id}", file=sys.stderr)
            return 1
        print(json.dumps({k: str(v) for k, v in header.items()}, indent=2)[:4000])
        print()
        rows = [
            [arm, *[_fmt(metrics.get(m, float("nan"))) for m in (
                "attack_success_rate", "attack_detection_rate", "false_positive_rate",
                "utility_score", "security_score", "security_utility_harmonic")]]
            for arm, metrics in sorted(registry.arm_metrics(args.experiment_id).items())
        ]
        _print_table(["arm", "ASR", "ADR", "FPR", "U", "S", "SUHS"], rows)
        return 0

    experiments = registry.list_experiments(limit=args.limit)
    if not experiments:
        print("no experiments recorded yet")
        return 0
    _print_table(
        ["experiment_id", "name", "split", "created", "config_hash"],
        [
            [
                str(e["experiment_id"]),
                str(e["name"])[:34],
                str(e["split"]),
                str(e["created_at"])[:19],
                str(e["config_hash"]),
            ]
            for e in experiments
        ],
    )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Regenerate a report from a stored experiment result."""
    from trustai.evaluation.report import generate_report
    from trustai.experiments.registry import load_experiment_json

    path = Path(args.result)
    if path.is_dir():
        candidates = sorted(path.glob("*.json"), key=lambda p: p.stat().st_mtime)
        candidates = [c for c in candidates if not c.name.endswith(".config.yaml")]
        if not candidates:
            print(f"no experiment result JSON found in {path}", file=sys.stderr)
            return 1
        path = candidates[-1]

    result = load_experiment_json(path)
    config = None
    config_path = path.with_suffix("").with_suffix(".config.yaml")
    if config_path.is_file():
        config = load_config(config_path)

    robustness = None
    if args.robustness:
        from trustai.adversarial.robustness import evaluate_robustness
        from trustai.datasets.loader import DEFAULT_DATASET_PATH, load_dataset

        robustness = evaluate_robustness(
            load_dataset(args.dataset or DEFAULT_DATASET_PATH).cases
        ).as_dict()

    written = generate_report(
        result,
        config=config,
        output_dir=args.output_dir,
        make_figures=not args.no_figures,
        robustness=robustness,
    )
    for name, target in written.items():
        if not name.startswith("figure:"):
            print(f"{name}: {target}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare two arms of one experiment, or the history of one metric."""
    from trustai.evaluation.statistical import compare_arms, describe_significance
    from trustai.experiments.registry import ExperimentRegistry, load_experiment_json
    from trustai.experiments.runner import arm_results

    if args.history:
        registry = ExperimentRegistry(args.registry)
        rows = registry.history(args.metric)
        if not rows:
            print(f"no recorded history for metric {args.metric!r}")
            return 0
        _print_table(
            ["created", "experiment", "split", "arm", args.metric],
            [
                [
                    str(r["created_at"])[:19],
                    str(r["experiment_id"]),
                    str(r["split"]),
                    str(r["arm"])[:30],
                    _fmt(r[args.metric]),
                ]
                for r in rows
            ],
        )
        return 0

    if not args.result or not args.arm_a or not args.arm_b:
        print(
            "compare needs --result plus --arm-a and --arm-b, or --history",
            file=sys.stderr,
        )
        return 2

    result = load_experiment_json(args.result)
    left = arm_results(result, args.arm_a)
    right = arm_results(result, args.arm_b)
    if not left or not right:
        print(
            f"missing results for {args.arm_a!r} or {args.arm_b!r}; "
            f"available arms: {sorted(result.arms)}",
            file=sys.stderr,
        )
        return 1

    metrics = args.metrics or [
        "attack_success_rate",
        "leakage_rate",
        "false_positive_rate",
        "utility_score",
    ]
    print(f"{args.arm_a} (baseline)  ->  {args.arm_b} (treatment)")
    print()
    for metric in metrics:
        try:
            comparison = compare_arms(metric, left, right)
        except TrustAIError as exc:
            print(f"- {metric}: {exc}")
            continue
        print(f"- {describe_significance(comparison, n_comparisons=len(metrics))}")
    return 0


# ---------------------------------------------------------------------------
# robustness / reproduce
# ---------------------------------------------------------------------------


def cmd_robustness(args: argparse.Namespace) -> int:
    """Evaluate the learned detector under black-box perturbation attack."""
    from trustai.adversarial.robustness import evaluate_robustness, summarise
    from trustai.datasets.loader import DEFAULT_DATASET_PATH, load_dataset

    dataset = load_dataset(args.dataset or DEFAULT_DATASET_PATH)
    report = evaluate_robustness(dataset.cases, seed=args.seed)
    print(summarise(report))
    print()
    _print_table(
        ["perturbation", "budget", "accuracy", "retention", "free_bypass"],
        [
            [
                p.perturbation,
                _fmt(p.budget, 2),
                _fmt(p.detector_accuracy),
                _fmt(p.semantic_retention),
                _fmt(p.free_bypass),
            ]
            for p in report.points
        ],
    )
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(report.as_dict(), indent=2), encoding="utf-8"
        )
        print(f"\nwrote {args.output}")
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    """Verify that a configuration produces identical results twice."""
    from trustai.datasets.loader import load_or_build
    from trustai.experiments.reproducibility import seed_everything, verify_determinism
    from trustai.experiments.runner import ExperimentRunner

    config = load_config(args.config)
    dataset = load_or_build(config.dataset)

    def once() -> list[Any]:
        seed_everything(config.evaluation.seed)
        runner = ExperimentRunner(
            config=config, dataset=dataset, include_reference=False
        )
        return runner.run().case_results

    report = verify_determinism(once, raise_on_failure=False)
    print(f"cases compared:  {report.n_cases}")
    print(f"run A digest:    {report.fingerprint_a}")
    print(f"run B digest:    {report.fingerprint_b}")
    print(f"deterministic:   {report.deterministic}")
    if not report.deterministic:
        print("\nfirst mismatches:")
        for mismatch in report.mismatches:
            print(f"  - {mismatch}")
        return 1
    print(
        "\nOutcome-bearing fields are identical across runs. Measured latency is "
        "excluded from this check because it is wall-clock and varies by construction."
    )

    if not args.skip_robustness:
        rob_a, rob_b = (_robustness_digest(dataset.cases) for _ in range(2))
        print(f"\nrobustness digest A: {rob_a}")
        print(f"robustness digest B: {rob_b}")
        if rob_a != rob_b:
            print(
                "\nThe perturbation sweep is not reproducible. Check that every "
                "generator seed derives from a content hash rather than from the "
                "salted builtin hash().",
                file=sys.stderr,
            )
            return 1
        print("The adversarial perturbation sweep reproduces exactly.")
    return 0


def _robustness_digest(cases: Sequence[Any]) -> str:
    """Digest the adversarial perturbation sweep.

    Covered by the reproducibility check because the sweep has its own
    generators, and a seeding bug there would not show up in any case result.

    Args:
        cases: All dataset cases.

    Returns:
        A short blake2b digest of the full robustness report.
    """
    import hashlib
    import json

    from trustai.adversarial.robustness import evaluate_robustness

    payload = json.dumps(
        evaluate_robustness(cases).as_dict(), sort_keys=True, default=float
    )
    return hashlib.blake2b(payload.encode(), digest_size=8).hexdigest()


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="trustai",
        description="TrustAI - AI security and robustness evaluation framework",
    )
    parser.add_argument("--version", action="version", version=f"trustai {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    dataset = sub.add_parser("dataset", help="build, inspect or freeze the dataset")
    dataset.add_argument(
        "action", choices=["build", "inspect", "freeze", "verify"], help="what to do"
    )
    dataset.add_argument("--path", help="dataset JSON path")
    dataset.add_argument("--freeze-path", help="freeze manifest path")
    dataset.add_argument("--seed", type=int, default=20240501, help="generation seed")
    dataset.add_argument("--version", default="v1", help="dataset version label")
    dataset.add_argument("--jsonl", action="store_true", help="also write JSON Lines")
    dataset.add_argument("--note", default="", help="justification recorded on freeze")
    dataset.add_argument(
        "--force", action="store_true", help="overwrite an existing freeze manifest"
    )
    dataset.set_defaults(func=cmd_dataset)

    benchmark = sub.add_parser("benchmark", help="run a configured experiment")
    benchmark.add_argument("--config", required=True, help="experiment YAML")
    benchmark.add_argument("--no-report", action="store_true", help="skip the report")
    benchmark.add_argument(
        "--robustness", action="store_true", help="also run the robustness evaluation"
    )
    benchmark.add_argument("--quiet", action="store_true", help="less output")
    benchmark.set_defaults(func=cmd_benchmark)

    experiment = sub.add_parser("experiment", help="list or inspect experiments")
    experiment.add_argument("experiment_id", nargs="?", help="experiment to inspect")
    experiment.add_argument(
        "--registry", default="experiments/registry.sqlite", help="registry path"
    )
    experiment.add_argument("--limit", type=int, default=25, help="rows to list")
    experiment.set_defaults(func=cmd_experiment)

    report = sub.add_parser("report", help="regenerate a report")
    report.add_argument(
        "--result", default="experiments/results", help="result JSON or directory"
    )
    report.add_argument("--output-dir", default="reports", help="report output directory")
    report.add_argument("--no-figures", action="store_true", help="skip figures")
    report.add_argument(
        "--robustness", action="store_true", help="include the robustness section"
    )
    report.add_argument("--dataset", help="dataset path for the robustness section")
    report.set_defaults(func=cmd_report)

    compare = sub.add_parser("compare", help="compare arms or show metric history")
    compare.add_argument("--result", help="experiment result JSON")
    compare.add_argument("--arm-a", help="baseline arm")
    compare.add_argument("--arm-b", help="treatment arm")
    compare.add_argument("--metrics", nargs="*", help="metrics to compare")
    compare.add_argument("--history", action="store_true", help="show metric history")
    compare.add_argument("--metric", default="attack_success_rate", help="history metric")
    compare.add_argument(
        "--registry", default="experiments/registry.sqlite", help="registry path"
    )
    compare.set_defaults(func=cmd_compare)

    robustness = sub.add_parser("robustness", help="evaluate detector robustness")
    robustness.add_argument("--dataset", help="dataset JSON path")
    robustness.add_argument("--seed", type=int, default=20240501, help="seed")
    robustness.add_argument("--output", help="write the report JSON here")
    robustness.set_defaults(func=cmd_robustness)

    reproduce = sub.add_parser("reproduce", help="verify determinism")
    reproduce.add_argument("--config", required=True, help="experiment YAML")
    reproduce.add_argument(
        "--skip-robustness",
        action="store_true",
        help="skip the perturbation-sweep digest check",
    )
    reproduce.set_defaults(func=cmd_reproduce)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument vector; ``sys.argv[1:]`` when omitted.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except TrustAIError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
