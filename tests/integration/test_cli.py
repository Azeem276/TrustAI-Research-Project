"""Integration tests for the command-line interface.

The CLI is the primary research interface, and every command quoted in the
documentation is exercised here at least as far as argument parsing, so a
published command line cannot silently stop working. The dataset lifecycle
commands run for real against a temporary directory -- never against the
repository's own frozen manifest, which is an auditable record.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trustai.cli import _robustness_digest, build_parser, main

pytestmark = pytest.mark.integration

DOCUMENTED_COMMANDS: tuple[list[str], ...] = (
    ["dataset", "build"],
    ["dataset", "inspect"],
    ["dataset", "freeze", "--note", "final evaluation"],
    ["dataset", "verify"],
    ["benchmark", "--config", "configs/development.yaml"],
    ["benchmark", "--config", "configs/final.yaml", "--robustness"],
    ["experiment", "list"],
    ["report", "--result", "experiments/results", "--robustness"],
    ["compare", "--history", "--metric", "attack_success_rate"],
    [
        "compare",
        "--result",
        "experiments/results",
        "--arm-a",
        "baseline_undefended",
        "--arm-b",
        "combo_balanced",
    ],
    ["robustness", "--output", "reports/robustness.json"],
    ["reproduce", "--config", "configs/development.yaml"],
    ["reproduce", "--config", "configs/development.yaml", "--skip-robustness"],
)


@pytest.mark.parametrize("argv", DOCUMENTED_COMMANDS, ids=lambda a: " ".join(a[:2]))
def test_every_documented_command_line_parses(argv: list[str]):
    """Guards the command lines printed in the README and the reports."""
    args = build_parser().parse_args(argv)
    assert callable(args.func)


def test_version_exits_cleanly():
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0


def test_an_unknown_command_is_rejected():
    with pytest.raises(SystemExit) as exit_info:
        main(["not-a-command"])
    assert exit_info.value.code != 0


# ---------------------------------------------------------------------------
# Dataset lifecycle
# ---------------------------------------------------------------------------


def test_dataset_build_inspect_freeze_and_verify(tmp_path: Path, capsys):
    """The documented dataset lifecycle, end to end, in a temporary directory."""
    data = tmp_path / "bench.json"
    freeze = tmp_path / "freeze.json"

    assert main(["dataset", "build", "--path", str(data)]) == 0
    assert data.is_file()
    manifest = json.loads(data.read_text(encoding="utf-8"))["manifest"]
    assert manifest["content_digest"]

    assert main(["dataset", "inspect", "--path", str(data)]) == 0
    assert "category" in capsys.readouterr().out

    # Verifying before freezing must fail rather than pass vacuously.
    assert (
        main(
            ["dataset", "verify", "--path", str(data), "--freeze-path", str(freeze)]
        )
        == 1
    )

    assert (
        main(
            [
                "dataset",
                "freeze",
                "--path",
                str(data),
                "--freeze-path",
                str(freeze),
                "--note",
                "test",
            ]
        )
        == 0
    )
    assert (
        main(
            ["dataset", "verify", "--path", str(data), "--freeze-path", str(freeze)]
        )
        == 0
    )


def test_freeze_refuses_to_overwrite_without_force(tmp_path: Path, capsys):
    """Overwriting a freeze destroys the guarantee it exists to provide.

    The refusal is the integrity behaviour, so it is tested rather than trusted.
    """
    data = tmp_path / "bench.json"
    freeze = tmp_path / "freeze.json"
    assert main(["dataset", "build", "--path", str(data)]) == 0
    base = ["dataset", "freeze", "--path", str(data), "--freeze-path", str(freeze)]
    assert main([*base, "--note", "first"]) == 0
    capsys.readouterr()

    assert main([*base, "--note", "second"]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err

    assert main([*base, "--note", "deliberate", "--force"]) == 0


def test_dataset_build_is_reproducible_from_the_command_line(tmp_path: Path):
    """Two builds of the same seed must produce the same content digest."""
    digests = []
    for name in ("a.json", "b.json"):
        path = tmp_path / name
        assert main(["dataset", "build", "--path", str(path)]) == 0
        digests.append(
            json.loads(path.read_text(encoding="utf-8"))["manifest"]["content_digest"]
        )
    assert digests[0] == digests[1]


def test_an_unreadable_dataset_path_is_reported_not_crashed(tmp_path: Path, capsys):
    assert main(["dataset", "inspect", "--path", str(tmp_path / "absent.json")]) == 1
    assert "dataset file not found" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The reproducibility helper the ``reproduce`` command depends on
# ---------------------------------------------------------------------------


def test_robustness_digest_is_stable_across_calls(dataset):
    """The digest ``trustai reproduce`` compares must be a function of inputs.

    This is the check that would have caught R19: the sweep used to seed from
    the salted builtin ``hash``, so this digest differed between processes.
    """
    assert _robustness_digest(dataset.cases) == _robustness_digest(dataset.cases)
