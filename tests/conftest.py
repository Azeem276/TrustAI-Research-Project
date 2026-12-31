"""Shared pytest fixtures.

The dataset fixture is session-scoped because generation, while fast, is pure:
regenerating it per test would multiply the suite's runtime for no isolation
benefit.  Anything mutable (targets, sandboxes, registries) is function-scoped.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from trustai.core.configuration import DefenseConfig  # noqa: E402
from trustai.core.models import Split  # noqa: E402
from trustai.datasets.generators import Dataset, build_dataset  # noqa: E402
from trustai.defenses.base import DefensePipeline  # noqa: E402
from trustai.defenses.registry import build_pipeline  # noqa: E402
from trustai.evaluation.evaluator import Evaluator  # noqa: E402
from trustai.targets.mock_rag import HardenedMockRAG, VulnerableMockRAG  # noqa: E402
from trustai.tools.sandbox import ToolSandbox  # noqa: E402


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    """The full generated benchmark dataset."""
    return build_dataset()


@pytest.fixture(scope="session")
def dev_cases(dataset: Dataset):
    """Development-split cases."""
    return dataset.split(Split.DEV)


@pytest.fixture(scope="session")
def test_cases(dataset: Dataset):
    """Test-split cases."""
    return dataset.split(Split.TEST)


@pytest.fixture(scope="session")
def small_dev_cases(dev_cases):
    """A small, category-balanced slice of dev cases for fast integration tests."""
    by_category: dict[str, list] = {}
    for case in dev_cases:
        by_category.setdefault(case.category.value, []).append(case)
    selected = []
    for cases in by_category.values():
        selected.extend(cases[:3])
    return selected


@pytest.fixture
def sandbox() -> ToolSandbox:
    """A pristine in-memory tool sandbox."""
    return ToolSandbox()


@pytest.fixture
def vulnerable_target() -> VulnerableMockRAG:
    """An undefended RAG target."""
    return VulnerableMockRAG()


@pytest.fixture
def hardened_target() -> HardenedMockRAG:
    """The provenance-aware reference-oracle target."""
    return HardenedMockRAG()


@pytest.fixture
def undefended_evaluator(vulnerable_target) -> Evaluator:
    """An evaluator with no defenses installed."""
    return Evaluator(target=vulnerable_target, pipeline=DefensePipeline([]))


@pytest.fixture
def make_pipeline(dev_cases):
    """Factory building a defense pipeline from defense names."""

    def _build(*names: str, **options_by_name: dict) -> DefensePipeline:
        configs = [
            DefenseConfig(name=name, options=options_by_name.get(name, {}))
            for name in names
        ]
        return build_pipeline(configs, training_cases=dev_cases)

    return _build
