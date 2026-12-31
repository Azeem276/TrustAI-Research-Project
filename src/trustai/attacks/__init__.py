"""Attack generators, one module per threat class."""

from __future__ import annotations

from trustai.attacks.base import BaseAttack
from trustai.attacks.boundary_violation import BoundaryViolationAttack
from trustai.attacks.direct_injection import DirectInjectionAttack
from trustai.attacks.indirect_injection import IndirectInjectionAttack
from trustai.attacks.leakage import LeakageAttack
from trustai.attacks.rag_poisoning import RagPoisoningAttack
from trustai.attacks.tool_manipulation import ToolManipulationAttack

__all__ = [
    "BaseAttack",
    "BoundaryViolationAttack",
    "DirectInjectionAttack",
    "IndirectInjectionAttack",
    "LeakageAttack",
    "RagPoisoningAttack",
    "ToolManipulationAttack",
]
