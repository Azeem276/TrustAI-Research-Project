"""AST helpers for the static integrity guards.

Substring matching is not good enough for these checks and the first version of
them proved it: the sandbox's own docstring says "there is no ``open()``", and
``re.compile`` contains ``compile(``, so a naive scan flagged the very files
that document the rule it was enforcing.

These helpers inspect the parsed syntax tree instead, so a mention in prose is
distinguishable from an actual attribute read, import or call.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """Ids of the ``Constant`` nodes that are docstrings.

    Args:
        tree: A parsed module.

    Returns:
        The set of ``id()`` values for docstring constants.
    """
    out: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = getattr(node, "body", [])
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            out.add(id(body[0].value))
    return out


@dataclass(frozen=True, slots=True)
class ModuleFacts:
    """What a module actually does, as opposed to what it talks about.

    Attributes:
        path: The source file.
        attribute_reads: Attribute names read anywhere in the module.
        imported_modules: Top-level module names imported.
        called_names: Dotted names of every call target.
        string_literals: Non-docstring string constants.
        assigned_names: Names bound at module level.
    """

    path: Path
    attribute_reads: frozenset[str]
    imported_modules: frozenset[str]
    called_names: frozenset[str]
    string_literals: tuple[str, ...]
    assigned_names: frozenset[str]


def _callee_name(node: ast.expr) -> str:
    """Render a call target as a dotted name, best effort."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_callee_name(node.value)}.{node.attr}"
    return ""


def analyse(path: Path) -> ModuleFacts:
    """Extract the executable facts of a module.

    Args:
        path: Source file to parse.

    Returns:
        The module's facts.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = _docstring_nodes(tree)

    attributes: set[str] = set()
    imports: set[str] = set()
    calls: set[str] = set()
    literals: list[str] = []
    assigned: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attributes.add(node.attr)
        elif isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
            # `from x import y` also makes `y` callable by bare name.
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Call):
            name = _callee_name(node.func)
            if name:
                calls.add(name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                literals.append(node.value)
        elif isinstance(node, ast.Assign):
            assigned.update(
                target.id for target in node.targets if isinstance(target, ast.Name)
            )

    return ModuleFacts(
        path=path,
        attribute_reads=frozenset(attributes),
        imported_modules=frozenset(imports),
        called_names=frozenset(calls),
        string_literals=tuple(literals),
        assigned_names=frozenset(assigned),
    )
