"""Dependency rule: each layer imports only itself and layers inside it."""

import ast
from pathlib import Path

import pytest

ROOT = Path("aura")
ALLOWED = {
    "domain": {"domain"},
    "application": {"domain", "application"},
    "adapters": {"domain", "application", "adapters"},
    "interfaces": {"domain", "application", "adapters", "interfaces"},
}
# Third-party packages the inner layers may use; anything else there is a leak (pandas, torch, ...).
INNER_THIRD_PARTY = {"numpy"}
STDLIB = {
    "__future__", "abc", "collections", "collections.abc", "dataclasses", "functools", "itertools", "math",
    "re", "statistics", "time", "typing",
}  # fmt: skip


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("layer", sorted(ALLOWED))
def test_layer_imports(layer):
    for path in (ROOT / layer).rglob("*.py"):
        for name in _imports(path):
            parts = name.split(".")
            if parts[0] == "aura":
                assert len(parts) > 1 and parts[1] in ALLOWED[layer], f"{path} imports {name}"
            elif layer in {"domain", "application"}:
                assert name in STDLIB or parts[0] in INNER_THIRD_PARTY, f"{path} imports {name}"


def test_torch_and_lightgbm_never_imported_together():
    """They segfault in one process (DESIGN 2026-11-24); only presets may import adapters lazily."""
    for path in ROOT.rglob("*.py"):
        names = {n.split(".")[0] for n in _imports(path)}
        assert not {"torch", "lightgbm"} <= names, path
