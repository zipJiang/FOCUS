"""Which layer may import which: the backend integrations stay swappable.

Every import in a module counts, including those deferred into functions. The rules:

* the critic service is a service: it knows no trainer, FOCUS integration, or Slime;
* what every backend shares (``common``, ``warmup``) imports no backend;
* backends do not import each other;
* in the Slime package, only the driver and the critic's hosting touch Ray -- the
  hooks, contract, samples, and rollout are what Slime calls back, nothing more;
* the critic's client side and its settings need no torch, so rollout processes and
  launchers import them on the core install.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import focus

ROOT = Path(focus.__file__).parent


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
    return names


def _modules(package: str) -> list[Path]:
    base = ROOT.joinpath(*package.split(".")[1:])
    return sorted(base.rglob("*.py")) if base.is_dir() else [base.with_suffix(".py")]


def _violations(package: str, forbidden: tuple[str, ...]) -> list[str]:
    return [
        f"{path.relative_to(ROOT.parent)} imports {name}"
        for path in _modules(package)
        for name in sorted(_imports(path))
        if any(name == f or name.startswith(f + ".") for f in forbidden)
    ]


@pytest.mark.parametrize(
    ("package", "forbidden"),
    [
        ("focus.services.critic", ("focus.integrations", "slime", "tinker")),
        ("focus.integrations.common", ("slime", "tinker", "ray")),
        ("focus.integrations.warmup", ("slime", "tinker", "ray")),
        ("focus.integrations.slime", ("focus.integrations.tinker", "tinker")),
        ("focus.integrations.tinker", ("focus.integrations.slime", "slime", "ray")),
        ("focus.integrations.slime.hooks", ("ray", "slime.ray")),
        ("focus.integrations.slime._contract", ("ray", "slime.ray")),
        ("focus.integrations.slime.samples", ("ray", "slime.ray")),
        ("focus.integrations.slime.rollout", ("ray", "slime.ray")),
        ("focus.services.critic.client", ("torch", "accelerate")),
        ("focus.services.critic.config", ("torch", "accelerate")),
    ],
)
def test_layers_import_only_what_they_may(
    package: str, forbidden: tuple[str, ...]
) -> None:
    assert _violations(package, forbidden) == []


def test_the_rules_see_deferred_imports() -> None:
    # ray_host imports Ray only inside functions; the scan must still find it.
    assert "ray" in _imports(ROOT / "services" / "critic" / "ray_host.py")
