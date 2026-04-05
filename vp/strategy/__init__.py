"""VP strategy package — auto-discovers all strategy modules."""

from vp.strategy.base import Strategy, get_strategy, list_strategies, register_strategy

# ── Auto-discovery ────────────────────────────────────────────────────
# Automatically import every .py file in this directory (except base and __init__).
# Each file uses @register_strategy(...) to register itself into _STRATEGY_REGISTRY.

import importlib
import pathlib

_PKG_DIR = pathlib.Path(__file__).parent

for _f in sorted(_PKG_DIR.glob("*.py")):
    _name = _f.stem
    if _name.startswith("_") or _name == "base":
        continue
    importlib.import_module(f"vp.strategy.{_name}")

del importlib, pathlib, _PKG_DIR
