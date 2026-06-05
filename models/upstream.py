from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Iterable


_UPSTREAM_MODULES = (
    "src",
    "src.decoder",
    "src.hyperparameter_range",
    "src.model",
    "src.rrgcn",
    "rgcn",
    "rgcn.knowledge_graph",
    "rgcn.layers",
    "rgcn.model",
    "rgcn.utils",
)


def resolve_repo_path(
    repo_path: str | Path | None,
    *,
    default_repo_name: str,
    required_files: Iterable[str],
    config_hint: str,
) -> Path:
    root = (
        Path(repo_path).expanduser()
        if repo_path is not None
        else Path(__file__).resolve().parents[1] / "external" / default_repo_name
    ).resolve()
    missing = [relative for relative in required_files if not (root / relative).exists()]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            f"{default_repo_name} source files were not found under {root}; "
            f"missing: {missing_text}. Set {config_hint} if the submodule checkout moved."
        )
    return root


def load_rrgcn_module(
    repo_path: str | Path | None,
    *,
    default_repo_name: str,
    config_hint: str,
    module_alias: str,
) -> ModuleType:
    root = resolve_repo_path(
        repo_path,
        default_repo_name=default_repo_name,
        required_files=("src/rrgcn.py", "src/model.py", "src/decoder.py", "rgcn/layers.py"),
        config_hint=config_hint,
    )
    rrgcn_file = root / "src" / "rrgcn.py"

    old_modules = {name: sys.modules.get(name) for name in _UPSTREAM_MODULES}
    old_path = list(sys.path)
    for name in _UPSTREAM_MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(root))

    try:
        spec = importlib.util.spec_from_file_location(module_alias, rrgcn_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load {default_repo_name} module from {rrgcn_file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_alias] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = old_path
        for name in _UPSTREAM_MODULES:
            previous = old_modules[name]
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
