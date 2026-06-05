from __future__ import annotations

from typing import Any, Protocol


class SyntheticRunner(Protocol):
    def __init__(self, config: dict[str, Any]) -> None: ...

    def run(self) -> dict[str, Any]: ...


_RUNNERS: dict[str, type[SyntheticRunner]] = {}


def register_runner(name: str, runner_cls: type[SyntheticRunner]) -> None:
    key = name.strip().lower()
    if not key:
        raise ValueError("Runner name must be non-empty.")
    if key in _RUNNERS:
        raise ValueError(f"Runner '{key}' is already registered.")
    _RUNNERS[key] = runner_cls


def get_runner(name: str) -> type[SyntheticRunner]:
    key = name.strip().lower()
    try:
        return _RUNNERS[key]
    except KeyError as exc:
        supported = ", ".join(sorted(_RUNNERS)) or "<none>"
        raise ValueError(
            f"Unsupported model '{name}'. Supported values: {supported}."
        ) from exc


def available_runners() -> tuple[str, ...]:
    return tuple(sorted(_RUNNERS))
