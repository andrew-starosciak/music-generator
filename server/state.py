"""Parameter state manager."""

from __future__ import annotations

from typing import Any, Callable

from server.param_registry import ParamRegistry


class ParameterStateManager:
    def __init__(self, registry: ParamRegistry) -> None:
        self._registry = registry
        self._state: dict[str, Any] = registry.defaults()
        self._callbacks: list[Callable[[str, Any], None]] = []

    def get(self, path: str) -> Any:
        return self._state.get(path)

    def set(self, path: str, value: Any) -> Any:
        value = self._registry.validate(path, value)
        self._state[path] = value
        for cb in self._callbacks:
            cb(path, value)
        return value

    def set_many(self, changes: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for path, value in changes.items():
            result[path] = self.set(path, value)
        return result

    def snapshot(self) -> dict[str, Any]:
        return dict(self._state)

    def load_snapshot(self, data: dict[str, Any]) -> None:
        for path, value in data.items():
            if self._registry.get_def(path) is not None:
                try:
                    self.set(path, value)
                except (KeyError, ValueError):
                    pass

    def on_change(self, callback: Callable[[str, Any], None]) -> None:
        self._callbacks.append(callback)
