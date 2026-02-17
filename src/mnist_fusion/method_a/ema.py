from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class EMAState:
    decay: float
    step: int = 0


class EMA:
    """Exponential moving average for model parameters."""

    def __init__(self, model: Any, decay: float) -> None:
        self.model = model
        self.decay = decay
        self.state = EMAState(decay=decay, step=0)
        self.shadow: Dict[str, Any] = {}
        self._backup: Optional[Dict[str, Any]] = None
        for name, param in getattr(model, "named_parameters", lambda: [])():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    def update(self) -> None:
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow:
                self.shadow[name] = param.detach().clone()
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1 - self.decay)
        self.state.step += 1

    def apply_to(self) -> None:
        self._backup = {}
        for name, param in self.model.named_parameters():
            if name in self.shadow:
                self._backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].data)

    def restore(self) -> None:
        if self._backup is None:
            return
        for name, param in self.model.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name].data)
        self._backup = None
