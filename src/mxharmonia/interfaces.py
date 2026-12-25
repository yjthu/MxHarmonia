"""Integration backend interfaces (embedding-style or graph-style)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class IntegrationOutput:
    kind: str  # "embedding" or "graph"
    embedding: np.ndarray | None = None
    connectivities: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class IntegrationBackend(ABC):
    name: str = "base"
    output_kind: str = "embedding"
    implementation_license: str = "Unknown"

    @abstractmethod
    def run(
        self,
        adata: Any,
        batch_key: str = "batch",
        params: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> IntegrationOutput:
        raise NotImplementedError
