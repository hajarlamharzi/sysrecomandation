from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class Interaction:
    """One learner/resource signal. Absence of a row is unknown, never a negative."""

    user_id: str
    resource_id: str
    value: float
    kind: str = 'implicit'
    occurred_at: datetime | None = None


@dataclass(frozen=True)
class Context:
    ids: tuple[str, ...]
    documents: tuple[str, ...]
    profile: str
    popularity: tuple[int, ...]
    # Optional extensions used by collaborative, adaptive and hybrid families.
    interactions: tuple[Interaction, ...] = ()
    user_id: str = ''
    recent_popularity: tuple[int, ...] = ()
    resource_meta: tuple[dict, ...] = ()
    # Only administrator previews may use the clearly labelled pedagogical data.
    allow_demo: bool = False


@dataclass
class Ranking:
    indices: list[int]
    scores: list[float]
    effective_algorithm: str
    reason: str
    metadata: dict = field(default_factory=dict)
    # Custom, clearly labelled items (pedagogical datasets and simulators).
    # When present, the service does not index the live catalogue with indices.
    items: list[dict] | None = None


class Algorithm(Protocol):
    def rank(self, context: Context, limit: int, parameters: dict) -> Ranking: ...


class ModelUnavailable(RuntimeError):
    pass


def document(resource):
    """Only teaching metadata; never a media URL or participant identity."""
    return ' '.join([resource.title, resource.title, resource.topic, ' '.join(resource.tags), resource.description])
