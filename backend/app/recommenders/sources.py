"""Candidate sets and matrices shared by the advanced recommenders.

The same module makes the boundary explicit:

* ``demo`` uses the hand-written dataset from :mod:`datasets`;
* ``live`` uses the active catalogue and the interactions collected by the app.

When ``dataset='demo'`` is requested outside an administrator preview, the
caller is redirected to ``live``. This prevents synthetic items from appearing
in a learner's "Pour vous" list.
"""

from dataclasses import dataclass
from collections import defaultdict

from .datasets import DEMO_ITEMS, DEMO_RATINGS, demo_candidates


@dataclass(frozen=True)
class LiveItem:
    id: str
    title: str
    description: str
    topic: str
    tags: tuple[str, ...]
    kind: str
    popularity: int

    def text(self):
        return ' '.join([self.title, self.title, self.topic, ' '.join(self.tags), self.description])

    def public(self):
        return {
            'id': self.id,
            'title': self.title,
            'description': self.description,
            'topic': self.topic,
            'level': 'Catalogue',
            'kind': self.kind,
            'duration': 0,
            'url': '',
            'tags': list(self.tags),
            'course_id': None,
            'archived': False,
            'demo': False,
        }


def item_text(item):
    return item.text()


def item_public(item):
    return item.public()


def resolve_dataset(context, requested):
    """Return ``demo`` or ``live`` without ever leaking demo data to learners."""
    if requested == 'demo' and context.allow_demo:
        return 'demo'
    return 'live'


def candidates(context, requested='demo'):
    """Return (items, texts, popularity, source)."""
    source = resolve_dataset(context, requested)
    if source == 'demo':
        items = demo_candidates()
        return items, [item.text() for item in items], [0] * len(items), source
    items = []
    for index, id_ in enumerate(context.ids):
        meta = context.resource_meta[index] if index < len(context.resource_meta) else {}
        items.append(LiveItem(
            id=id_,
            title=meta.get('title') or id_,
            description=meta.get('description') or '',
            topic=meta.get('topic') or '',
            tags=tuple(meta.get('tags') or ()),
            kind=meta.get('kind') or 'file',
            popularity=context.popularity[index] if index < len(context.popularity) else 0,
        ))
    return items, list(context.documents), list(context.popularity), source


def rating_matrix(context, requested='demo'):
    """Return (users, item_ids, ratings, source).

    ``ratings[user][item]`` is a number on the 1..5 scale. For live data the
    service aggregates explicit feedback and engagement into that scale; an
    absent cell stays absent.
    """
    source = resolve_dataset(context, requested)
    if source == 'demo':
        return list(DEMO_RATINGS), [item.id for item in DEMO_ITEMS], {u: dict(v) for u, v in DEMO_RATINGS.items()}, source

    aggregate = defaultdict(list)
    for row in context.interactions:
        if row.resource_id in context.ids:
            aggregate[(row.user_id, row.resource_id)].append(float(row.value))
    users = sorted({user for user, _ in aggregate})
    ratings = defaultdict(dict)
    for (user, item), values in aggregate.items():
        # Explicit values already dominate in the collector; averaging keeps the
        # matrix bounded and reproducible when several signals exist.
        ratings[user][item] = max(1.0, min(5.0, sum(values) / len(values)))
    return users, list(context.ids), {user: dict(items) for user, items in ratings.items()}, source


def user_history(context, user_id, requested='demo'):
    """Return sorted [(item_id, value, kind)] for one learner."""
    source = resolve_dataset(context, requested)
    if source == 'demo':
        return [(item, float(value), 'explicit') for item, value in sorted(DEMO_RATINGS.get(user_id, {}).items())]
    return [(row.resource_id, float(row.value), row.kind) for row in context.interactions if row.user_id == user_id and row.resource_id in context.ids]


def history_count(context, user_id, requested='demo'):
    return len(user_history(context, user_id, requested))


def target_user(context, requested_user, requested='demo'):
    if requested == 'demo' and context.allow_demo:
        return requested_user
    return context.user_id


def demo_users():
    return list(DEMO_RATINGS)


def item_lookup(items):
    return {item.id: item for item in items}
