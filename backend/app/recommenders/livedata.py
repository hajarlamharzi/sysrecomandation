"""Collect the signals already stored by the application.

The mapping is deliberately conservative:

* an opening/one event is weak evidence;
* repeated heartbeats, substantial coverage or a download add weight;
* favourite and explicit "useful" feedback become explicit ratings;
* an explicit "not useful" is the only negative signal;
* an absent row is unknown and is never inserted as a negative rating.
"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from .base import Interaction


def _utc(value):
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def collect(db, resources, window_days=30, reference=None):
    from ..db import Event, Feedback

    resource_map = {resource.id: resource for resource in resources}
    event_stats = defaultdict(lambda: {'count': 0, 'max_position': 0.0, 'ended': False, 'download': False, 'last': None})
    event_users = defaultdict(set)
    recent_users = defaultdict(set)
    reference = _utc(reference) or datetime.now(timezone.utc)
    start = reference - timedelta(days=max(1, int(window_days)))
    rows = db.execute(select(Event.user_id, Event.resource_id, Event.event_type, Event.occurred_at, Event.position_seconds)).all()
    for user_id, resource_id, event_type, occurred_at, position in rows:
        event_users[resource_id].add(user_id)
        when = _utc(occurred_at)
        if when and when >= start:
            recent_users[resource_id].add(user_id)
        stats = event_stats[(user_id, resource_id)]
        stats['count'] += 1
        stats['max_position'] = max(stats['max_position'], float(position or 0))
        stats['ended'] = stats['ended'] or event_type == 'ended'
        stats['download'] = stats['download'] or event_type == 'resource_download'
        if when and (stats['last'] is None or when > stats['last']):
            stats['last'] = when

    feedback_rows = db.execute(select(Feedback.user_id, Feedback.resource_id, Feedback.useful, Feedback.favorite, Feedback.updated_at)).all()
    explicit = {}
    for user_id, resource_id, useful, favorite, updated_at in feedback_rows:
        if useful is False and not favorite:
            value = 1.5
        elif favorite and useful is True:
            value = 5.0
        elif favorite:
            value = 4.5
        elif useful is True:
            value = 4.0
        else:
            value = 3.0
        explicit[(user_id, resource_id)] = (value, _utc(updated_at))

    popularity = {id_: len(users) for id_, users in event_users.items()}
    # A feedback without any event is still an interaction for the explicit
    # signal, but popularity keeps its historical definition: distinct event users.
    for (user_id, resource_id) in explicit:
        popularity.setdefault(resource_id, len(event_users[resource_id]))
    recent = {id_: len(users) for id_, users in recent_users.items()}

    interactions = []
    keys = set(event_stats) | set(explicit)
    for user_id, resource_id in sorted(keys):
        if resource_id not in resource_map:
            continue
        stats = event_stats.get((user_id, resource_id))
        implicit = 0.0
        if stats and stats['count']:
            implicit = 1.0
            if stats['count'] >= 3:
                implicit += 1.0
            resource = resource_map[resource_id]
            duration = float(getattr(resource, 'duration', 0) or 0)
            coverage = stats['max_position'] / duration if duration else 0.0
            if stats['ended'] or coverage >= 0.5:
                implicit += 1.0
            if stats['download']:
                implicit += 1.0
            implicit = min(5.0, implicit)
        if (user_id, resource_id) in explicit:
            value, when = explicit[(user_id, resource_id)]
            # An explicit opinion dominates; useful=False is the only negative.
            value = value if value < 3 else max(value, implicit)
            kind = 'explicit'
        else:
            value, when = implicit, stats['last'] if stats else None
            kind = 'implicit'
        if value > 0:
            interactions.append(Interaction(user_id, resource_id, float(value), kind, when))
    return {
        'popularity': popularity,
        'recent_popularity': recent,
        'interactions': interactions,
        'window_days': int(window_days),
    }
