import math
from time import perf_counter

from .base import Context, document
from .popular import Popular
from .registry import REGISTRY


def _check_number(value, rule):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Paramètre invalide : ' + rule.get('label', 'valeur'))
    if not rule['min'] <= value <= rule['max']:
        raise ValueError('Paramètre invalide : ' + rule.get('label', 'valeur'))


def normalize_parameters(id_, supplied, limit):
    spec = REGISTRY[id_]['parameters']
    if set(supplied) - set(spec):
        raise ValueError('Paramètre non pris en charge pour cet algorithme')
    result = {}
    for key, rule in spec.items():
        value = supplied.get(key, rule['default'])
        kind = rule.get('type', 'number')
        if kind == 'select':
            allowed = [option['value'] for option in rule.get('options', [])]
            if not isinstance(value, str) or value not in allowed:
                raise ValueError('Paramètre invalide : ' + rule.get('label', key))
        elif kind == 'boolean':
            if not isinstance(value, bool):
                raise ValueError('Paramètre invalide : ' + rule.get('label', key))
        elif kind == 'integer':
            if type(value) is not int:
                raise ValueError('Le paramètre doit être entier : ' + rule.get('label', key))
            _check_number(value, rule)
        else:
            _check_number(value, rule)
        if key == 'candidate_pool' and (type(value) is not int or value < limit):
            raise ValueError('Le nombre de candidats doit être entier et au moins égal à K')
        result[key] = value
    return result


def recommend(id_, resources, interests, popularity, limit=6, parameters=None, interactions=None, user_id='', recent_popularity=None, resource_meta=None, allow_demo=False):
    if id_ not in REGISTRY:
        raise ValueError('Algorithme inconnu')
    if len(resources) > 5000:
        raise ValueError('Le pilote est limité à 5000 ressources actives')
    parameters = normalize_parameters(id_, parameters or {}, limit)
    resources = sorted(resources, key=lambda r: r.id)
    context = Context(
        tuple(r.id for r in resources),
        tuple(document(r) for r in resources),
        ' '.join(interests),
        tuple(popularity.get(r.id, 0) for r in resources),
        interactions=tuple(interactions or ()),
        user_id=user_id,
        recent_popularity=tuple(recent_popularity or ()),
        resource_meta=tuple(resource_meta or ()),
        allow_demo=allow_demo,
    )
    start = perf_counter()
    ranking = REGISTRY[id_]['algorithm'].rank(context, limit, parameters) if resources else Popular().rank(context, limit, {})
    if ranking.items is not None:
        ranked = list(zip(ranking.items, ranking.scores))
    else:
        ranked = [(resources[i], score) for i, score in zip(ranking.indices, ranking.scores)]
    return {
        'algorithm': id_,
        'effective_algorithm': ranking.effective_algorithm,
        'fallback': bool(resources) and ranking.effective_algorithm != id_,
        'version': REGISTRY[id_]['version'],
        'parameters': parameters,
        'profile_source': 'declared_interests',
        'elapsed_ms': round((perf_counter() - start) * 1000, 2),
        'reason': ranking.reason,
        'metadata': ranking.metadata,
        'ranked': ranked,
    }
