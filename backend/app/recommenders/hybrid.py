"""Chapter 7 — weighted, switching and cascade hybrids."""

import numpy as np

from .base import Ranking
from .knn import _item_means, _item_similarities, _mean
from .popular import Popular
from .sources import candidates as candidate_items, rating_matrix, target_user, user_history
from .text_features import lexical_index


def _normalize(values):
    if not values:
        return [], (0.0, 0.0)
    low, high = min(values), max(values)
    if high - low <= 1e-12:
        return [0.0 for _ in values], (low, high)
    return [(value - low) / (high - low) for value in values], (low, high)


def _content_scores(context, requested):
    items, texts, _, source = candidate_items(context, requested)
    vectorizer, matrix = lexical_index(tuple(texts))
    if vectorizer is None or not context.profile.strip():
        return items, source, np.zeros(len(items)), {'profile': context.profile, 'empty_profile': True}
    scores = (matrix @ vectorizer.transform([context.profile]).T).toarray().ravel()
    return items, source, scores, {'profile': context.profile, 'empty_profile': False}


def _item_knn_scores(context, requested, target, k, min_common):
    users, item_ids, ratings, source = rating_matrix(context, requested)
    if target not in ratings:
        return None, None, source, {'available': False, 'reason': f'utilisateur {target} absent de la matrice'}
    rated = ratings[target]
    item_means = _item_means(ratings, item_ids)
    scores = {}
    neighbours = {}
    for item in item_ids:
        if item in rated:
            continue
        selected = _item_similarities(item, [other for other in item_ids if other in rated], ratings, users, k, min_common, True)
        neighbours[item] = selected
        active = [row for row in selected if row['item'] in rated]
        denominator = sum(row['similarity'] for row in active)
        if active and denominator > 0:
            scores[item] = item_means.get(item, 0.0) + sum(row['similarity'] * (rated[row['item']] - item_means[row['item']]) for row in active) / denominator
        else:
            scores[item] = None
    return scores, neighbours, source, {
        'available': True,
        'target_user': target,
        'item_means': {item: round(value, 4) for item, value in item_means.items()},
        'rated': {item: value for item, value in sorted(rated.items())},
    }


def _custom(items, order, source):
    if source != 'demo':
        return None
    return [items[i].public() for i in order]


def _finish(context, items, order, scores, source, effective, reason, metadata):
    if source == 'demo':
        return Ranking(list(range(len(order))), scores, effective, reason, metadata, items=[items[i].public() for i in order])
    index = {item.id: position for position, item in enumerate(items)}
    valid = [(index[items[i].id], score) for i, score in zip(order, scores) if items[i].id in index]
    return Ranking([row[0] for row in valid], [row[1] for row in valid], effective, reason, metadata)


class WeightedHybrid:
    """score = α × contenu_normalisé + (1 − α) × collaboratif_normalisé."""

    def rank(self, context, limit, parameters):
        requested = parameters.get('dataset', 'demo')
        target = target_user(context, parameters.get('target_user', 'u11'), requested)
        alpha = float(parameters.get('alpha', 0.5))
        k = int(parameters.get('k', 3))
        min_common = int(parameters.get('min_common', 2))
        items, source, content_raw, content_info = _content_scores(context, requested)
        collab_raw, neighbours, _, collab_info = _item_knn_scores(context, requested, target, k, min_common)
        if collab_raw is None:
            collab_raw = {}
        candidate_positions = [i for i, item in enumerate(items) if item.id not in (collab_info.get('rated') or {})]
        if not candidate_positions:
            return Popular().rank(context, limit, parameters)
        content_values = [float(content_raw[i]) for i in candidate_positions]
        content_norm, content_range = _normalize(content_values)
        collab_values = [collab_raw.get(items[i].id) for i in candidate_positions]
        known = [value for value in collab_values if value is not None]
        if not known:
            order = [candidate_positions[i] for i in sorted(range(len(candidate_positions)), key=lambda i: (-content_norm[i], items[candidate_positions[i]].id))][:limit]
            metadata = {
                'dataset': source, 'demo': source == 'demo',
                'fallback': True, 'fallback_reason': 'aucun score collaboratif disponible : le contenu est utilisé seul',
                'alpha': alpha, 'target_user': target,
                'component_ranges': {'content': content_range, 'collaborative': (0.0, 0.0)},
                'missing_policy': 'un score collaboratif absent serait traité comme 0 après normalisation ; ici tout est absent, donc repli contenu',
            }
            return _finish(context, items, order, [float(content_norm[candidate_positions.index(i)]) for i in order], source, 'hybrid_weighted_fallback_content', 'Fusion pondérée : repli explicite sur le contenu', metadata)
        collab_norm, collab_range = _normalize(known)
        collab_map = dict(zip([candidate_positions[i] for i, value in enumerate(collab_values) if value is not None], collab_norm))
        final = []
        components = []
        for position in candidate_positions:
            c_norm = content_norm[candidate_positions.index(position)]
            k_raw = collab_raw.get(items[position].id)
            k_norm = collab_map.get(position, 0.0)
            score = alpha * c_norm + (1 - alpha) * k_norm
            final.append((position, score))
            components.append({
                'item': items[position].id, 'title': items[position].title,
                'content_raw': round(float(content_raw[position]), 4),
                'content_normalized': round(float(c_norm), 4),
                'collaborative_raw': round(float(k_raw), 4) if k_raw is not None else None,
                'collaborative_normalized': round(float(k_norm), 4),
                'missing_collaborative': k_raw is None,
                'final': round(float(score), 4),
            })
        final.sort(key=lambda row: (-row[1], items[row[0]].id))
        top = final[:limit]
        order = [row[0] for row in top]
        metadata = {
            'dataset': source, 'demo': source == 'demo',
            'target_user': target,
            'alpha': alpha, 'k': k, 'min_common': min_common,
            'formula': 'score = α × contenu_normalisé + (1 − α) × collaboratif_normalisé',
            'normalization': 'min-max sur les candidats communs de chaque méthode',
            'missing_policy': 'un score collaboratif absent vaut 0 après normalisation (jamais une note négative)',
            'component_ranges': {'content': content_range, 'collaborative': collab_range},
            'missing_count': sum(1 for value in collab_values if value is None),
            'components': sorted(components, key=lambda row: (-row['final'], row['item']))[:max(limit, 6)],
            'models': {'content': 'TF-IDF + cosinus sur le profil déclaré', 'collaborative': 'Item-KNN ajusté'},
            'content_info': content_info,
            'collaborative_info': {'available': collab_info.get('available'), 'target_user': target},
        }
        reason = f'Fusion pondérée α={alpha:g} : TF-IDF + Item-KNN'
        return _finish(context, items, order, [row[1] for row in top], source, 'hybrid_weighted', reason, metadata)


class SwitchingHybrid:
    """Content branch below the history threshold, collaborative branch above it."""

    def rank(self, context, limit, parameters):
        requested = parameters.get('dataset', 'demo')
        target = target_user(context, parameters.get('target_user', 'u11'), requested)
        threshold = int(parameters.get('switch_threshold', 3))
        k = int(parameters.get('k', 3))
        min_common = int(parameters.get('min_common', 2))
        history = user_history(context, target, requested)
        count = len(history)
        items, source, content_raw, _ = _content_scores(context, requested)
        collab_raw, _, _, collab_info = _item_knn_scores(context, requested, target, k, min_common)
        rated = collab_info.get('rated') or {}
        candidate_positions = [i for i, item in enumerate(items) if item.id not in rated]
        if not candidate_positions:
            return Popular().rank(context, limit, parameters)
        if count >= threshold and collab_raw is not None and any(collab_raw.get(items[i].id) is not None for i in candidate_positions):
            branch = 'collaborative'
            effective = 'hybrid_switch_collaborative'
            scored = []
            for i in candidate_positions:
                value = collab_raw.get(items[i].id)
                if value is not None:
                    scored.append((i, float(value)))
            scored.sort(key=lambda row: (-row[1], items[row[0]].id))
            top = scored[:limit]
            reason = f'Commutation : {count} interactions ≥ seuil {threshold} → branche collaborative Item-KNN'
            components = [{'item': items[i].id, 'title': items[i].title, 'collaborative_raw': round(float(value), 4)} for i, value in top]
        else:
            branch = 'content'
            effective = 'hybrid_switch_content'
            scored = [(i, float(content_raw[i])) for i in candidate_positions]
            scored.sort(key=lambda row: (-row[1], items[row[0]].id))
            top = scored[:limit]
            reason = f'Commutation : {count} interactions < seuil {threshold} → branche contenu TF-IDF'
            components = [{'item': items[i].id, 'title': items[i].title, 'content_raw': round(float(value), 4)} for i, value in top]
        metadata = {
            'dataset': source, 'demo': source == 'demo', 'target_user': target,
            'history_count': count, 'switch_threshold': threshold, 'branch': branch,
            'decision': reason,
            'components': components,
            'reading': 'La branche contenu protège le nouvel apprenant. Dès que l’historique atteint le seuil, le collaboratif prend le relais.',
            'fallback': False,
        }
        order = [row[0] for row in top]
        return _finish(context, items, order, [row[1] for row in top], source, effective, reason, metadata)


class CascadeHybrid:
    """First content retrieves a pool; Item-KNN then reranks it."""

    def rank(self, context, limit, parameters):
        requested = parameters.get('dataset', 'demo')
        target = target_user(context, parameters.get('target_user', 'u11'), requested)
        pool_size = max(limit, int(parameters.get('pool_size', 6)))
        k = int(parameters.get('k', 3))
        min_common = int(parameters.get('min_common', 2))
        items, source, content_raw, _ = _content_scores(context, requested)
        collab_raw, _, _, collab_info = _item_knn_scores(context, requested, target, k, min_common)
        rated = collab_info.get('rated') or {}
        candidate_positions = [i for i, item in enumerate(items) if item.id not in rated]
        if not candidate_positions:
            return Popular().rank(context, limit, parameters)
        first = sorted(candidate_positions, key=lambda i: (-float(content_raw[i]), items[i].id))[:pool_size]
        before = [{'item': items[i].id, 'title': items[i].title, 'content_score': round(float(content_raw[i]), 4)} for i in first]
        if collab_raw is None or not any(collab_raw.get(items[i].id) is not None for i in first):
            reranked = [(i, float(content_raw[i])) for i in first]
            missing = len(first)
            reason = 'Cascade : le contenu sélectionne les candidats ; aucun score collaboratif ne permet le réordonnancement'
            effective = 'hybrid_cascade_content_only'
        else:
            reranked = [(i, float(collab_raw.get(items[i].id) if collab_raw.get(items[i].id) is not None else 0.0)) for i in first]
            reranked.sort(key=lambda row: (-row[1], items[row[0]].id))
            missing = sum(1 for i in first if collab_raw.get(items[i].id) is None)
            reason = 'Cascade : contenu → pool de candidats, puis réordonnancement par Item-KNN'
            effective = 'hybrid_cascade'
        top = reranked[:limit]
        after = [{'item': items[i].id, 'title': items[i].title, 'collaborative_score': round(float(score), 4)} for i, score in reranked]
        metadata = {
            'dataset': source, 'demo': source == 'demo', 'target_user': target,
            'pool_size': pool_size, 'k': k, 'min_common': min_common,
            'first_stage': 'TF-IDF + cosinus (contenu)',
            'second_stage': 'Item-KNN ajusté (collaboratif)',
            'before': before,
            'after': after,
            'missing_collaborative': missing,
            'reading': 'Le classement avant montre le pool contenu ; le classement après montre le réordonnancement collaboratif.',
        }
        order = [row[0] for row in top]
        return _finish(context, items, order, [row[1] for row in top], source, effective, reason, metadata)
