"""Offline comparison with one temporal cut, one population and one candidate set."""

import math
from collections import defaultdict

import numpy as np

from .baselines import deterministic_uniform
from .datasets import DEMO_CUTOFF_DAY, DEMO_ITEMS, demo_temporal_events
from .knn import _item_means, _item_similarities, _mean, _user_neighbours, predict_user_item
from .text_features import lexical_index


def _ndcg(ranked, relevance, k):
    gains = [relevance.get(item, 0.0) for item in ranked[:k]]
    dcg = sum((2 ** gain - 1) / math.log2(position + 2) for position, gain in enumerate(gains))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** gain - 1) / math.log2(position + 2) for position, gain in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def _tfidf_scores(liked, candidates, texts):
    vectorizer, matrix = lexical_index(tuple(texts))
    if vectorizer is None:
        return {item: 0.0 for item in candidates}
    weights = np.zeros(matrix.shape[1])
    index = {item: position for position, item in enumerate(candidates)}
    for item, weight in liked:
        if item in index:
            weights = weights + max(0.1, weight - 3.0) * matrix[index[item]].toarray().ravel()
    norm = np.linalg.norm(weights)
    if norm:
        weights = weights / norm
    scores = matrix @ weights
    return {item: float(scores[index]) for index, item in enumerate(candidates)}


def _eval_user(train, test, items, item_texts, method, k, seed):
    """train/test: item -> value. Return ranked item ids."""
    item_ids = [item['id'] for item in items]
    trained = {item for item in train}
    candidates = [item for item in item_ids if item not in trained]
    relevance = {item: value for item, value in test.items() if value >= 4}
    if method == 'popular':
        counts = defaultdict(int)
        for item, value in train.items():
            counts[item] += 1
        order = sorted(candidates, key=lambda item: (-counts[item], item))
    elif method == 'random':
        order = sorted(candidates, key=lambda item: (-deterministic_uniform(seed, 'eval', item), item))
    elif method == 'tfidf':
        liked = [(item, value) for item, value in train.items() if value >= 4]
        scores = _tfidf_scores(liked, item_ids, item_texts)
        order = sorted(candidates, key=lambda item: (-scores.get(item, 0.0), item))
    elif method in ('user_knn', 'item_knn', 'hybrid'):
        ratings = {'u': dict(train)}
        users = ['u'] + ['v' + str(i) for i in range(1, 6)]
        # A small synthetic neighbourhood makes the demonstration independent
        # from the live population while using the same algorithm code.
        patterns = [
            {'d1': 5, 'd2': 4, 'd3': 4, 'd4': 5, 'd5': 4},
            {'d6': 5, 'd7': 4, 'd8': 5, 'd9': 4},
            {'d3': 5, 'd4': 4, 'd10': 5, 'd5': 4},
            {'d1': 4, 'd2': 4, 'd4': 5, 'd5': 4},
            {'d7': 4, 'd8': 4, 'd9': 4, 'd10': 4},
        ]
        for index, pattern in enumerate(patterns, start=1):
            ratings['v' + str(index)] = {item: value for item, value in pattern.items() if item in item_ids}
        neighbours = _user_neighbours('u', ratings, item_ids, 3, 2, 'pearson')
        if method in ('user_knn', 'hybrid'):
            predictions = {item: predict_user_item('u', item, ratings, neighbours)[0] for item in candidates}
        else:
            item_means = _item_means(ratings, item_ids)
            rated = ratings['u']
            predictions = {}
            for item in candidates:
                selected = _item_similarities(item, list(rated), ratings, users, 3, 2, True)
                active = [row for row in selected if row['item'] in rated]
                denominator = sum(row['similarity'] for row in active)
                predictions[item] = item_means.get(item, 0.0) + (sum(row['similarity'] * (rated[row['item']] - item_means[row['item']]) for row in active) / denominator if denominator else 0.0)
        if method == 'hybrid':
            liked = [(item, value) for item, value in train.items() if value >= 4]
            content = _tfidf_scores(liked, item_ids, item_texts)
            content_values = [content.get(item, 0.0) for item in candidates]
            collab_values = [predictions.get(item, 0.0) for item in candidates]
            def norm(values):
                low, high = min(values), max(values)
                return [(value - low) / (high - low) if high - low > 1e-12 else 0.0 for value in values]
            c_norm, k_norm = norm(content_values), norm(collab_values)
            combined = {item: 0.5 * c_norm[i] + 0.5 * k_norm[i] for i, item in enumerate(candidates)}
            order = sorted(candidates, key=lambda item: (-combined[item], item))
        else:
            order = sorted(candidates, key=lambda item: (-predictions.get(item, 0.0), item))
    else:
        raise ValueError('Méthode d’évaluation inconnue')
    return order[:k], relevance


def evaluate(k=5, seed=42, events=None, items=None, source=None, cutoff=None):
    """Evaluate the same learners and candidates for every method.

    ``events`` is an optional list of live rows with user_id/item_id/value/day.
    By default the synthetic temporal log is used and clearly labelled.
    """
    if events is None:
        events = demo_temporal_events()
        source = 'demo'
        items = [{'id': item.id, 'title': item.title, 'topic': item.topic, 'text': item.text()} for item in DEMO_ITEMS]
        cutoff = DEMO_CUTOFF_DAY
    else:
        source = source or 'live'
        if cutoff is None:
            days = sorted({row['day'] for row in events})
            cutoff = days[int(len(days) * 0.7)] if days else 0
    item_texts = [item['text'] for item in items]
    item_ids = [item['id'] for item in items]
    by_user = defaultdict(list)
    for row in events:
        if row.get('item_id') in item_ids:
            by_user[row['user_id']].append(row)
    users = []
    for user, rows in sorted(by_user.items()):
        train = {row['item_id']: float(row['value']) for row in rows if row['day'] < cutoff}
        test_rows = [row for row in rows if row['day'] >= cutoff]
        test = {row['item_id']: float(row['value']) for row in test_rows}
        relevant = [item for item, value in test.items() if value >= 4]
        if len(train) >= 2 and relevant:
            users.append((user, train, test))
    if len(users) < 3:
        if source == 'live':
            return evaluate(k=k, seed=seed)
        raise ValueError('Pas assez d’utilisateurs avec un historique et une cible pour évaluer')
    methods = ['popular', 'random', 'tfidf', 'user_knn', 'item_knn', 'hybrid']
    metrics = []
    per_user = {}
    for method in methods:
        precision, recall, ndcg = [], [], []
        method_rows = {}
        for user, train, test in users:
            ranked, relevance = _eval_user(train, test, items, item_texts, method, k, seed)
            hits = sum(1 for item in ranked if item in relevance)
            precision.append(hits / k)
            recall.append(hits / max(1, len(relevance)))
            ndcg.append(_ndcg(ranked, relevance, k))
            method_rows[user] = {'ranked': ranked, 'hits': hits, 'precision': round(hits / k, 4), 'recall': round(hits / max(1, len(relevance)), 4), 'ndcg': round(ndcg[-1], 4)}
        per_user[method] = method_rows
        metrics.append({
            'method': method,
            'precision_at_k': round(float(np.mean(precision)), 4),
            'recall_at_k': round(float(np.mean(recall)), 4),
            'ndcg_at_k': round(float(np.mean(ndcg)), 4),
            'evaluated_users': len(users),
        })
    return {
        'source': source,
        'demo': source == 'demo',
        'origin': 'Jeu temporel synthétique DEMO_RATINGS (démonstration)' if source == 'demo' else 'Interactions réelles avant/après la coupure temporelle',
        'k': k,
        'cutoff': cutoff,
        'evaluated_users': len(users),
        'relevance': 'ressource pertinente = note observée ≥ 4 après la coupure',
        'candidate_rule': 'candidats = ressources non consultées avant la coupure ; même population et mêmes candidats pour toutes les méthodes',
        'metrics': metrics,
        'per_user': per_user,
        'notes': 'Résultats de démonstration. Ils ne prouvent pas une supériorité statistique sur un vrai pilote.',
    }
