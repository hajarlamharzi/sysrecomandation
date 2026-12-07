"""Chapter 4 — neighbourhood collaborative filtering (User-KNN and Item-KNN)."""

import math

from .base import Ranking
from .popular import Popular
from .sources import candidates as candidate_items, rating_matrix, target_user


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _cosine(left, right):
    numerator = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return numerator / norm if norm else 0.0


def _user_means(ratings):
    return {user: _mean(row.values()) for user, row in ratings.items()}


def _item_means(ratings, item_ids):
    means = {}
    for item in item_ids:
        values = [row[item] for row in ratings.values() if item in row]
        means[item] = _mean(values)
    return means


def _user_neighbours(target, ratings, item_ids, k, min_common, similarity):
    if target not in ratings:
        return []
    target_row = ratings[target]
    means = _user_means(ratings)
    neighbours = []
    for user, row in ratings.items():
        if user == target:
            continue
        common = [item for item in item_ids if item in target_row and item in row]
        if len(common) < min_common:
            continue
        if similarity == 'pearson':
            left = [target_row[item] - means[target] for item in common]
            right = [row[item] - means[user] for item in common]
        else:
            left = [target_row[item] for item in common]
            right = [row[item] for item in common]
        value = _cosine(left, right)
        neighbours.append({'user': user, 'similarity': value, 'common': len(common), 'mean': means[user]})
    neighbours.sort(key=lambda row: (-row['similarity'], row['user']))
    return [row for row in neighbours if row['similarity'] > 0][:k]


def predict_user_item(target, item, ratings, neighbours):
    target_mean = _mean(ratings.get(target, {}).values())
    active = [row for row in neighbours if item in ratings[row['user']]]
    denominator = sum(row['similarity'] for row in active)
    if not active or denominator <= 0:
        return target_mean, []
    contributions = []
    for row in active:
        delta = ratings[row['user']][item] - row['mean']
        contribution = row['similarity'] * delta / denominator
        contributions.append({
            'neighbour': row['user'],
            'similarity': round(row['similarity'], 4),
            'rating': round(float(ratings[row['user']][item]), 4),
            'neighbour_mean': round(row['mean'], 4),
            'contribution': round(float(contribution), 4),
        })
    return target_mean + sum(row['contribution'] for row in contributions), contributions


def _item_similarities(target_item, candidate_items, ratings, users, k, min_common, center):
    user_means = _user_means(ratings)
    target_values = {user: ratings[user][target_item] for user in users if target_item in ratings.get(user, {})}
    result = []
    for item in candidate_items:
        if item == target_item:
            continue
        common = [user for user in users if target_item in ratings.get(user, {}) and item in ratings.get(user, {})]
        if len(common) < min_common:
            continue
        if center:
            left = [ratings[user][target_item] - user_means[user] for user in common]
            right = [ratings[user][item] - user_means[user] for user in common]
        else:
            left = [ratings[user][target_item] for user in common]
            right = [ratings[user][item] for user in common]
        value = _cosine(left, right)
        if value > 0:
            result.append({'item': item, 'similarity': value, 'common': len(common)})
    result.sort(key=lambda row: (-row['similarity'], row['item']))
    return result[:k]


def _fallback(context, limit, parameters, reason, metadata):
    ranking = Popular().rank(context, limit, parameters)
    ranking.reason = reason + ' : repli explicite sur la popularité'
    ranking.metadata = {**metadata, 'fallback': True, 'fallback_reason': reason}
    return ranking


class UserKNN:
    """Explicit user-based KNN with centring and a minimum common support."""

    def rank(self, context, limit, parameters):
        requested = parameters.get('dataset', 'demo')
        k = int(parameters.get('k', 3))
        min_common = int(parameters.get('min_common', 2))
        similarity = parameters.get('similarity', 'pearson')
        target = target_user(context, parameters.get('target_user', 'u11'), requested)
        users, item_ids, ratings, source = rating_matrix(context, requested)
        if target not in ratings or len(ratings[target]) < 1:
            return _fallback(context, limit, parameters, f'Utilisateur {target} absent de la matrice ou sans note', {
                'dataset': source, 'target_user': target, 'users': len(users), 'items': len(item_ids),
            })
        neighbours = _user_neighbours(target, ratings, item_ids, k, min_common, similarity)
        if not neighbours:
            return _fallback(context, limit, parameters, f'Moins de {min_common} observations communes ou aucune similarité positive', {
                'dataset': source, 'target_user': target, 'users': len(users), 'items': len(item_ids),
            })
        unrated = [item for item in item_ids if item not in ratings[target]]
        if not unrated:
            return _fallback(context, limit, parameters, 'Aucune ressource non notée à recommander', {
                'dataset': source, 'target_user': target, 'users': len(users), 'items': len(item_ids),
            })
        predictions = []
        for item in unrated:
            score, _ = predict_user_item(target, item, ratings, neighbours)
            predictions.append((item, float(score)))
        predictions.sort(key=lambda row: (-row[1], row[0]))
        top = predictions[:limit]
        best_item = top[0][0]
        best_score, contributions = predict_user_item(target, best_item, ratings, neighbours)
        metadata = {
            'dataset': source,
            'demo': source == 'demo',
            'target_user': target,
            'similarity': similarity,
            'k': k,
            'min_common': min_common,
            'users': len(users),
            'items': len(item_ids),
            'target_ratings': {item: value for item, value in sorted(ratings[target].items())},
            'neighbours': neighbours,
            'predictions': {item: round(score, 4) for item, score in top},
            'example': {
                'target_user': target,
                'item': best_item,
                'user_mean': round(_mean(ratings[target].values()), 4),
                'formula': 'r̂(u,i) = μ_u + Σ s(u,v)(r(v,i) − μ_v) / Σ s(u,v)',
                'neighbours': contributions,
                'prediction': round(float(best_score), 4),
            },
            'exclusion': 'Les ressources déjà notées par l’utilisateur cible sont exclues des candidats.',
        }
        item_index = {id_: index for index, id_ in enumerate(context.ids)}
        if source == 'demo':
            item_map = {item.id: item for item in candidate_items(context, requested)[0]}
            custom = [item_map[item].public() for item, _ in top]
            return Ranking(list(range(len(custom))), [score for _, score in top], 'user_knn', f'User-KNN (k={k}, minimum {min_common} communs)', metadata, items=custom)
        indices = [item_index[item] for item, _ in top if item in item_index]
        return Ranking(indices, [score for item, score in top if item in item_index], 'user_knn', f'User-KNN (k={k}, minimum {min_common} communs)', metadata)


class ItemKNN:
    """Item-based KNN with adjusted cosine and item-mean baseline."""

    def rank(self, context, limit, parameters):
        requested = parameters.get('dataset', 'demo')
        k = int(parameters.get('k', 3))
        min_common = int(parameters.get('min_common', 2))
        similarity = parameters.get('similarity', 'pearson')
        target = target_user(context, parameters.get('target_user', 'u11'), requested)
        users, item_ids, ratings, source = rating_matrix(context, requested)
        if target not in ratings or len(ratings[target]) < 1:
            return _fallback(context, limit, parameters, f'Utilisateur {target} absent de la matrice ou sans note', {
                'dataset': source, 'target_user': target, 'users': len(users), 'items': len(item_ids),
            })
        rated = ratings[target]
        unrated = [item for item in item_ids if item not in rated]
        if not unrated:
            return _fallback(context, limit, parameters, 'Aucune ressource non notée à recommander', {
                'dataset': source, 'target_user': target, 'users': len(users), 'items': len(item_ids),
            })
        item_means = _item_means(ratings, item_ids)
        predictions = []
        selected_neighbours = {}
        for item in unrated:
            neighbours = _item_similarities(item, [other for other in item_ids if other in rated], ratings, users, k, min_common, similarity == 'pearson')
            selected_neighbours[item] = neighbours
            baseline = item_means.get(item, 0.0)
            active = [row for row in neighbours if row['item'] in rated]
            denominator = sum(row['similarity'] for row in active)
            if active and denominator > 0:
                score = baseline + sum(row['similarity'] * (rated[row['item']] - item_means[row['item']]) for row in active) / denominator
            else:
                score = baseline
            predictions.append((item, float(score)))
        if not any(selected_neighbours.values()):
            return _fallback(context, limit, parameters, f'Aucune ressource voisine avec au moins {min_common} utilisateurs communs', {
                'dataset': source, 'target_user': target, 'users': len(users), 'items': len(item_ids),
            })
        predictions.sort(key=lambda row: (-row[1], row[0]))
        top = predictions[:limit]
        best_item = top[0][0]
        neighbours = selected_neighbours[best_item]
        active = [row for row in neighbours if row['item'] in rated]
        denominator = sum(row['similarity'] for row in active)
        contributions = []
        for row in active:
            contribution = row['similarity'] * (rated[row['item']] - item_means[row['item']]) / denominator if denominator else 0
            contributions.append({
                'neighbour_item': row['item'],
                'similarity': round(row['similarity'], 4),
                'common_users': row['common'],
                'rating_given': round(float(rated[row['item']]), 4),
                'neighbour_item_mean': round(item_means[row['item']], 4),
                'contribution': round(float(contribution), 4),
            })
        metadata = {
            'dataset': source,
            'demo': source == 'demo',
            'target_user': target,
            'similarity': 'adjusted_cosine' if similarity == 'pearson' else 'cosine',
            'k': k,
            'min_common': min_common,
            'users': len(users),
            'items': len(item_ids),
            'target_ratings': {item: value for item, value in sorted(rated.items())},
            'predictions': {item: round(score, 4) for item, score in top},
            'example': {
                'target_user': target,
                'item': best_item,
                'item_mean': round(item_means.get(best_item, 0.0), 4),
                'formula': 'r̂(u,i) = μ_i + Σ s(i,j)(r(u,j) − μ_j) / Σ s(i,j)',
                'neighbours': contributions,
                'prediction': round(float(top[0][1]), 4),
            },
            'exclusion': 'Les ressources déjà notées par l’utilisateur cible sont exclues des candidats.',
        }
        item_index = {id_: index for index, id_ in enumerate(context.ids)}
        if source == 'demo':
            item_map = {item.id: item for item in candidate_items(context, requested)[0]}
            custom = [item_map[item].public() for item, _ in top]
            return Ranking(list(range(len(custom))), [score for _, score in top], 'item_knn', f'Item-KNN (k={k}, minimum {min_common} communs)', metadata, items=custom)
        indices = [item_index[item] for item, _ in top if item in item_index]
        return Ranking(indices, [score for item, score in top if item in item_index], 'item_knn', f'Item-KNN (k={k}, minimum {min_common} communs)', metadata)
