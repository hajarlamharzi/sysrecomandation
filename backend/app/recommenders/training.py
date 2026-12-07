"""Deterministic training routines for the pedagogical demonstration models."""

import math

import numpy as np
from sklearn.decomposition import TruncatedSVD

from .datasets import DEMO_ITEMS, DEMO_RATINGS, DEMO_USER_IDS


def _indexes(ratings):
    users = sorted(ratings)
    items = sorted({item for row in ratings.values() for item in row})
    return users, items, {u: i for i, u in enumerate(users)}, {item: i for i, item in enumerate(items)}


def _observed(ratings, user_index, item_index):
    return [(user_index[u], item_index[i], float(value)) for u, row in ratings.items() for i, value in row.items()]


def train_explicit_sgd(ratings=None, factors=8, epochs=60, learning_rate=0.01, regularization=0.06, seed=42):
    ratings = ratings or DEMO_RATINGS
    users, items, ui, ii = _indexes(ratings)
    rows = _observed(ratings, ui, ii)
    global_mean = sum(row[2] for row in rows) / len(rows)
    rng = np.random.default_rng(seed)
    user_factors = rng.normal(0, 0.05, (len(users), factors))
    item_factors = rng.normal(0, 0.05, (len(items), factors))
    user_bias = np.zeros(len(users))
    item_bias = np.zeros(len(items))
    for _ in range(epochs):
        for index in rng.permutation(len(rows)):
            u, i, rating = rows[index]
            prediction = global_mean + user_bias[u] + item_bias[i] + float(user_factors[u] @ item_factors[i])
            error = rating - prediction
            user_bias[u] += learning_rate * (error - regularization * user_bias[u])
            item_bias[i] += learning_rate * (error - regularization * item_bias[i])
            old_user = user_factors[u].copy()
            user_factors[u] += learning_rate * (error * item_factors[i] - regularization * user_factors[u])
            item_factors[i] += learning_rate * (error * old_user - regularization * item_factors[i])
    return {
        'kind': 'explicit_sgd',
        'users': users, 'items': items,
        'global_mean': global_mean,
        'user_factors': user_factors.tolist(), 'item_factors': item_factors.tolist(),
        'user_bias': user_bias.tolist(), 'item_bias': item_bias.tolist(),
        'factors': factors, 'epochs': epochs, 'learning_rate': learning_rate,
        'regularization': regularization, 'seed': seed,
        'train_rows': len(rows),
    }


def train_explicit_als(ratings=None, factors=8, epochs=18, regularization=0.15):
    ratings = ratings or DEMO_RATINGS
    users, items, ui, ii = _indexes(ratings)
    global_mean = sum(value for row in ratings.values() for value in row.values()) / sum(len(row) for row in ratings.values())
    rng = np.random.default_rng(2026)
    user_factors = rng.normal(0, 0.05, (len(users), factors))
    item_factors = rng.normal(0, 0.05, (len(items), factors))
    for _ in range(epochs):
        for u, user in enumerate(users):
            observed = [(ii[item], value - global_mean) for item, value in ratings[user].items()]
            if not observed:
                continue
            indices = [row[0] for row in observed]
            values = np.asarray([row[1] for row in observed])
            q = item_factors[indices]
            user_factors[u] = np.linalg.solve(q.T @ q + regularization * np.eye(factors), q.T @ values)
        for i, item in enumerate(items):
            observed = [(ui[user], ratings[user][item] - global_mean) for user in users if item in ratings[user]]
            if not observed:
                continue
            indices = [row[0] for row in observed]
            values = np.asarray([row[1] for row in observed])
            p = user_factors[indices]
            item_factors[i] = np.linalg.solve(p.T @ p + regularization * np.eye(factors), p.T @ values)
    return {
        'kind': 'explicit_als', 'users': users, 'items': items,
        'global_mean': global_mean,
        'user_factors': user_factors.tolist(), 'item_factors': item_factors.tolist(),
        'factors': factors, 'epochs': epochs, 'regularization': regularization,
        'train_rows': sum(len(row) for row in ratings.values()),
    }


def train_implicit_als(ratings=None, factors=8, epochs=15, regularization=0.15, alpha=4.0, threshold=4):
    ratings = ratings or DEMO_RATINGS
    users, items, ui, ii = _indexes(ratings)
    n_users, n_items = len(users), len(items)
    rng = np.random.default_rng(2027)
    user_factors = rng.normal(0, 0.05, (n_users, factors))
    item_factors = rng.normal(0, 0.05, (n_items, factors))
    for _ in range(epochs):
        for u, user in enumerate(users):
            confidence = np.ones(n_items)
            preference = np.zeros(n_items)
            for item, value in ratings[user].items():
                i = ii[item]
                confidence[i] = 1.0 + alpha * float(value)
                preference[i] = 1.0 if value >= threshold else 0.0
            weighted = item_factors * confidence[:, None]
            a = item_factors.T @ weighted + regularization * np.eye(factors)
            b = weighted.T @ preference
            user_factors[u] = np.linalg.solve(a, b)
        for i in range(n_items):
            confidence = np.ones(n_users)
            preference = np.zeros(n_users)
            for u, user in enumerate(users):
                if items[i] in ratings[user]:
                    value = ratings[user][items[i]]
                    confidence[u] = 1.0 + alpha * float(value)
                    preference[u] = 1.0 if value >= threshold else 0.0
            weighted = user_factors * confidence[:, None]
            a = user_factors.T @ weighted + regularization * np.eye(factors)
            b = weighted.T @ preference
            item_factors[i] = np.linalg.solve(a, b)
    return {
        'kind': 'implicit_als', 'users': users, 'items': items,
        'user_factors': user_factors.tolist(), 'item_factors': item_factors.tolist(),
        'factors': factors, 'epochs': epochs, 'regularization': regularization,
        'alpha': alpha, 'threshold': threshold,
        'preference_rule': f'préférence = 1 si note ≥ {threshold}, sinon 0 ; confiance = 1 + α × note observée',
        'train_rows': sum(len(row) for row in ratings.values()),
    }


def train_svd(ratings=None, factors=6, seed=42):
    ratings = ratings or DEMO_RATINGS
    users, items, ui, ii = _indexes(ratings)
    matrix = np.zeros((len(users), len(items)))
    observed = np.zeros((len(users), len(items)), dtype=bool)
    user_mean = np.zeros(len(users))
    global_mean = sum(value for row in ratings.values() for value in row.values()) / sum(len(row) for row in ratings.values())
    for u, user in enumerate(users):
        user_mean[u] = sum(ratings[user].values()) / len(ratings[user])
        for item, value in ratings[user].items():
            matrix[u, ii[item]] = value - user_mean[u]
            observed[u, ii[item]] = True
    svd = TruncatedSVD(n_components=min(factors, min(matrix.shape) - 1), random_state=seed)
    transformed = svd.fit_transform(matrix)
    reconstructed = transformed @ svd.components_
    return {
        'kind': 'truncated_svd', 'users': users, 'items': items,
        'global_mean': global_mean, 'user_mean': user_mean.tolist(),
        'user_factors': transformed.tolist(), 'components': svd.components_.tolist(),
        'reconstructed': reconstructed.tolist(), 'observed': observed.astype(int).tolist(),
        'factors': int(svd.n_components), 'seed': seed,
        'explained_variance': float(svd.explained_variance_ratio_.sum()),
        'train_rows': int(observed.sum()),
        'hypothesis': 'Les notes manquantes sont remplacées par 0 après centrage par la moyenne utilisateur ; ce n’est pas une note négative.',
    }


def train_bpr(ratings=None, factors=8, epochs=80, learning_rate=0.02, regularization=0.02, seed=42, threshold=4):
    ratings = ratings or DEMO_RATINGS
    users, items, ui, ii = _indexes(ratings)
    positives = {(ui[u], ii[i]) for u, row in ratings.items() for i, value in row.items() if value >= threshold}
    rng = np.random.default_rng(seed)
    user_factors = rng.normal(0, 0.05, (len(users), factors))
    item_factors = rng.normal(0, 0.05, (len(items), factors))
    pair_example = None
    for _ in range(epochs):
        for u, i in list(positives):
            positive_items = {item for (user, item) in positives if user == u}
            candidates = [j for j in range(len(items)) if j not in positive_items]
            if not candidates:
                continue
            j = int(rng.choice(candidates))
            difference = user_factors[u] @ (item_factors[i] - item_factors[j])
            sigmoid = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, difference))))
            gradient = 1.0 - sigmoid
            old_user = user_factors[u].copy()
            old_positive = item_factors[i].copy()
            user_factors[u] += learning_rate * (gradient * (item_factors[i] - item_factors[j]) - regularization * user_factors[u])
            item_factors[i] += learning_rate * (gradient * old_user - regularization * item_factors[i])
            item_factors[j] += learning_rate * (-gradient * old_user - regularization * item_factors[j])
            if pair_example is None:
                pair_example = {
                    'user': users[u], 'positive_item': items[i], 'sampled_unobserved_item': items[j],
                    'score_difference_before': round(float(difference), 4),
                    'sigmoid': round(float(sigmoid), 4),
                    'pairwise_loss': round(float(-math.log(max(1e-12, sigmoid))), 4),
                    'positive_rating': float(ratings[users[u]][items[i]]),
                    'note': 'L’item non observé est un candidat négatif échantillonné, pas un avis négatif confirmé.',
                }
    return {
        'kind': 'bpr_mf', 'users': users, 'items': items,
        'user_factors': user_factors.tolist(), 'item_factors': item_factors.tolist(),
        'factors': factors, 'epochs': epochs, 'learning_rate': learning_rate,
        'regularization': regularization, 'seed': seed, 'threshold': threshold,
        'positive_pairs': len(positives), 'pair_example': pair_example,
        'sampling': 'positif = note ≥ seuil ; négatif = item non observé tiré uniformément pour la paire',
    }


def train_warp(ratings=None, factors=8, epochs=80, learning_rate=0.02, regularization=0.02, seed=42, threshold=4, margin=1.0, max_samples=50):
    ratings = ratings or DEMO_RATINGS
    users, items, ui, ii = _indexes(ratings)
    positives = {(ui[u], ii[i]) for u, row in ratings.items() for i, value in row.items() if value >= threshold}
    rng = np.random.default_rng(seed)
    user_factors = rng.normal(0, 0.05, (len(users), factors))
    item_factors = rng.normal(0, 0.05, (len(items), factors))
    example = None
    for _ in range(epochs):
        for u, i in list(positives):
            positive_items = {item for (user, item) in positives if user == u}
            candidates = [j for j in range(len(items)) if j not in positive_items]
            if not candidates:
                continue
            violations = 0
            chosen = None
            for _ in range(max_samples):
                j = int(rng.choice(candidates))
                sample_margin = margin - (user_factors[u] @ item_factors[i] - user_factors[u] @ item_factors[j])
                violations += 1
                if sample_margin > 0:
                    chosen = j
                    break
            if chosen is None:
                continue
            weight = math.log(max(1.0, (len(items) - 1) / max(1, violations)))
            margin_before = margin - (user_factors[u] @ item_factors[i] - user_factors[u] @ item_factors[chosen])
            gradient = min(1.0, margin_before) * weight
            old_user = user_factors[u].copy()
            user_factors[u] += learning_rate * (gradient * (item_factors[i] - item_factors[chosen]) - regularization * user_factors[u])
            item_factors[i] += learning_rate * (gradient * old_user - regularization * item_factors[i])
            item_factors[chosen] += learning_rate * (-gradient * old_user - regularization * item_factors[chosen])
            if example is None:
                example = {
                    'user': users[u], 'positive_item': items[i], 'violating_negative_item': items[chosen],
                    'margin_target': margin, 'margin_before': round(float(margin_before), 4),
                    'sampled_negatives_until_violation': violations,
                    'rank_weight': round(float(weight), 4),
                    'note': 'WARP rééchantillonne jusqu’à trouver une violation de marge ; le rang du négatif pondère la mise à jour.',
                }
    return {
        'kind': 'warp', 'users': users, 'items': items,
        'user_factors': user_factors.tolist(), 'item_factors': item_factors.tolist(),
        'factors': factors, 'epochs': epochs, 'learning_rate': learning_rate,
        'regularization': regularization, 'seed': seed, 'threshold': threshold,
        'margin': margin, 'positive_pairs': len(positives), 'margin_example': example,
        'sampling': 'négatifs non observés rééchantillonnés jusqu’à violer la marge ; absence d’interaction ≠ avis négatif confirmé',
    }
