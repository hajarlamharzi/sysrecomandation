"""Chapter 6 — Learning to Rank with BPR-MF, WARP and LambdaMART.

BPR and WARP are trained by :mod:`training`. LambdaMART uses a real LightGBM
``lambdarank`` booster. The candidate groups, the features and the label rule
are stored with the model so the demonstration stays reproducible.
"""

import importlib.util
import math

import numpy as np

from .datasets import DEMO_ITEMS, DEMO_RATINGS, DEMO_USER_IDS
from .knn import _user_neighbours, predict_user_item
from .text_features import lexical_index

FEATURE_NAMES = ('content_score', 'collaborative_knn', 'popularity', 'item_mean', 'user_mean')


def lightgbm_available():
    return importlib.util.find_spec('lightgbm') is not None


def _content_profile(user, ratings, matrix, item_ids, exclude=None):
    liked = [(item, value) for item, value in ratings.get(user, {}).items() if value >= 4 and item != exclude]
    if not liked:
        return np.zeros(matrix.shape[1])
    rows = []
    weights = []
    index = {item: i for i, item in enumerate(item_ids)}
    for item, value in liked:
        if item in index:
            rows.append(matrix[index[item]].toarray().ravel())
            weights.append(max(0.1, value - 3.0))
    if not rows:
        return np.zeros(matrix.shape[1])
    profile = np.average(np.asarray(rows), axis=0, weights=np.asarray(weights))
    norm = np.linalg.norm(profile)
    return profile / norm if norm else profile


def _collaborative_score(user, item, ratings, item_ids, k=3, min_common=2):
    # Leave the evaluated item out of the target user's row to avoid leakage.
    masked = {u: dict(row) for u, row in ratings.items()}
    masked[user].pop(item, None)
    neighbours = _user_neighbours(user, masked, item_ids, k, min_common, 'pearson')
    score, _ = predict_user_item(user, item, masked, neighbours)
    return score


def _feature_rows(ratings=None):
    ratings = ratings or DEMO_RATINGS
    item_ids = [item.id for item in DEMO_ITEMS]
    texts = [item.text() for item in DEMO_ITEMS]
    _, matrix = lexical_index(tuple(texts))
    if matrix is None:
        raise ValueError('Vocabulaire TF-IDF vide pour le jeu de démonstration')
    item_popularity = {item: sum(1 for user in ratings if item in ratings[user]) / len(ratings) for item in item_ids}
    item_mean = {}
    for item in item_ids:
        values = [ratings[user][item] for user in ratings if item in ratings[user]]
        item_mean[item] = sum(values) / len(values) if values else 0.0
    rows, labels, groups, group_info = [], [], [], []
    for user in DEMO_USER_IDS:
        observed = [item for item in item_ids if item in ratings.get(user, {})]
        if not observed:
            continue
        group_rows = []
        for item in observed:
            profile = _content_profile(user, ratings, matrix, item_ids, exclude=item)
            content = float((matrix[item_ids.index(item)] @ profile).item())
            collaborative = _collaborative_score(user, item, ratings, item_ids)
            popularity = item_popularity[item]
            mean = item_mean[item]
            user_mean = sum(ratings[user].values()) / len(ratings[user])
            group_rows.append([content, collaborative, popularity, mean, user_mean])
            labels.append(int(ratings[user][item]))
            rows.append([content, collaborative, popularity, mean, user_mean])
        groups.append(len(group_rows))
        group_info.append({'user': user, 'candidates': observed, 'group_size': len(group_rows),
                           'labels': [int(ratings[user][item]) for item in observed]})
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int), groups, group_info, item_ids


def train_lambdamart(ratings=None, seed=42, rounds=45):
    if not lightgbm_available():
        raise RuntimeError('LightGBM n’est pas installé : installer lightgbm et relancer la préparation')
    import lightgbm as lgb

    X, y, groups, group_info, item_ids = _feature_rows(ratings)
    if len(groups) < 2 or len(y) < 10:
        raise ValueError('Pas assez de groupes pour entraîner LambdaMART')
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [5],
        'boosting_type': 'gbdt',
        'num_leaves': 5,
        'min_data_in_leaf': 2,
        'learning_rate': 0.12,
        'feature_fraction': 1.0,
        'bagging_fraction': 1.0,
        'lambda_l2': 0.1,
        'label_gain': [0, 1, 3, 7, 15, 31],
        'seed': seed,
        'deterministic': True,
        'force_col_wise': True,
        'verbose': -1,
    }
    dataset = lgb.Dataset(X, label=y, group=groups, feature_name=list(FEATURE_NAMES), free_raw_data=False)
    booster = lgb.train(params, dataset, num_boost_round=rounds)
    importance = booster.feature_importance(importance_type='gain').tolist()
    return {
        'kind': 'lambdamart',
        'engine': 'LightGBM lambdarank',
        'lightgbm_version': getattr(lgb, '__version__', 'unknown'),
        'feature_names': list(FEATURE_NAMES),
        'feature_importance_gain': {name: round(float(value), 4) for name, value in zip(FEATURE_NAMES, importance)},
        'params': {key: value for key, value in params.items() if key not in ('verbose',)},
        'rounds': rounds,
        'seed': seed,
        'groups': group_info,
        'group_sizes': groups,
        'labels': y.tolist(),
        'label_rule': 'pertinence = note observée de 1 à 5 ; les ressources non observées sont exclues de l’entraînement, pas étiquetées négatives',
        'candidate_rule': 'un groupe = un apprenant, candidats = ressources qu’il a réellement notées pendant l’apprentissage',
        'model_text': booster.model_to_string(),
    }


def load_booster(model_text):
    if not lightgbm_available():
        raise RuntimeError('LightGBM n’est pas installé')
    import lightgbm as lgb
    return lgb.Booster(model_str=model_text)


def predict_feature_rows(user, item_ids, ratings=None):
    ratings = ratings or DEMO_RATINGS
    texts = [item.text() for item in DEMO_ITEMS]
    _, matrix = lexical_index(tuple(texts))
    item_popularity = {item: sum(1 for u in ratings if item in ratings[u]) / len(ratings) for item in item_ids}
    item_mean = {}
    for item in item_ids:
        values = [ratings[u][item] for u in ratings if item in ratings[u]]
        item_mean[item] = sum(values) / len(values) if values else 0.0
    profile = _content_profile(user, ratings, matrix, item_ids)
    user_mean = sum(ratings[user].values()) / len(ratings[user]) if ratings.get(user) else 0.0
    seen = set(ratings.get(user, {}))
    candidates = [item for item in item_ids if item not in seen]
    rows, details = [], []
    for item in candidates:
        content = float((matrix[item_ids.index(item)] @ profile).item())
        collaborative = _collaborative_score(user, item, ratings, item_ids)
        row = [content, collaborative, item_popularity[item], item_mean[item], user_mean]
        rows.append(row)
        details.append({'item': item, 'features': {name: round(float(value), 4) for name, value in zip(FEATURE_NAMES, row)}})
    return np.asarray(rows, dtype=float), candidates, details


def predict_lambdamart(user, item_ids, booster, ratings=None):
    X, candidates, details = predict_feature_rows(user, item_ids, ratings)
    scores = booster.predict(X) if len(X) else np.asarray([])
    pairs = sorted(zip(candidates, [float(value) for value in scores]), key=lambda row: (-row[1], row[0]))
    by_item = dict(pairs)
    for row in details:
        row['predicted_score'] = round(float(by_item.get(row['item'], 0.0)), 4)
    return pairs, details
