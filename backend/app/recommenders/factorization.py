"""Chapter 5 and 6 — matrix factorisation and pairwise learned models."""

import numpy as np

from .base import Ranking
from .datasets import DEMO_ITEMS, DEMO_RATINGS
from .ltr import FEATURE_NAMES, predict_lambdamart
from .model_store import load, status


def _dot(a, b):
    return float(np.dot(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))


class TrainedRecommender:
    kind = None

    def score(self, model, user, item):
        raise NotImplementedError

    def explanation(self, model, user, item):
        return {}

    def rank(self, context, limit, parameters):
        target = parameters.get('target_user', 'u11')
        model = load(self.kind)
        users = model['users']
        items = model['items']
        if target not in users:
            raise ValueError(f'Utilisateur de démonstration inconnu : {target}')
        user_index = users.index(target)
        seen = set(DEMO_RATINGS.get(target, {}))
        candidates = [(index, item) for index, item in enumerate(items) if item not in seen]
        scored = []
        for index, item in candidates:
            scored.append((item, float(self.score(model, user_index, index))))
        scored.sort(key=lambda row: (-row[1], row[0]))
        top = scored[:limit]
        item_map = {item.id: item for item in DEMO_ITEMS}
        custom = [item_map[item].public() for item, _ in top]
        metadata = {
            'dataset': 'demo',
            'demo': True,
            'dataset_origin': 'DEMO_RATINGS — notes synthétiques écrites pour la démonstration',
            'target_user': target,
            'target_ratings': {item: value for item, value in sorted(DEMO_RATINGS[target].items())},
            'seen_excluded': sorted(seen),
            'factors': model.get('factors'),
            'model_state': status(self.kind),
            'example': {
                'target_user': target,
                'item': top[0][0] if top else None,
                'prediction': round(float(top[0][1]), 4) if top else None,
                'details': self.explanation(model, user_index, items.index(top[0][0])) if top else {},
            },
        }
        return Ranking(
            list(range(len(custom))), [score for _, score in top], self.kind,
            f'Modèle entraîné sur le jeu de démonstration — {self.kind}',
            metadata, items=custom,
        )


class MFExplicitSGD(TrainedRecommender):
    kind = 'mf_sgd'

    def score(self, model, user, item):
        return model['global_mean'] + model['user_bias'][user] + model['item_bias'][item] + _dot(model['user_factors'][user], model['item_factors'][item])

    def explanation(self, model, user, item):
        return {
            'formula': 'r̂(u,i) = μ + b_u + b_i + p_u · q_i',
            'global_mean': round(float(model['global_mean']), 4),
            'user_bias': round(float(model['user_bias'][user]), 4),
            'item_bias': round(float(model['item_bias'][item]), 4),
            'factor_dot_product': round(_dot(model['user_factors'][user], model['item_factors'][item]), 4),
            'training': {'epochs': model['epochs'], 'learning_rate': model['learning_rate'], 'regularization': model['regularization'], 'seed': model['seed'], 'observed_ratings': model['train_rows']},
        }


class MFExplicitALS(TrainedRecommender):
    kind = 'mf_als'

    def score(self, model, user, item):
        return model['global_mean'] + _dot(model['user_factors'][user], model['item_factors'][item])

    def explanation(self, model, user, item):
        return {
            'formula': 'r̂(u,i) = μ + p_u · q_i, facteurs résolus alternativement par moindres carrés',
            'global_mean': round(float(model['global_mean']), 4),
            'factor_dot_product': round(_dot(model['user_factors'][user], model['item_factors'][item]), 4),
            'training': {'epochs': model['epochs'], 'regularization': model['regularization'], 'observed_ratings': model['train_rows']},
        }


class ALSImplicit(TrainedRecommender):
    kind = 'als_implicit'

    def score(self, model, user, item):
        return _dot(model['user_factors'][user], model['item_factors'][item])

    def explanation(self, model, user, item):
        return {
            'formula': 'préférence estimée = p_u · q_i ; confiance = 1 + α × note observée',
            'preference_rule': model.get('preference_rule'),
            'alpha': model.get('alpha'),
            'factor_dot_product': round(_dot(model['user_factors'][user], model['item_factors'][item]), 4),
            'confidence_note': 'Une note observée augmente la confiance ; une case vide a une confiance de 1 et une préférence 0, ce qui ne signifie pas « avis négatif ».',
        }


class TruncatedSVDRecommender(TrainedRecommender):
    kind = 'svd_truncated'

    def score(self, model, user, item):
        return model['user_mean'][user] + float(model['reconstructed'][user][item])

    def explanation(self, model, user, item):
        return {
            'formula': 'r̂(u,i) = μ_u + (U Σ Vᵀ)[u,i] après remplacement des notes manquantes par 0',
            'user_mean': round(float(model['user_mean'][user]), 4),
            'reconstructed_component': round(float(model['reconstructed'][user][item]), 4),
            'explained_variance': round(float(model['explained_variance']), 4),
            'hypothesis': model.get('hypothesis'),
            'training': {'components': model['factors'], 'seed': model['seed']},
        }


class BPRMF(TrainedRecommender):
    kind = 'bpr_mf'

    def score(self, model, user, item):
        return _dot(model['user_factors'][user], model['item_factors'][item])

    def explanation(self, model, user, item):
        return {
            'formula': 'score(u,i) = p_u · q_i ; perte = −ln σ(p_u · q_i − p_u · q_j)',
            'factor_dot_product': round(_dot(model['user_factors'][user], model['item_factors'][item]), 4),
            'pair_example': model.get('pair_example'),
            'sampling': model.get('sampling'),
            'training': {'epochs': model['epochs'], 'learning_rate': model['learning_rate'], 'regularization': model['regularization'], 'seed': model['seed'], 'positive_pairs': model['positive_pairs']},
        }


class WARPMF(TrainedRecommender):
    kind = 'warp'

    def score(self, model, user, item):
        return _dot(model['user_factors'][user], model['item_factors'][item])

    def explanation(self, model, user, item):
        return {
            'formula': 'score(u,i) = p_u · q_i ; marge violée si 1 − (s_ui − s_uj) > 0',
            'factor_dot_product': round(_dot(model['user_factors'][user], model['item_factors'][item]), 4),
            'margin_example': model.get('margin_example'),
            'sampling': model.get('sampling'),
            'training': {'epochs': model['epochs'], 'learning_rate': model['learning_rate'], 'regularization': model['regularization'], 'seed': model['seed'], 'margin': model['margin']},
        }


class LambdaMARTRecommender:
    kind = 'lambdamart'

    def rank(self, context, limit, parameters):
        target = parameters.get('target_user', 'u11')
        model = load(self.kind)
        item_ids = [item.id for item in DEMO_ITEMS]
        pairs, details = predict_lambdamart(target, item_ids, model['booster'])
        top = pairs[:limit]
        item_map = {item.id: item for item in DEMO_ITEMS}
        custom = [item_map[item].public() for item, _ in top]
        top_items = {item for item, _ in top}
        rows = [row for row in details if row['item'] in top_items]
        metadata = {
            'dataset': 'demo',
            'demo': True,
            'dataset_origin': 'DEMO_RATINGS et DEMO_ITEMS — jeu synthétique de démonstration',
            'target_user': target,
            'engine': model.get('engine'),
            'lightgbm_version': model.get('lightgbm_version'),
            'feature_names': model.get('feature_names', list(FEATURE_NAMES)),
            'feature_importance_gain': model.get('feature_importance_gain'),
            'label_rule': model.get('label_rule'),
            'candidate_rule': model.get('candidate_rule'),
            'group_sizes': model.get('group_sizes'),
            'groups': model.get('groups'),
            'params': model.get('params'),
            'feature_rows': rows,
            'model_state': status(self.kind),
            'example': {
                'target_user': target,
                'item': top[0][0] if top else None,
                'features': rows[0] if rows else None,
                'prediction': round(float(top[0][1]), 4) if top else None,
                'reading': 'Chaque groupe contient les candidats d’un apprenant. Les variables combinent contenu, voisinage collaboratif, popularité et moyennes.',
            },
        }
        return Ranking(list(range(len(custom))), [float(score) for _, score in top], self.kind,
                       'LambdaMART LightGBM — réordonnancement de candidats par apprenant', metadata, items=custom)
