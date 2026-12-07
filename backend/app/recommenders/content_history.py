"""Chapter 3 — a content profile built from liked resources."""

import numpy as np

from .base import Ranking
from .popular import Popular
from .sources import candidates, target_user, user_history
from .text_features import lexical_index


def _top(items, scores, limit, score_by_id):
    order = sorted(range(len(items)), key=lambda i: (-float(scores[i]), items[i].id))[:limit]
    return order, [float(scores[i]) for i in order], [
        {'id': items[i].id, 'title': items[i].title, 'score': round(float(scores[i]), 4)}
        for i in order
    ]


class ContentHistoryProfile:
    """Weighted average of TF-IDF vectors of resources the learner liked.

    It is deliberately compared with the declared-interests profile so the
    defence can show the difference between "what I say" and "what I did".
    """

    def rank(self, context, limit, parameters):
        requested = parameters.get('dataset', 'demo')
        target = target_user(context, parameters.get('target_user', 'u11'), requested)
        min_history = int(parameters.get('min_history', 2))
        weighting = parameters.get('weighting', 'rating')
        items, texts, _, source = candidates(context, requested)
        vectorizer, matrix = lexical_index(tuple(texts))
        if vectorizer is None:
            ranking = Popular().rank(context, limit, parameters)
            ranking.reason = 'Vocabulaire vide : repli explicite sur la popularité'
            ranking.metadata = {'fallback': True, 'fallback_reason': 'aucun mot exploitable'}
            return ranking

        history = user_history(context, target, requested)
        liked = [(item, value, kind) for item, value, kind in history if value >= 4]
        declared_scores = np.zeros(len(items))
        if context.profile.strip():
            declared_scores = (matrix @ vectorizer.transform([context.profile]).T).toarray().ravel()

        fallback = False
        reason = 'Profil construit à partir des ressources déjà appréciées'
        profile = None
        weights = []
        if len(liked) < min_history:
            fallback = True
            reason = f'Historique insuffisant ({len(liked)} ressource(s) appréciée(s), minimum {min_history}) : repli explicite sur le profil déclaré'
            if context.profile.strip() and float(np.max(declared_scores, initial=0)) > 0:
                scores = declared_scores
                effective = 'content_history_fallback_declared'
            else:
                ranking = Popular().rank(context, limit, parameters)
                ranking.reason = 'Aucun historique utilisable et profil déclaré vide : repli sur la popularité'
                ranking.metadata = {
                    'fallback': True,
                    'fallback_reason': 'ni historique apprécié, ni intérêts déclarés exploitables',
                    'target_user': target,
                    'dataset': source,
                }
                return ranking
        else:
            rows = []
            ids = {item.id: index for index, item in enumerate(items)}
            for item, value, kind in liked:
                if item not in ids:
                    continue
                weight = 1.0 if weighting == 'uniform' else max(0.1, (value - 3.0))
                rows.append((ids[item], weight, item, value, kind))
            if not rows:
                fallback = True
                scores = declared_scores
                effective = 'content_history_fallback_declared'
                reason = 'Ressources appréciées absentes du catalogue courant : repli sur le profil déclaré'
            else:
                weights = [row[1] for row in rows]
                profile = np.zeros(matrix.shape[1])
                for index, weight, _, _, _ in rows:
                    profile = profile + weight * matrix[index].toarray().ravel()
                profile = profile / max(1e-12, float(np.sum(weights)))
                norm = float(np.linalg.norm(profile))
                if norm > 0:
                    profile = profile / norm
                scores = matrix @ profile
                effective = 'content_history'

        order, ranked_scores, history_top = _top(items, scores, limit, None)
        declared_order = sorted(range(len(items)), key=lambda i: (-float(declared_scores[i]), items[i].id))[:limit]
        declared_top = [
            {'id': items[i].id, 'title': items[i].title, 'score': round(float(declared_scores[i]), 4)}
            for i in declared_order
        ]
        history_rows = []
        ids = {item.id: index for index, item in enumerate(items)}
        for item, value, kind in liked:
            history_rows.append({
                'id': item,
                'title': items[ids[item]].title if item in ids else item,
                'value': round(float(value), 4),
                'weight': round(1.0 if weighting == 'uniform' else max(0.1, value - 3.0), 4),
                'kind': kind,
            })
        metadata = {
            'dataset': source,
            'demo': source == 'demo',
            'target_user': target,
            'fallback': fallback,
            'fallback_reason': reason if fallback else None,
            'reason': reason,
            'weighting': weighting,
            'min_history': min_history,
            'history': history_rows,
            'history_count': len(liked),
            'profile_weights': [round(float(weight), 4) for weight in weights],
            'history_top': history_top,
            'declared_top': declared_top,
            'comparison': 'Le profil historique est la moyenne pondérée des vecteurs des ressources appréciées. Le profil déclaré est le texte des intérêts. Les deux classements sont affichés pour comparaison.',
        }
        if source == 'demo':
            custom_items = [items[i].public() for i in order]
            return Ranking(list(range(len(custom_items))), ranked_scores, effective, reason, metadata, items=custom_items)
        return Ranking(order, ranked_scores, effective, reason, metadata)
