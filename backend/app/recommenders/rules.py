"""Chapter/family: Filtres et règles.

Simple, explainable rule-based recommenders. They do not learn parameters;
they apply explicit pedagogical/business rules on the live catalogue.
"""

import re

from .base import Ranking
from .popular import Popular
from .sources import user_history, target_user


def _tokens(text):
    return {token for token in re.findall(r'\w+', (text or '').lower(), flags=re.UNICODE) if len(token) > 2}


class RuleBasedProfile:
    """Score resources by explicit matches between profile and metadata.

    Rules (each contributes to an auditable score):
    - +2 when a declared interest token matches the resource topic
    - +1 per declared interest token matched in tags/title/description
    - tie-break by popularity then id
    """

    def rank(self, context, limit, parameters):
        profile = _tokens(context.profile)
        if not profile:
            ranking = Popular().rank(context, limit, parameters)
            ranking.reason = 'Profil vide : aucune règle de correspondance applicable, repli sur la popularité'
            ranking.metadata = {'fallback': True, 'fallback_reason': 'profil vide', 'rules': []}
            return ranking

        details = []
        scored = []
        for index, id_ in enumerate(context.ids):
            meta = context.resource_meta[index] if index < len(context.resource_meta) else {}
            topic_tokens = _tokens(meta.get('topic', ''))
            tag_tokens = _tokens(' '.join(meta.get('tags') or ()))
            text_tokens = _tokens(context.documents[index] if index < len(context.documents) else '')
            matched_topic = sorted(profile & topic_tokens)
            matched_tags = sorted(profile & (tag_tokens - topic_tokens))
            matched_text = sorted(profile & (text_tokens - topic_tokens - tag_tokens))
            score = 2 * len(matched_topic) + 1 * len(matched_tags) + 1 * len(matched_text)
            matched_rules = []
            if matched_topic:
                matched_rules.append({'rule': 'interest_matches_topic', 'weight': 2, 'matches': matched_topic})
            if matched_tags:
                matched_rules.append({'rule': 'interest_matches_tags', 'weight': 1, 'matches': matched_tags})
            if matched_text:
                matched_rules.append({'rule': 'interest_matches_text', 'weight': 1, 'matches': matched_text})
            details.append({'id': id_, 'score': score, 'matched_rules': matched_rules})
            scored.append((index, score))

        if not any(score > 0 for _, score in scored):
            ranking = Popular().rank(context, limit, parameters)
            ranking.reason = 'Aucune règle ne correspond au profil : repli explicite sur la popularité'
            ranking.metadata = {'fallback': True, 'fallback_reason': 'aucune règle satisfaite', 'profile_tokens': sorted(profile), 'rules_evaluated': len(context.ids)}
            return ranking

        order = sorted(scored, key=lambda row: (-row[1], -context.popularity[row[0]], context.ids[row[0]]))[:limit]
        indices = [i for i, _ in order]
        scores = [float(score) for _, score in order]
        by_id = {row['id']: row for row in details}
        return Ranking(
            indices, scores, 'rule_profile',
            'Règles explicites : correspondance intérêts ↔ thème/tags/texte',
            {
                'profile_tokens': sorted(profile),
                'selected': [by_id[context.ids[i]] for i in indices],
                'tie_rule': 'score règles puis popularité puis identifiant',
            },
        )


class UnseenPopularity:
    """Exclude resources already seen/interacted with, then rank by popularity.

    "Seen" means any recorded interaction for the target user on that resource.
    Absence of interaction is treated as unknown/not seen (never negative).
    """

    def rank(self, context, limit, parameters):
        requested = parameters.get('dataset', 'demo')
        requested_user = parameters.get('target_user', context.user_id or 'u11')
        source = 'demo' if requested == 'demo' and context.allow_demo else 'live'
        user = target_user(context, requested_user, source)
        seen = {item_id for item_id, _, _ in user_history(context, user, source)}

        candidates = [(i, id_) for i, id_ in enumerate(context.ids) if id_ not in seen]
        excluded = [id_ for id_ in context.ids if id_ in seen]
        used_fallback = False
        fallback_reason = None
        if not candidates:
            candidates = list(enumerate(context.ids))
            used_fallback = True
            fallback_reason = 'toutes les ressources ont déjà une interaction : exclusion impossible, classement sur popularité'

        order = sorted(candidates, key=lambda row: (-context.popularity[row[0]], row[1]))[:limit]
        indices = [i for i, _ in order]
        scores = [float(context.popularity[i]) for i in indices]
        return Ranking(
            indices, scores, 'unseen_popularity',
            'Filtre "non déjà vu" puis popularité',
            {
                'dataset': source,
                'target_user': user,
                'seen_count': len(excluded),
                'excluded_seen': excluded,
                'candidate_count': len(candidates),
                'fallback': used_fallback,
                'fallback_reason': fallback_reason,
                'rule': 'exclure les ressources déjà vues (interaction connue) ; absence = inconnue',
            },
        )
