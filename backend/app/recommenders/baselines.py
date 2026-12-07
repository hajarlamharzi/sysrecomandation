"""Chapter 2 — baselines and adaptive exploration."""

import hashlib
import math

import numpy as np

from .base import Ranking
from .datasets import BANDIT_ARMS, bandit_item
from .popular import Popular
from .sources import rating_matrix


def deterministic_uniform(seed, user, item):
    digest = hashlib.sha256(f'{int(seed)}|{user}|{item}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') / float(2 ** 64)


class RandomBaseline:
    """Reproducible random ordering: no popularity and no profile signal."""

    def rank(self, context, limit, parameters):
        seed = int(parameters.get('seed', 42))
        user = context.user_id or 'demo'
        scores = [deterministic_uniform(seed, user, id_) for id_ in context.ids]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], context.ids[i]))[:limit]
        return Ranking(
            order, [scores[i] for i in order], 'random',
            f'Baseline aléatoire reproductible avec la graine {seed}',
            {
                'seed': seed,
                'draw_definition': 'uniforme déterministe = SHA-256(graine, utilisateur, ressource)',
                'tie_rule': 'identifiant de ressource',
            },
        )


class RecentPopularity:
    """Popularity restricted to a configurable recent time window."""

    def rank(self, context, limit, parameters):
        window = int(parameters.get('window_days', 30))
        recent = list(context.recent_popularity) or [0] * len(context.ids)
        if any(recent):
            order = sorted(
                range(len(context.ids)),
                key=lambda i: (-recent[i], -context.popularity[i], context.ids[i]),
            )[:limit]
            return Ranking(
                order, [float(recent[i]) for i in order], 'recent_popularity',
                f'Popularité des {window} derniers jours',
                {
                    'window_days': window,
                    'counts': {context.ids[i]: int(recent[i]) for i in range(len(context.ids))},
                    'fallback': False,
                    'tie_rule': 'popularité totale puis identifiant',
                },
            )
        # A visible fallback is more useful than an empty zero ranking.
        ranking = Popular().rank(context, limit, parameters)
        ranking.reason = f'Aucune interaction dans la fenêtre de {window} jours : repli sur la popularité totale'
        ranking.metadata = {
            'window_days': window,
            'fallback': True,
            'fallback_reason': 'aucune interaction récente',
            'counts': {context.ids[i]: 0 for i in range(len(context.ids))},
        }
        return ranking


class RegularizedMean:
    """Shrunk item mean: (sum + m * global_mean) / (n + m)."""

    def rank(self, context, limit, parameters):
        requested = parameters.get('dataset', 'demo')
        users, item_ids, ratings, source = rating_matrix(context, requested)
        m = float(parameters.get('regularization', 5))
        min_ratings = int(parameters.get('min_ratings', 0))
        values = [value for row in ratings.values() for value in row.values()]
        if not values:
            ranking = Popular().rank(context, limit, parameters)
            ranking.reason = 'Aucune note disponible : repli explicite sur la popularité'
            ranking.metadata = {'fallback': True, 'fallback_reason': 'matrice de notes vide', 'dataset': source}
            return ranking

        global_mean = sum(values) / len(values)
        stats = {}
        for item in item_ids:
            item_values = [row[item] for row in ratings.values() if item in row]
            count = len(item_values)
            total = sum(item_values)
            mean = total / count if count else None
            score = (total + m * global_mean) / (count + m) if count + m else global_mean
            if count < min_ratings:
                continue
            stats[item] = {
                'n': count,
                'sum': round(total, 4),
                'mean': round(mean, 4) if mean is not None else None,
                'regularized': round(score, 4),
            }
        if not stats:
            ranking = Popular().rank(context, limit, parameters)
            ranking.reason = f'Aucune ressource ne satisfait le minimum de {min_ratings} note(s) : repli explicite sur la popularité'
            ranking.metadata = {
                'fallback': True,
                'fallback_reason': f'minimum de {min_ratings} note(s) non atteint',
                'dataset': source,
                'global_mean': round(global_mean, 4),
                'min_ratings': min_ratings,
            }
            return ranking
        order = sorted(stats, key=lambda item: (-stats[item]['regularized'], item))[:limit]
        id_to_index = {id_: i for i, id_ in enumerate(context.ids)}
        items = None
        if source == 'demo':
            from .sources import candidates as candidate_items
            item_map = {item.id: item for item in candidate_items(context, requested)[0]}
            items = [item_map[item].public() for item in order if item in item_map]
            indices = list(range(len(items)))
            scores = [stats[item]['regularized'] for item in order if item in item_map]
        else:
            indices = [id_to_index[item] for item in order if item in id_to_index]
            scores = [stats[item]['regularized'] for item in order if item in id_to_index]

        # Show a resource with few ratings next to a well-rated one: the requested
        # pedagogical effect of shrinkage.
        low = min(stats, key=lambda item: (stats[item]['n'], item))
        high = max(stats, key=lambda item: (stats[item]['n'], item))
        return Ranking(
            indices, scores, 'regularized_mean',
            f'Moyenne régularisée (m={m:g}) autour de la moyenne globale {global_mean:.3f}',
            {
                'dataset': source,
                'demo': source == 'demo',
                'formula': 'score(i) = (Σ r(u,i) + m × μ_globale) / (n_i + m)',
                'global_mean': round(global_mean, 4),
                'regularization': m,
                'min_ratings': min_ratings,
                'item_stats': stats,
                'example': {
                    'low_count_item': {'id': low, **stats[low]},
                    'high_count_item': {'id': high, **stats[high]},
                    'reading': 'Plus m est grand, plus une ressource peu notée est ramenée vers la moyenne globale.',
                },
            },
            items=items,
        )


# ---------------------------------------------------------------------------
# Bandit simulator
# ---------------------------------------------------------------------------

def _policy_choice(name, rng, counts, successes, t, parameters):
    rewards = np.divide(successes, counts, out=np.zeros_like(successes, dtype=float), where=counts > 0)
    if name == 'epsilon_greedy':
        epsilon = float(parameters.get('epsilon', 0.1))
        if rng.random() < epsilon:
            return int(rng.integers(len(counts)))
        return int(np.argmax(rewards))
    if name == 'ucb1':
        c = float(parameters.get('c', 1.4))
        if np.any(counts == 0):
            return int(np.flatnonzero(counts == 0)[0])
        values = rewards + c * np.sqrt(np.log(max(1, t)) / counts)
        return int(np.argmax(values))
    if name == 'thompson_sampling':
        alpha0 = float(parameters.get('alpha_prior', 1))
        beta0 = float(parameters.get('beta_prior', 1))
        samples = rng.beta(alpha0 + successes, beta0 + (counts - successes))
        return int(np.argmax(samples))
    raise ValueError('Politique de bandit inconnue')


def simulate_bandit(name, trials=500, seed=42, parameters=None):
    parameters = parameters or {}
    probabilities = np.asarray([arm['probability'] for arm in BANDIT_ARMS], dtype=float)
    rng = np.random.default_rng(int(seed))
    counts = np.zeros(len(BANDIT_ARMS), dtype=int)
    successes = np.zeros(len(BANDIT_ARMS), dtype=int)
    cumulative = []
    choices = []
    total = 0
    # Course convention: one forced trial per arm, in the displayed order, before
    # the policy starts. The same rule and the same reward stream are used for
    # epsilon-greedy, UCB1 and Thompson Sampling.
    for t in range(int(trials)):
        if t < len(BANDIT_ARMS):
            arm = t
        else:
            arm = _policy_choice(name, rng, counts, successes, t, parameters)
        reward = int(rng.random() < probabilities[arm])
        counts[arm] += 1
        successes[arm] += reward
        total += reward
        cumulative.append(total)
        choices.append(arm)
    best = int(np.argmax(probabilities))
    return {
        'method': name,
        'trials': int(trials),
        'seed': int(seed),
        'counts': counts,
        'successes': successes,
        'cumulative': cumulative,
        'choices': choices,
        'total_reward': int(total),
        'estimated': np.divide(successes, counts, out=np.zeros_like(successes, dtype=float), where=counts > 0),
        'best_arm': int(best),
        'regret': float(int(trials) * probabilities[best] - total),
        'probabilities': probabilities,
    }


def _bandit_metadata(own, runs):
    probabilities = own['probabilities']
    comparison = []
    for run in runs:
        comparison.append({
            'method': run['method'],
            'total_reward': run['total_reward'],
            'mean_reward': round(run['total_reward'] / max(1, run['trials']), 4),
            'regret': round(run['regret'], 4),
            'best_estimated_arm': BANDIT_ARMS[int(np.argmax(run['estimated']))]['id'],
            'counts': {BANDIT_ARMS[i]['id']: int(run['counts'][i]) for i in range(len(BANDIT_ARMS))},
        })
    return {
        'simulator': True,
        'scenario': 'Bernoulli : récompense = 1 si l’apprenant clique après une impression',
        'initialisation': 'un tirage forcé par option, puis politique de sélection',
        'arms': [
            {
                'id': arm['id'],
                'title': arm['title'],
                'true_probability': arm['probability'],
                'estimated_reward': round(float(own['estimated'][i]), 4),
                'pulls': int(own['counts'][i]),
                'successes': int(own['successes'][i]),
            }
            for i, arm in enumerate(BANDIT_ARMS)
        ],
        'method': own['method'],
        'trials': own['trials'],
        'seed': own['seed'],
        'total_reward': own['total_reward'],
        'mean_reward': round(own['total_reward'] / max(1, own['trials']), 4),
        'best_arm': BANDIT_ARMS[own['best_arm']]['id'],
        'regret': round(own['regret'], 4),
        'counts': {BANDIT_ARMS[i]['id']: int(own['counts'][i]) for i in range(len(BANDIT_ARMS))},
        'cumulative': own['cumulative'],
        'choices_first_30': own['choices'][:30],
        'comparison': comparison,
        'reading': 'Même scénario, même graine et même nombre d’essais pour les trois politiques. Les probabilités vraies sont fixées pour la démonstration.',
    }


class _BanditAlgorithm:
    policy = None

    def rank(self, context, limit, parameters):
        trials = int(parameters.get('trials', 500))
        seed = int(parameters.get('seed', 42))
        own = simulate_bandit(self.policy, trials, seed, parameters)
        runs = [simulate_bandit('epsilon_greedy', trials, seed, parameters), simulate_bandit('ucb1', trials, seed, parameters), simulate_bandit('thompson_sampling', trials, seed, parameters)]
        order = sorted(range(len(BANDIT_ARMS)), key=lambda i: (-float(own['estimated'][i]), BANDIT_ARMS[i]['id']))[:limit]
        items = [bandit_item(BANDIT_ARMS[i], own['estimated'][i]) for i in order]
        scores = [float(own['estimated'][i]) for i in order]
        return Ranking(
            list(range(len(items))), scores, self.policy,
            f'Simulateur {self.policy} : {trials} essais, graine {seed}',
            _bandit_metadata(own, runs),
            items=items,
        )


class EpsilonGreedy(_BanditAlgorithm):
    policy = 'epsilon_greedy'


class UCB1(_BanditAlgorithm):
    policy = 'ucb1'


class ThompsonSampling(_BanditAlgorithm):
    policy = 'thompson_sampling'
