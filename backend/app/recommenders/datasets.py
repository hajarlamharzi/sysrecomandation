"""Small, reproducible teaching datasets.

Origin is always explicit in the API metadata:

* ``demo`` is a hand-written synthetic dataset, used for manual calculations and
  for training the demonstration models. It never modifies the live catalogue.
* The live catalogue and the events collected by the application are used when
  a method is compatible with them. Missing live history triggers an explicit
  fallback and is never interpreted as a negative opinion.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class DemoItem:
    id: str
    title: str
    topic: str
    description: str
    tags: tuple[str, ...]
    kind: str = 'file'

    def text(self):
        # Same convention as base.document: title twice, topic, tags, description.
        return ' '.join([self.title, self.title, self.topic, ' '.join(self.tags), self.description])

    def public(self):
        return {
            'id': self.id,
            'title': self.title,
            'description': self.description,
            'topic': self.topic,
            'level': 'Démonstration',
            'kind': self.kind,
            'duration': 0,
            'url': '',
            'tags': list(self.tags),
            'course_id': None,
            'archived': False,
            'demo': True,
        }


DEMO_ITEMS = (
    DemoItem('d1', 'Introduction aux systèmes de recommandation', 'Recommandation',
             'Panorama des familles : contenu, collaboratif, hybride et évaluation.',
             ('recommandation', 'introduction', 'évaluation')),
    DemoItem('d2', 'Filtrage collaboratif par voisinage', 'Recommandation',
             'Similarités utilisateur et item, voisins, prédiction et notes manquantes.',
             ('collaboratif', 'knn', 'voisins', 'similarité')),
    DemoItem('d3', 'Factorisation matricielle', 'Recommandation',
             'Facteurs latents, SGD, ALS explicite et ALS implicite.',
             ('factorisation', 'svd', 'als', 'sgd')),
    DemoItem('d4', 'Apprentissage du classement', 'Recommandation',
             'BPR, WARP et LambdaMART pour classer les candidats.',
             ('classement', 'bpr', 'warp', 'lambdamart')),
    DemoItem('d5', 'Systèmes hybrides', 'Recommandation',
             'Fusion pondérée, commutation et cascade entre contenu et collaboratif.',
             ('hybride', 'fusion', 'cascade')),
    DemoItem('d6', 'Python pour la science des données', 'Programmation',
             'Pandas, NumPy et organisation d’un projet de données.',
             ('python', 'pandas', 'numpy')),
    DemoItem('d7', 'Statistiques et probabilités', 'Mathématiques',
             'Estimation, moyennes, intervalles et raisonnement bayésien.',
             ('statistiques', 'probabilités', 'estimation')),
    DemoItem('d8', 'Bases de données relationnelles', 'Données',
             'Modélisation, SQL et PostgreSQL pour les applications de données.',
             ('sql', 'postgresql', 'modélisation')),
    DemoItem('d9', 'Visualisation de données', 'Données',
             'Choisir un graphique, lire une distribution et raconter un résultat.',
             ('visualisation', 'graphiques', 'données')),
    DemoItem('d10', 'Introduction au deep learning', 'Intelligence artificielle',
             'Réseaux de neurones, représentation et apprentissage supervisé.',
             ('deep learning', 'réseaux', 'représentation')),
)
DEMO_ITEM_BY_ID = {item.id: item for item in DEMO_ITEMS}
DEMO_USER_IDS = tuple('u' + str(i) for i in range(1, 13))

# Explicit ratings 1..5. Missing cells are unknown, never zero or negative.
DEMO_RATINGS = {
    'u1': {'d1': 5, 'd2': 4, 'd3': 4, 'd4': 5, 'd5': 4, 'd6': 2, 'd7': 3, 'd8': 2, 'd9': 3, 'd10': 4},
    'u2': {'d1': 4, 'd2': 5, 'd3': 4, 'd4': 4, 'd5': 3, 'd6': 2, 'd7': 3, 'd8': 2, 'd9': 3, 'd10': 3},
    'u3': {'d1': 2, 'd2': 1, 'd3': 2, 'd4': 1, 'd5': 2, 'd6': 5, 'd7': 4, 'd8': 5, 'd9': 4, 'd10': 3},
    'u4': {'d1': 5, 'd2': 4, 'd3': 4, 'd4': 4, 'd5': 5, 'd6': 2, 'd7': 3, 'd8': 2, 'd9': 4, 'd10': 4},
    'u5': {'d1': 3, 'd2': 3, 'd3': 5, 'd4': 4, 'd5': 3, 'd6': 3, 'd7': 4, 'd8': 3, 'd9': 3, 'd10': 5},
    'u6': {'d1': 1, 'd2': 2, 'd3': 3, 'd4': 2, 'd5': 1, 'd6': 5, 'd7': 5, 'd8': 4, 'd9': 4, 'd10': 3},
    'u7': {'d1': 2, 'd2': 2, 'd3': 3, 'd4': 2, 'd5': 3, 'd6': 4, 'd7': 3, 'd8': 3, 'd9': 5, 'd10': 3},
    'u8': {'d1': 3, 'd2': 3, 'd3': 4, 'd4': 4, 'd5': 3, 'd6': 3, 'd7': 3, 'd8': 4, 'd9': 4, 'd10': 5},
    'u9': {'d1': 4, 'd2': 4, 'd3': 3, 'd4': 3, 'd5': 2, 'd6': 3, 'd7': 4, 'd8': 3, 'd9': 2, 'd10': 2},
    'u10': {'d1': 4, 'd2': 4, 'd3': 3, 'd4': 5, 'd5': 4, 'd6': 2, 'd7': 3, 'd8': 2, 'd9': 3, 'd10': 4},
    # Two deliberately sparse learners: they make the "content branch" of the
    # switching hybrid easy to demonstrate.
    'u11': {'d1': 5, 'd2': 4},
    'u12': {'d6': 5, 'd7': 4, 'd8': 4},
}


def demo_ratings():
    """Return a fresh nested dict so callers cannot mutate the shared dataset."""
    return {user: dict(items) for user, items in DEMO_RATINGS.items()}


def demo_positive_pairs(threshold=4):
    return [(user, item, rating) for user, items in DEMO_RATINGS.items() for item, rating in items.items() if rating >= threshold]


def demo_candidates():
    return list(DEMO_ITEMS)


def demo_item_dict(item):
    return item.public() if isinstance(item, DemoItem) else item


# Fixed bandit scenario. The reward is a Bernoulli click after one impression.
# All three policies receive exactly the same arm order, reward stream and trial
# count so the comparison is reproducible.
BANDIT_ARMS = (
    {'id': 'b1', 'title': 'Vidéo courte introductive', 'topic': 'Format court', 'probability': 0.12},
    {'id': 'b2', 'title': 'Fiche de synthèse PDF', 'topic': 'Format synthèse', 'probability': 0.25},
    {'id': 'b3', 'title': 'Quiz de vérification', 'topic': 'Format actif', 'probability': 0.38},
    {'id': 'b4', 'title': 'Parcours guidé complet', 'topic': 'Format guidé', 'probability': 0.55},
    {'id': 'b5', 'title': 'Étude de cas vidéo', 'topic': 'Format cas', 'probability': 0.42},
)


def bandit_item(arm, reward):
    return {
        'id': arm['id'],
        'title': arm['title'],
        'description': 'Option du simulateur — récompense Bernoulli fixée pour la démonstration.',
        'topic': arm['topic'],
        'level': 'Simulation',
        'kind': 'file',
        'duration': 0,
        'url': '',
        'tags': ['simulateur', 'bandit'],
        'course_id': None,
        'archived': False,
        'demo': True,
        'estimated_reward': round(float(reward), 4),
    }


# ---------------------------------------------------------------------------
# Offline evaluation: temporal demo log
# ---------------------------------------------------------------------------

DEMO_BASE_DATE = datetime(2026, 1, 5, tzinfo=timezone.utc)
DEMO_CUTOFF_DAY = 20
DEMO_LAST_DAY = 29


def demo_temporal_events():
    """Deterministic event log built from DEMO_RATINGS with explicit timestamps.

    A rating becomes an interaction on a synthetic day. The event is used only
    for the offline demonstration; it is not written to PostgreSQL.
    """
    events = []
    for u_index, user in enumerate(DEMO_USER_IDS):
        for i_index, item in enumerate(DEMO_ITEMS):
            rating = DEMO_RATINGS[user].get(item.id)
            if rating is None:
                continue
            day = (u_index * 3 + i_index * 2) % DEMO_LAST_DAY
            events.append({
                'user_id': user,
                'item_id': item.id,
                'value': float(rating),
                'day': day,
                'occurred_at': DEMO_BASE_DATE + timedelta(days=day),
            })
    return events
