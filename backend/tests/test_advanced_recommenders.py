"""Targeted tests for chapters 2 to 7.

The tests use the same service entry point as the administration preview so they
exercise parameter validation, demo/live boundaries and the explicit fallbacks,
not only the mathematical helpers.
"""

from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.db import User
from app.recommenders import model_store
from app.recommenders.base import Context, Interaction, ModelUnavailable
from app.recommenders.baselines import simulate_bandit
from app.recommenders.datasets import DEMO_ITEMS, DEMO_RATINGS
from app.recommenders.evaluation import evaluate
from app.recommenders.knn import ItemKNN, UserKNN, _user_neighbours, predict_user_item
from app.recommenders.model_store import TRAINED
from app.recommenders.registry import REGISTRY
from app.recommenders.service import recommend
from test_api import client


def demo_resources():
    return [
        SimpleNamespace(id=item.id, title=item.title, topic=item.topic, tags=list(item.tags), description=item.description)
        for item in DEMO_ITEMS
    ]


def demo_meta():
    return [
        {'title': item.title, 'description': item.description, 'topic': item.topic, 'tags': list(item.tags), 'kind': item.kind}
        for item in DEMO_ITEMS
    ]


def defaults(id_):
    return {key: rule['default'] for key, rule in REGISTRY[id_]['parameters'].items()}


@pytest.fixture
def isolated_models(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_DIR', str(tmp_path / 'models'))
    model_store.clear_cache()
    yield tmp_path / 'models'
    model_store.clear_cache()


# ---------------------------------------------------------------------------
# Chapter 2 — baselines and exploration
# ---------------------------------------------------------------------------

def test_random_baseline_is_reproducible_and_ties_use_item_id(monkeypatch):
    first = recommend('random', demo_resources(), [], {}, 4, {'seed': 7}, allow_demo=True)
    second = recommend('random', demo_resources(), [], {}, 4, {'seed': 7}, allow_demo=True)
    assert [item.id for item, _ in first['ranked']] == [item.id for item, _ in second['ranked']]
    assert [score for _, score in first['ranked']] == [score for _, score in second['ranked']]
    assert first['metadata']['seed'] == 7

    # Force a tie: the documented rule is the resource identifier.
    import app.recommenders.baselines as baselines
    monkeypatch.setattr(baselines, 'deterministic_uniform', lambda *_: 0.5)
    ranking = baselines.RandomBaseline().rank(Context(('b', 'a', 'c'), ('', '', ''), '', (0, 0, 0)), 3, {'seed': 1})
    assert ranking.indices == [1, 0, 2]


def test_recent_popularity_uses_window_then_explicitly_falls_back():
    resources = [SimpleNamespace(id=id_, title=id_, topic='', tags=[], description=id_) for id_ in ('a', 'b', 'c')]
    ranked = recommend('recent_popularity', resources, [], {'a': 8, 'b': 2, 'c': 1}, 3, {'window_days': 7}, recent_popularity=[0, 4, 1], allow_demo=True)
    assert [item.id for item, _ in ranked['ranked']] == ['b', 'c', 'a']
    assert ranked['metadata']['fallback'] is False
    empty = recommend('recent_popularity', resources, [], {'a': 8, 'b': 2, 'c': 1}, 3, {'window_days': 7}, recent_popularity=[0, 0, 0], allow_demo=True)
    assert empty['effective_algorithm'] == 'popular'
    assert empty['metadata']['fallback'] is True
    assert [item.id for item, _ in empty['ranked']] == ['a', 'b', 'c']


def test_regularized_mean_formula_and_minimum_rating_filter():
    result = recommend('regularized_mean', demo_resources(), [], {}, 10, {'regularization': 5, 'min_ratings': 0, 'dataset': 'demo'}, allow_demo=True)
    metadata = result['metadata']
    assert metadata['dataset'] == 'demo' and metadata['demo'] is True
    assert metadata['formula'].startswith('score(i) =')
    stats = metadata['item_stats']
    values = [value for row in DEMO_RATINGS.values() for value in row.values()]
    global_mean = sum(values) / len(values)
    item = stats['d1']
    assert item['n'] == 11
    assert item['regularized'] == pytest.approx((item['sum'] + 5 * global_mean) / (item['n'] + 5), abs=1e-4)
    assert metadata['example']['low_count_item']['id'] in stats
    assert metadata['example']['high_count_item']['id'] in stats
    # No item has 12 ratings in the deliberately sparse demonstration set.
    filtered = recommend('regularized_mean', demo_resources(), [], {}, 10, {'min_ratings': 12}, allow_demo=True)
    assert filtered['effective_algorithm'] == 'popular'
    assert filtered['metadata']['fallback'] is True
    assert 'minimum de 12' in filtered['reason']


@pytest.mark.parametrize('id_', ['epsilon_greedy', 'ucb1', 'thompson_sampling'])
def test_bandits_share_scenario_and_are_reproducible(id_):
    parameters = {**defaults(id_), 'trials': 120, 'seed': 11}
    result = recommend(id_, demo_resources(), [], {}, 4, parameters, allow_demo=True)
    assert result['effective_algorithm'] == id_
    assert len(result['ranked']) == 4
    assert all(item.get('estimated_reward') is not None for item, _ in result['ranked'])
    metadata = result['metadata']
    assert metadata['simulator'] is True
    assert metadata['trials'] == 120 and metadata['seed'] == 11
    assert {row['method'] for row in metadata['comparison']} == {'epsilon_greedy', 'ucb1', 'thompson_sampling'}
    assert len(metadata['cumulative']) == 120
    assert sum(metadata['counts'].values()) == 120
    again = recommend(id_, demo_resources(), [], {}, 4, parameters, allow_demo=True)
    assert again['metadata']['counts'] == metadata['counts']
    assert again['metadata']['cumulative'] == metadata['cumulative']


def test_bandit_reward_stream_and_forced_initialisation_are_shared():
    runs = {name: simulate_bandit(name, trials=80, seed=5) for name in ('epsilon_greedy', 'ucb1', 'thompson_sampling')}
    assert all(int(run['counts'].sum()) == 80 for run in runs.values())
    # The first five impressions are one forced trial per arm, in the same order.
    assert all(list(run['choices'][:5]) == [0, 1, 2, 3, 4] for run in runs.values())


# ---------------------------------------------------------------------------
# Chapter 3 — history-based content profile
# ---------------------------------------------------------------------------

def test_content_history_compares_liked_history_with_declared_profile():
    result = recommend('content_history', demo_resources(), ['recommandation'], {}, 4, {'target_user': 'u1', 'min_history': 2, 'weighting': 'rating'}, allow_demo=True)
    metadata = result['metadata']
    assert result['effective_algorithm'] == 'content_history'
    assert metadata['fallback'] is False
    assert len(metadata['history']) >= 2
    assert metadata['history_top'] and metadata['declared_top']
    assert all(row['weight'] >= 0.1 for row in metadata['history'])


def test_content_history_explicit_declared_fallback_and_popularity_fallback():
    fallback = recommend('content_history', demo_resources(), ['recommandation'], {}, 4, {'target_user': 'u11', 'min_history': 5}, allow_demo=True)
    assert fallback['effective_algorithm'] == 'content_history_fallback_declared'
    assert fallback['metadata']['fallback'] is True
    assert 'Historique insuffisant' in fallback['metadata']['fallback_reason']

    # Force the fallback and provide no declared profile: popularity is the last resort.
    none = recommend('content_history', demo_resources(), [], {}, 4, {'target_user': 'u11', 'min_history': 20}, allow_demo=True)
    assert none['effective_algorithm'] == 'popular'
    assert none['metadata']['fallback'] is True
    assert 'ni historique apprécié' in none['metadata']['fallback_reason']
    assert 'profil déclaré vide' in none['reason']


# ---------------------------------------------------------------------------
# Chapter 4 — neighbourhoods on a small manual dataset
# ---------------------------------------------------------------------------

def test_manual_user_knn_neighbours_and_numeric_prediction():
    ratings = {
        'u': {'a': 5, 'b': 4, 'c': 2},
        'v1': {'a': 5, 'b': 4, 'd': 5},
        'v2': {'a': 1, 'b': 2, 'd': 1},
        'v3': {'a': 5, 'b': 4, 'd': 4},
    }
    neighbours = _user_neighbours('u', ratings, ['a', 'b', 'c', 'd'], 2, 2, 'pearson')
    assert [row['user'] for row in neighbours] == ['v3', 'v1']
    assert all(row['similarity'] > 0 for row in neighbours)
    prediction, contributions = predict_user_item('u', 'd', ratings, neighbours)
    assert 3.4 < prediction < 3.6
    assert [row['neighbour'] for row in contributions] == ['v3', 'v1']
    assert sum(row['contribution'] for row in contributions) == pytest.approx(prediction - (5 + 4 + 2) / 3, abs=1e-3)
    # v2 is dissimilar and must not influence the prediction.
    assert 'v2' not in {row['neighbour'] for row in contributions}


def test_manual_user_knn_rank_excludes_seen_items_and_exposes_details():
    resources = [SimpleNamespace(id=id_, title=id_, topic='', tags=[], description=id_) for id_ in ('a', 'b', 'c', 'd')]
    interactions = tuple(
        Interaction(user, item, value)
        for user, row in {
            'u': {'a': 5, 'b': 4, 'c': 2},
            'v1': {'a': 5, 'b': 4, 'd': 5},
            'v2': {'a': 1, 'b': 2, 'd': 1},
            'v3': {'a': 5, 'b': 4, 'd': 4},
        }.items()
        for item, value in row.items()
    )
    context = Context(('a', 'b', 'c', 'd'), ('', '', '', ''), '', (0, 0, 0, 0), interactions=interactions, user_id='u')
    ranking = UserKNN().rank(context, 2, {'dataset': 'live', 'target_user': 'u', 'k': 2, 'min_common': 2, 'similarity': 'pearson'})
    ids = [context.ids[index] for index in ranking.indices]
    assert 'a' not in ids and 'b' not in ids and 'c' not in ids
    assert ids == ['d']
    assert ranking.metadata['dataset'] == 'live'
    assert ranking.metadata['example']['neighbours']
    assert ranking.metadata['example']['prediction'] == pytest.approx(ranking.scores[0], abs=1e-4)


def test_manual_item_knn_uses_item_means_and_reports_contributions():
    resources = [SimpleNamespace(id=id_, title=id_, topic='', tags=[], description=id_) for id_ in ('a', 'b', 'c', 'd')]
    interactions = tuple(
        Interaction(user, item, value)
        for user, row in {
            'u': {'a': 5, 'b': 4, 'c': 3},
            'v1': {'a': 5, 'b': 4, 'd': 5},
            'v2': {'a': 4, 'b': 3, 'd': 4},
            'v3': {'a': 4, 'b': 3, 'd': 4},
        }.items()
        for item, value in row.items()
    )
    context = Context(('a', 'b', 'c', 'd'), ('', '', '', ''), '', (0, 0, 0, 0), interactions=interactions, user_id='u')
    ranking = ItemKNN().rank(context, 2, {'dataset': 'live', 'target_user': 'u', 'k': 3, 'min_common': 2, 'similarity': 'pearson'})
    ids = [context.ids[index] for index in ranking.indices]
    assert 'd' in ids
    example = ranking.metadata['example']
    assert example['formula'].startswith('r̂(u,i) = μ_i')
    assert example['neighbours']
    contributions = sum(row['contribution'] for row in example['neighbours'])
    assert example['prediction'] == pytest.approx(example['item_mean'] + contributions, abs=1e-3)
    assert set(ranking.metadata['target_ratings']) == {'a', 'b', 'c'}


@pytest.mark.parametrize('id_', ['user_knn', 'item_knn'])
def test_knn_insufficient_common_observations_falls_back(id_):
    # Two learners share only two resources, below the requested support of three.
    resources = [SimpleNamespace(id=id_, title=id_, topic='', tags=[], description=id_) for id_ in ('a', 'b', 'c')]
    interactions = (
        Interaction('u', 'a', 5), Interaction('u', 'b', 4),
        Interaction('v', 'a', 4), Interaction('v', 'c', 5),
    )
    parameters = {**defaults(id_), 'dataset': 'live', 'target_user': 'u11', 'min_common': 3}
    result = recommend(id_, resources, [], {'a': 5, 'b': 3, 'c': 1}, 2, parameters, interactions=interactions, user_id='u')
    assert result['fallback'] is True
    assert result['effective_algorithm'] == 'popular'
    assert 'repli explicite' in result['reason']


# ---------------------------------------------------------------------------
# Chapters 5 and 6 — prepared models
# ---------------------------------------------------------------------------

def test_trained_models_need_preparation_then_provide_explanations(isolated_models):
    assert set(model_store.statuses()) == set(TRAINED)
    assert all(state['state'] == 'not_prepared' for state in model_store.statuses().values())
    for id_ in TRAINED:
        with pytest.raises(ModelUnavailable):
            recommend(id_, demo_resources(), [], {}, 3, defaults(id_), allow_demo=True)

    for id_ in TRAINED:
        state = model_store.prepare(id_)
        assert state['state'] == 'ready'
        result = recommend(id_, demo_resources(), [], {}, 3, defaults(id_), allow_demo=True)
        assert result['effective_algorithm'] == id_
        assert len(result['ranked']) == 3
        assert result['metadata']['demo'] is True
        assert result['metadata']['model_state']['state'] == 'ready'
        assert result['metadata']['example']['item'] is not None
        if id_ == 'lambdamart':
            assert result['metadata']['engine'] == 'LightGBM lambdarank'
            assert result['metadata']['feature_rows']
            assert result['metadata']['groups'][0]['group_size'] == len(result['metadata']['groups'][0]['candidates'])
        else:
            assert result['metadata']['example']['details']


def test_factor_and_pair_models_show_the_prediction_calculation(isolated_models):
    model_store.prepare('mf_sgd')
    result = recommend('mf_sgd', demo_resources(), [], {}, 2, {'target_user': 'u11'}, allow_demo=True)
    details = result['metadata']['example']['details']
    assert details['formula'] == 'r̂(u,i) = μ + b_u + b_i + p_u · q_i'
    assert result['metadata']['example']['prediction'] == pytest.approx(result['ranked'][0][1], abs=1e-4)
    assert result['ranked'][0][0]['id'] not in DEMO_RATINGS['u11']

    model_store.prepare('bpr_mf')
    bpr = recommend('bpr_mf', demo_resources(), [], {}, 2, {'target_user': 'u11'}, allow_demo=True)
    pair = bpr['metadata']['example']['details']['pair_example']
    assert pair['positive_item'] and pair['sampled_unobserved_item']
    assert 'pas un avis négatif' in pair['note']

    model_store.prepare('warp')
    warp = recommend('warp', demo_resources(), [], {}, 2, {'target_user': 'u11'}, allow_demo=True)
    margin = warp['metadata']['example']['details']['margin_example']
    assert margin['margin_target'] == 1.0
    assert margin['sampled_negatives_until_violation'] >= 1


# ---------------------------------------------------------------------------
# Chapter 7 — hybrids
# ---------------------------------------------------------------------------

def test_weighted_hybrid_normalises_components_and_documents_missing_scores():
    result = recommend('hybrid_weighted', demo_resources(), ['recommandation'], {}, 4, {'target_user': 'u11', 'alpha': .6, 'k': 3, 'min_common': 2}, allow_demo=True)
    metadata = result['metadata']
    assert result['effective_algorithm'] in ('hybrid_weighted', 'hybrid_weighted_fallback_content')
    assert metadata['formula'].startswith('score = α ×')
    assert metadata['components']
    assert 0 <= result['ranked'][0][1] <= 1
    assert metadata['missing_count'] >= 0
    assert 'jamais une note négative' in metadata['missing_policy']
    for row in metadata['components']:
        if row['collaborative_raw'] is None:
            assert row['missing_collaborative'] is True


def test_switching_hybrid_uses_content_for_sparse_learner_and_collaborative_after_threshold():
    sparse = recommend('hybrid_switch', demo_resources(), ['recommandation'], {}, 3, {'target_user': 'u11', 'switch_threshold': 3}, allow_demo=True)
    assert sparse['effective_algorithm'] == 'hybrid_switch_content'
    assert sparse['metadata']['branch'] == 'content'
    assert sparse['metadata']['history_count'] == 2

    active = recommend('hybrid_switch', demo_resources(), ['recommandation'], {}, 3, {'target_user': 'u12', 'switch_threshold': 3}, allow_demo=True)
    assert active['effective_algorithm'] == 'hybrid_switch_collaborative'
    assert active['metadata']['branch'] == 'collaborative'
    assert active['metadata']['history_count'] == 3


def test_cascade_hybrid_exposes_before_and_after_rankings():
    result = recommend('hybrid_cascade', demo_resources(), ['recommandation'], {}, 3, {'target_user': 'u11', 'pool_size': 6}, allow_demo=True)
    metadata = result['metadata']
    assert result['effective_algorithm'] in ('hybrid_cascade', 'hybrid_cascade_content_only')
    assert len(metadata['before']) == 6
    assert len(metadata['after']) == 6
    assert [row['content_score'] for row in metadata['before']] == sorted([row['content_score'] for row in metadata['before']], reverse=True)
    assert [row['collaborative_score'] for row in metadata['after']] == sorted([row['collaborative_score'] for row in metadata['after']], reverse=True)
    assert metadata['missing_collaborative'] >= 0


def test_hybrids_fall_back_to_content_when_collaborative_scores_are_missing():
    # A learner absent from the live matrix has no Item-KNN score at all.
    live = recommend('hybrid_weighted', demo_resources(), ['recommandation'], {}, 3, {'dataset': 'live', 'target_user': 'u11'}, allow_demo=False)
    assert live['effective_algorithm'] == 'hybrid_weighted_fallback_content'
    assert live['metadata']['fallback'] is True


# ---------------------------------------------------------------------------
# Offline evaluation
# ---------------------------------------------------------------------------

def test_offline_evaluation_uses_temporal_cut_and_same_population():
    first = evaluate(k=3)
    second = evaluate(k=3)
    assert first['source'] == 'demo' and first['demo'] is True
    assert first['cutoff'] == 20
    assert first['evaluated_users'] >= 3
    assert {row['method'] for row in first['metrics']} == {'popular', 'random', 'tfidf', 'user_knn', 'item_knn', 'hybrid'}
    for row in first['metrics']:
        assert 0 <= row['precision_at_k'] <= 1
        assert 0 <= row['recall_at_k'] <= 1
        assert 0 <= row['ndcg_at_k'] <= 1
        per_user = first['per_user'][row['method']]
        assert len(per_user) == first['evaluated_users']
        for user_row in per_user.values():
            assert user_row['precision'] == pytest.approx(user_row['hits'] / 3, abs=1e-4)
    assert first['metrics'] == second['metrics']
    assert 'démonstration' in first['origin'].lower()
    assert 'ne prouvent pas' in first['notes']


# ---------------------------------------------------------------------------
# Administration API and permissions
# ---------------------------------------------------------------------------

def test_admin_catalogue_documents_every_chapter_and_typed_parameters(client):
    with client.app.state.sessions() as db:
        db.scalar(select(User).where(User.email == 'demo@example.com')).role = 'admin'
        db.commit()
    catalogue = client.get('/admin/algorithms').json()
    assert len(catalogue['algorithms']) == len(REGISTRY)
    assert {row['chapter'] for row in catalogue['algorithms']} == {2, 3, 4, 5, 6, 7}
    assert all(row['question'] for row in catalogue['algorithms'] if row['chapter'])
    assert any(row['family'] == 'ranking' and row['trained'] for row in catalogue['algorithms'])

    detail = client.get('/admin/algorithms/user_knn').json()
    assert detail['parameters']['similarity']['type'] == 'select'
    assert detail['sources'] and any(source['path'].endswith('knn.py') for source in detail['sources'])
    assert 'formula' in detail and 'steps' in detail and 'limitations' in detail

    assert client.post('/admin/algorithms/user_knn/preview', json={'limit': 2, 'parameters': {'similarity': 'cosine'}}).status_code == 200
    assert client.post('/admin/algorithms/user_knn/preview', json={'parameters': {'similarity': 'invalid'}}).status_code == 422
    assert client.post('/admin/algorithms/user_knn/preview', json={'parameters': {'k': 2.5}}).status_code == 422
    assert client.post('/admin/algorithms/user_knn/preview', json={'parameters': {'k': 0}}).status_code == 422
    assert client.post('/admin/algorithms/content_history/preview', json={'parameters': {'weighting': 'invalid'}}).status_code == 422
    assert client.post('/admin/algorithms/random/preview', json={'parameters': {'seed': -1}}).status_code == 422



def test_rule_profile_matches_interests_and_falls_back():
    result = recommend('rule_profile', demo_resources(), ['python', 'visualisation'], {}, 4, {}, allow_demo=True)
    assert result['effective_algorithm'] == 'rule_profile'
    assert result['ranked']
    meta = result['metadata']
    assert meta['profile_tokens']
    assert any(item['matched_rules'] for item in meta['selected'])
    top = meta['selected'][0]
    assert top['score'] > 0
    assert any('python' in m.get('matches', []) or 'visualisation' in m.get('matches', []) for m in top['matched_rules'])

    fallback = recommend('rule_profile', demo_resources(), ['sujet-inexistant-xyz'], {}, 3, {}, allow_demo=True)
    assert fallback['effective_algorithm'] == 'popular'
    assert fallback['metadata']['fallback'] is True


def test_unseen_popularity_excludes_seen_and_can_fallback():
    result = recommend('unseen_popularity', demo_resources(), [], {}, 5, {'dataset': 'demo', 'target_user': 'u11'}, allow_demo=True)
    assert result['effective_algorithm'] == 'unseen_popularity'
    ranked_ids = [item.id for item, _ in result['ranked']]
    assert 'd1' not in ranked_ids
    assert 'd2' not in ranked_ids
    assert result['metadata']['excluded_seen'] == ['d1', 'd2']

    # all seen -> explicit fallback (u1 has rated every demo resource)
    all_seen = recommend('unseen_popularity', demo_resources(), [], {}, 3, {'dataset': 'demo', 'target_user': 'u1'}, allow_demo=True)
    assert all_seen['metadata']['fallback'] is True
    assert all_seen['metadata']['fallback_reason']


def test_filtering_family_is_exposed_and_learner_visible(client):
    with client.app.state.sessions() as db:
        db.scalar(select(User).where(User.email == 'demo@example.com')).role = 'admin'
        db.commit()
    catalogue = client.get('/admin/algorithms').json()
    filtering = [row for row in catalogue['algorithms'] if row['family'] == 'filtering']
    assert {row['id'] for row in filtering} == {'rule_profile', 'unseen_popularity'}
    assert all(row['learner'] for row in filtering)
    learner = client.get('/algorithms').json()['algorithms']
    learner_ids = {row['id'] for row in learner}
    assert 'rule_profile' in learner_ids
    assert 'unseen_popularity' in learner_ids
    preview = client.post('/admin/algorithms/rule_profile/preview', json={'interests': ['python'], 'limit': 3})
    assert preview.status_code == 200
    assert preview.json()['items']


def test_admin_demo_only_and_trained_models_are_not_served_to_learners(client):
    assert client.get('/recommendations?algorithm=epsilon_greedy').status_code == 403
    assert client.get('/recommendations?algorithm=mf_sgd').status_code == 403
    learner = client.get('/algorithms').json()['algorithms']
    assert all(row['learner'] for row in learner)
    assert not any(row['demo_only'] for row in learner)
    assert 'epsilon_greedy' not in {row['id'] for row in learner}
    assert 'mf_sgd' not in {row['id'] for row in learner}


def test_admin_can_prepare_models_and_run_evaluation(client, isolated_models, monkeypatch):
    monkeypatch.setenv('MODEL_DIR', str(isolated_models))
    model_store.clear_cache()
    with client.app.state.sessions() as db:
        db.scalar(select(User).where(User.email == 'demo@example.com')).role = 'admin'
        db.commit()
    statuses = client.get('/admin/recommender-models').json()['models']
    assert set(statuses) == set(TRAINED)
    assert statuses['mf_sgd']['state'] == 'not_prepared'
    assert statuses['mf_sgd']['command'].endswith('mf_sgd')

    assert client.post('/admin/algorithms/mf_sgd/preview', json={'limit': 2}).status_code == 503
    prepared = client.post('/admin/recommender-models/mf_sgd/prepare')
    assert prepared.status_code == 200
    assert prepared.json()['state'] == 'ready'
    again = client.get('/admin/recommender-models').json()['models']['mf_sgd']
    assert again['state'] == 'ready'
    preview = client.post('/admin/algorithms/mf_sgd/preview', json={'limit': 2, 'parameters': {'target_user': 'u11'}})
    assert preview.status_code == 200
    assert len(preview.json()['items']) == 2
    assert preview.json()['metadata']['demo'] is True

    assert client.post('/admin/recommender-models/tfidf/prepare').status_code == 404
    assert client.post('/admin/recommender-models/unknown/prepare').status_code == 404

    evaluation = client.get('/admin/evaluation?k=3')
    assert evaluation.status_code == 200
    assert evaluation.json()['demo'] is True
    assert evaluation.json()['metrics']
