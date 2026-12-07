from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select

from .db import Event, Resource
from .recommenders.base import ModelUnavailable, document
from .recommenders.evaluation import evaluate
from .recommenders.livedata import collect
from .recommenders.model_store import prepare as prepare_model, statuses as model_statuses
from .recommenders.registry import FAMILIES, REGISTRY, describe
from .recommenders.semantic import encoder
from .recommenders.service import recommend


class Preview(BaseModel):
    interests: list[str] = Field(default_factory=list, max_length=12)
    limit: int = Field(default=6, ge=1, le=20)
    parameters: dict = Field(default_factory=dict)

    @field_validator('interests')
    @classmethod
    def valid_interests(cls, values):
        if any(len(v) > 80 or not v.strip() for v in values):
            raise ValueError('Centres d’intérêt invalides')
        return values


def install_recommenders(app, db_session, current_user, optional_user, visible, public_resource):
    def admin(user=Depends(current_user)):
        if user.role != 'admin':
            raise HTTPException(403, 'Accès administrateur requis')
        return user

    def run(id_, interests, limit, parameters, db, user_id='', allow_demo=False):
        if id_ not in REGISTRY:
            raise HTTPException(404, 'Algorithme inconnu')
        if REGISTRY[id_]['demo_only'] and not allow_demo:
            raise HTTPException(403, 'Méthode de démonstration : ouvrir Administration → Algorithmes')
        resources = list(db.scalars(select(Resource).where(*visible()).limit(5001)))
        live = collect(db, resources, window_days=int((parameters or {}).get('window_days', 30)))
        meta = [
            {'title': resource.title, 'description': resource.description, 'topic': resource.topic, 'tags': resource.tags, 'kind': resource.kind}
            for resource in sorted(resources, key=lambda r: r.id)
        ]
        try:
            result = recommend(
                id_, resources, interests, live['popularity'], limit, parameters,
                interactions=live['interactions'], user_id=user_id,
                recent_popularity=[live['recent_popularity'].get(r.id, 0) for r in sorted(resources, key=lambda r: r.id)],
                resource_meta=meta, allow_demo=allow_demo,
            )
        except ModelUnavailable as error:
            raise HTTPException(503, str(error))
        except ValueError as error:
            raise HTTPException(422, str(error))
        ranked = result.pop('ranked')
        result['items'] = [
            ({**item, 'score': score, 'reason': result['reason']} if isinstance(item, dict) else {**public_resource(item), 'score': score, 'reason': result['reason']})
            for item, score in ranked
        ]
        return result

    @app.get('/algorithms')
    def available(user=Depends(optional_user)):
        # Only methods compatible with the live catalogue are proposable to a
        # learner. Simulators and demonstration-trained models stay in admin.
        rows = [row for row in REGISTRY.values() if row['learner']]
        return {'families': FAMILIES, 'algorithms': [describe(row) for row in rows]}

    @app.get('/algorithms/{id_}')
    def algorithm_detail(id_: str, user=Depends(optional_user)):
        row = REGISTRY.get(id_)
        if not row or not row['learner']:
            raise HTTPException(404, 'Algorithme inconnu')
        return describe(row, include_source=True)

    @app.post('/algorithms/{id_}/preview')
    def algorithm_preview(id_: str, data: Preview, user=Depends(optional_user), db=Depends(db_session)):
        row = REGISTRY.get(id_)
        if not row or not row['learner']:
            raise HTTPException(404, 'Algorithme inconnu')
        return run(id_, data.interests, data.limit, data.parameters, db, user_id=user.id if user else 0, allow_demo=False)

    @app.get('/recommendations')
    def recommendations(algorithm: str = 'tfidf', limit: int = Query(6, ge=1, le=20), user=Depends(current_user), db=Depends(db_session)):
        return run(algorithm, user.interests, limit, {}, db, user_id=user.id, allow_demo=False)

    @app.get('/admin/algorithms')
    def catalogue(user=Depends(admin)):
        return {'families': FAMILIES, 'algorithms': [describe(row) for row in REGISTRY.values()]}

    @app.get('/admin/algorithms/{id_}')
    def detail(id_: str, user=Depends(admin)):
        if id_ not in REGISTRY:
            raise HTTPException(404, 'Algorithme inconnu')
        return describe(REGISTRY[id_], include_source=True)

    @app.post('/admin/algorithms/{id_}/preview')
    def preview(id_: str, data: Preview, user=Depends(admin), db=Depends(db_session)):
        return run(id_, data.interests, data.limit, data.parameters, db, user_id=user.id, allow_demo=True)

    @app.post('/admin/semantic-model/prepare')
    def prepare(user=Depends(admin)):
        try:
            return encoder.prepare()
        except ModelUnavailable as error:
            raise HTTPException(503, str(error))

    @app.get('/admin/semantic-model')
    def model_status(user=Depends(admin)):
        return encoder.status()

    @app.get('/admin/recommender-models')
    def trained_models(user=Depends(admin)):
        return {'models': model_statuses()}

    @app.post('/admin/recommender-models/{id_}/prepare')
    def prepare_trained(id_: str, user=Depends(admin)):
        if id_ not in REGISTRY or not REGISTRY[id_]['trained']:
            raise HTTPException(404, 'Modèle entraîné inconnu')
        try:
            return prepare_model(id_)
        except ModelUnavailable as error:
            raise HTTPException(503, str(error))
        except (ValueError, RuntimeError) as error:
            raise HTTPException(422, str(error))

    def live_evaluation_events(db):
        resources = list(db.scalars(select(Resource).where(*visible()).limit(5001)))
        live = collect(db, resources, window_days=3650)
        resource_map = {resource.id: resource for resource in resources}
        dated = [row for row in live['interactions'] if row.occurred_at]
        if not dated:
            return None, None, None
        earliest = min(row.occurred_at for row in dated)
        earliest = earliest.replace(tzinfo=timezone.utc) if earliest.tzinfo is None else earliest.astimezone(timezone.utc)
        events = []
        for row in dated:
            when = row.occurred_at.replace(tzinfo=timezone.utc) if row.occurred_at.tzinfo is None else row.occurred_at.astimezone(timezone.utc)
            events.append({'user_id': row.user_id, 'item_id': row.resource_id, 'value': row.value, 'day': (when - earliest).days})
        items = [
            {'id': resource.id, 'title': resource.title, 'topic': resource.topic, 'text': document(resource)}
            for resource in sorted(resources, key=lambda r: r.id)
        ]
        days = sorted({row['day'] for row in events})
        cutoff = days[int(len(days) * 0.7)] if days else 0
        return events, items, cutoff

    @app.get('/admin/evaluation')
    def evaluation(k: int = Query(5, ge=1, le=20), source: str = Query('auto', pattern='^(auto|demo|live)$'), user=Depends(admin), db=Depends(db_session)):
        if source in ('auto', 'live'):
            events, items, cutoff = live_evaluation_events(db)
            if events:
                result = evaluate(k=k, events=events, items=items, source='live', cutoff=cutoff)
                if result.get('source') == 'live':
                    return result
        return evaluate(k=k)
