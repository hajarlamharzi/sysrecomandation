"""Persistent artefacts for the trained demonstration models.

A model is never silently replaced by another method. If an artefact is missing,
:class:`ModelUnavailable` explains how to prepare it, and the administration
shows ``À préparer``. The same command is available outside the web app:

    python -m app.train_models --all
"""

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from .base import ModelUnavailable
from .ltr import lightgbm_available, load_booster, train_lambdamart
from .training import train_bpr, train_explicit_als, train_explicit_sgd, train_implicit_als, train_svd, train_warp

TRAINED = ('mf_sgd', 'mf_als', 'als_implicit', 'svd_truncated', 'bpr_mf', 'warp', 'lambdamart')
TRAINERS = {
    'mf_sgd': lambda: train_explicit_sgd(),
    'mf_als': lambda: train_explicit_als(),
    'als_implicit': lambda: train_implicit_als(),
    'svd_truncated': lambda: train_svd(),
    'bpr_mf': lambda: train_bpr(),
    'warp': lambda: train_warp(),
    'lambdamart': lambda: train_lambdamart(),
}
COMMANDS = {id_: f'python -m app.train_models {id_}' for id_ in TRAINED}
lock = threading.RLock()
cache = {}


def model_dir():
    return Path(os.getenv('MODEL_DIR', Path(__file__).resolve().parents[2] / 'models'))


def artifact(id_):
    suffix = '.txt' if id_ == 'lambdamart' else '.json'
    return model_dir() / f'{id_}{suffix}'


def metadata_path(id_):
    return model_dir() / f'{id_}.json'


def clear_cache():
    with lock:
        cache.clear()


def status(id_):
    result = {
        'state': 'not_prepared',
        'algorithm': id_,
        'dataset': 'demo',
        'dataset_origin': 'synthetic pedagogical ratings (DEMO_RATINGS)',
        'command': COMMANDS.get(id_, ''),
        'artifact': str(artifact(id_)),
    }
    if id_ == 'lambdamart' and not lightgbm_available():
        result['state'] = 'not_installed'
        result['error'] = 'LightGBM est nécessaire pour LambdaMART. Installer lightgbm puis préparer le modèle.'
    path = artifact(id_)
    meta_path = metadata_path(id_)
    if path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            result.update({key: value for key, value in meta.items() if key not in ('model_text',)})
            result['state'] = 'ready'
        except (OSError, ValueError):
            result['state'] = 'error'
            result['error'] = 'Artefact illisible : relancer la préparation.'
    return result


def prepare(id_):
    if id_ not in TRAINERS:
        raise ValueError('Modèle inconnu')
    if id_ == 'lambdamart' and not lightgbm_available():
        raise ModelUnavailable('LightGBM n’est pas installé : installer lightgbm puis relancer la préparation')
    with lock:
        meta = TRAINERS[id_]()
        model_text = meta.pop('model_text', None)
        model_dir().mkdir(parents=True, exist_ok=True)
        if model_text is not None:
            artifact(id_).write_text(model_text, encoding='utf-8')
        meta.update({
            'state': 'ready',
            'algorithm': id_,
            'dataset': 'demo',
            'dataset_origin': 'synthetic pedagogical ratings (DEMO_RATINGS), clearly labelled in the UI',
            'created_at': datetime.now(timezone.utc).isoformat(),
            'artifact': str(artifact(id_)),
        })
        metadata_path(id_).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        cache.pop(id_, None)
    return status(id_)


def load(id_):
    if id_ not in TRAINED:
        raise ValueError('Modèle inconnu')
    with lock:
        if id_ in cache:
            return cache[id_]
        state = status(id_)
        if state['state'] != 'ready':
            raise ModelUnavailable(f"Le modèle {id_} doit être préparé : {COMMANDS.get(id_, '')}")
        meta = json.loads(metadata_path(id_).read_text(encoding='utf-8'))
        if id_ == 'lambdamart':
            meta['booster'] = load_booster(artifact(id_).read_text(encoding='utf-8'))
        cache[id_] = meta
        return meta


def statuses():
    return {id_: status(id_) for id_ in TRAINED}
