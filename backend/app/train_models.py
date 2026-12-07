"""Reproducible command to prepare the demonstration models.

Usage (from backend/):

    python -m app.train_models --list
    python -m app.train_models --all
    python -m app.train_models mf_sgd bpr_mf warp lambdamart
"""

import argparse
import sys

from .recommenders.model_store import TRAINED, prepare, statuses


def _force_utf8_output():
    """Avoid UnicodeEncodeError on Windows consoles using a legacy code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if reconfigure is not None:
            try:
                reconfigure(encoding='utf-8')
            except (ValueError, OSError):
                pass


def main(argv=None):
    _force_utf8_output()
    parser = argparse.ArgumentParser(description='Préparer les modèles de démonstration')
    parser.add_argument('models', nargs='*', help='Identifiants des modèles à préparer')
    parser.add_argument('--all', action='store_true', help='Préparer tous les modèles')
    parser.add_argument('--list', action='store_true', help='Afficher l’état des modèles')
    args = parser.parse_args(argv)
    if args.list:
        for id_, state in statuses().items():
            detail = state.get('artifact', '') if state['state'] == 'ready' else state.get('command', '')
            print(f"{id_:14} {state['state']:14} {detail}")
        return 0
    selected = list(TRAINED) if args.all else args.models
    if not selected:
        parser.print_help()
        return 2
    unknown = [id_ for id_ in selected if id_ not in TRAINED]
    if unknown:
        print('Modèle inconnu : ' + ', '.join(unknown), file=sys.stderr)
        return 2
    for id_ in selected:
        print(f'Préparation de {id_}…')
        state = prepare(id_)
        print(f"  état={state['state']} artefact={state.get('artifact')}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
