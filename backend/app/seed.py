import os
import uuid
from pathlib import Path

from sqlalchemy import select
from pwdlib import PasswordHash

from .db import Resource, User

# Demo media is served locally so the pilot works without external downloads.
RESOURCES = [
    ('video-1', 'Observer une vidéo, comprendre les signaux', 'Vidéo de démonstration : utilisez lecture, pause et retours arrière pour explorer la collecte.', 'Analyse des interactions', 'Débutant', 'video', 10.026667, '/demo-media/demo-video-1.mp4', ['interactions', 'vidéo', 'engagement']),
    ('video-2', 'Expérimenter les parcours de lecture', 'Deuxième média de démonstration pour comparer les sessions et les recommandations.', 'Expérimentation', 'Débutant', 'video', 5.055, '/demo-media/demo-video-2.mp4', ['expérience', 'vidéo', 'parcours']),
    ('file-1', 'Introduction aux systèmes de recommandation', 'Document de démonstration local sur le filtrage collaboratif et les méthodes basées sur le contenu.', 'Recommandation', 'Intermédiaire', 'file', 0, '/demo-media/demo-document.pdf', ['recommandation', 'collaboratif', 'évaluation']),
]

# Older installations still point at these public URLs. Only untouched demo
# rows are upgraded, so administrator-imported content is never overwritten.
LEGACY_URLS = {
    'video-1': 'https://storage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4',
    'video-2': 'https://storage.googleapis.com/gtv-videos-bucket/sample/ElephantsDream.mp4',
    'file-1': 'https://files.grouplens.org/papers/GroupLens-1994.pdf',
}


def seed(db):
    email, password = os.getenv('DEMO_EMAIL'), os.getenv('DEMO_PASSWORD')
    if email and password and not db.scalar(select(User).where(User.email == email.lower())):
        if len(password) < 12:
            raise ValueError('DEMO_PASSWORD doit contenir au moins 12 caractères')
        db.add(User(id=str(uuid.uuid4()), email=email.lower(), password_hash=PasswordHash.recommended().hash(password), interests=[]))
    for id_, title, description, topic, level, kind, duration, url, tags in RESOURCES:
        row = db.get(Resource, id_)
        if not row:
            db.add(Resource(id=id_, title=title, description=description, topic=topic, level=level, kind=kind, duration=duration, url=url, tags=tags))
        elif row.url == LEGACY_URLS.get(id_):
            # Upgrade to local demo media only when the local file is actually present.
            local = Path(__file__).resolve().parents[1] / 'demo_media' / Path(url).name
            if local.exists():
                row.url, row.duration, row.description = url, duration, description
        elif row.url == url:
            # Self-heal: if local demo file is missing, fall back to legacy public URL.
            local = Path(__file__).resolve().parents[1] / 'demo_media' / Path(url).name
            legacy = LEGACY_URLS.get(id_)
            if not local.exists() and legacy:
                row.url = legacy
    db.commit()

    admin_email, admin_password = os.getenv('ADMIN_EMAIL'), os.getenv('ADMIN_PASSWORD')
    if admin_email and admin_password:
        if len(admin_password) < 12:
            raise ValueError('ADMIN_PASSWORD doit contenir au moins 12 caractères')
        admin = db.scalar(select(User).where(User.email == admin_email.lower()))
        if not admin:
            admin = User(id=str(uuid.uuid4()), email=admin_email.lower(), password_hash=PasswordHash.recommended().hash(admin_password), interests=[], role='admin')
            db.add(admin)
        admin.role = 'admin'
        db.commit()
