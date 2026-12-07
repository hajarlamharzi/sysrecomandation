# Learning Recsys Lab

Laboratoire pédagogique de recommandation pour ressources d'apprentissage (vidéos, documents, liens).

L'application permet de :
- explorer un catalogue de ressources pédagogiques ;
- recommander des ressources avec plusieurs familles d'algorithmes (chapitres 2 à 7) ;
- comparer les méthodes dans une interface d'administration/laboratoire ;
- suivre les interactions apprenant (ouverture, progression vidéo, feedback) ;
- évaluer les recommandations hors ligne sur des données de démonstration.

> Version actuelle : **v0.5** (pilotage pédagogique / démo locale).

---

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Structure du projet](#structure-du-projet)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Configuration (variables d'environnement)](#configuration-variables-denvironnement)
- [Lancer l'application](#lancer-lapplication)
- [Comptes de démonstration](#comptes-de-démonstration)
- [Utilisation (parcours démo)](#utilisation-parcours-démo)
- [Algorithmes de recommandation](#algorithmes-de-recommandation)
- [Évaluation hors ligne](#évaluation-hors-ligne)
- [Préparation des modèles (optionnel)](#préparation-des-modèles-optionnel)
- [Tests et build](#tests-et-build)
- [API (aperçu)](#api-aperçu)
- [Données, stockage et confidentialité](#données-stockage-et-confidentialité)
- [Limites connues](#limites-connues)
- [Documentation](#documentation)

---

## Fonctionnalités

### Côté apprenant (démo)
- Connexion / déconnexion (session persistante côté navigateur).
- Consultation du catalogue de ressources (recherche, filtre par type, filtre par cours).
- Affichage des recommandations personnalisées ("Pour vous").
- Choix de la méthode de recommandation (méthodes compatibles catalogue réel).
- Page **Algorithmes** dédiée (explication pédagogique : formule, étapes, entrées, limites, essai).
- Ouverture d'une ressource (vidéo / document / lien) avec suivi d'accès.
- Suivi de progression vidéo (sessions, événements, temps de lecture).
- Feedback sur les ressources (note / signal explicite).
- Mise à jour des centres d'intérêt du profil.

### Côté administration
- Tableau de bord admin (contenus, comptes, interactions, algorithmes).
- Gestion des cours (création, édition, archivage/suppression logique).
- Gestion des ressources (création, édition, métadonnées, visibilité).
- Gestion des comptes / participants.
- Consultation des interactions et indicateurs.
- Laboratoire **Algorithmes** (catalogue complet, détails, paramètres, aperçu/recommandation de test, comparaison, code source).
- Évaluation hors ligne (métriques de ranking).
- Préparation du modèle sémantique (si dépendances installées) et préparation des modèles entraînés (démo).

### Recommandation (moteur)
- 28 méthodes exposées dans le registre (dont méthodes réelles catalogue, méthodes de simulation, méthodes entraînées démo).
- Familles couvertes : baselines, contenu, filtrage, kNN, factorisation matricielle, bandits, learning-to-rank, hybride.
- Chapitres pédagogiques 2 à 7 couverts.
- Fallback explicite (ex. popularité) selon les cas (profil vide, modèle absent, etc.).
- Méthodes sémantiques marquées indisponibles tant que les dépendances/modèle ne sont pas installés.

---

## Architecture

Le projet est une application web full-stack :

- **Frontend** (React + Vite + TypeScript) : interface apprenant + interface admin.
- **Backend** (FastAPI + SQLAlchemy) : API REST, authentification, catalogue, tracking, recommandation, évaluation, admin.
- **Base de données** : SQLite en local (par défaut) via SQLAlchemy.
- **Stockage fichiers** : stockage local (et support S3-compatible prévu côté code).

### Flux simplifié

1. L'utilisateur se connecte (`/auth/login`) et le frontend stocke le token.
2. Le frontend charge le profil (`/me`), le catalogue (`/resources`, `/courses`) et les algorithmes (`/algorithms`).
3. Le frontend demande des recommandations (`/recommendations?...`) pour la vue "Pour vous".
4. Les interactions (ouverture, feedback, événements vidéo) sont envoyées au backend.
5. L'admin consulte le laboratoire d'algorithmes et lance des aperçus/évaluations via les endpoints admin.

---

## Stack technique

### Backend
- Python 3.12+
- FastAPI
- SQLAlchemy 2.x
- Pydantic / pydantic-settings
- Uvicorn
- JWT (`python-jose`) + hachage mot de passe (`passlib[bcrypt]`)
- Pytest (tests)

### Frontend
- React 18
- TypeScript
- Vite
- CSS (styles projet)

### Données / ML (selon méthodes)
- NumPy / scikit-learn (selon environnement / méthodes)
- Modèles entraînés sauvegardés localement (démo)
- Méthodes sémantiques optionnelles (`sentence-transformers` non installé par défaut)

---

## Structure du projet

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                 # App FastAPI, auth, routes principales
│   │   ├── recommender_routes.py   # Routes algorithmes/recommandations/admin
│   │   ├── db.py                   # Modèles SQLAlchemy / session DB
│   │   ├── seed.py                 # Données de démo (seed)
│   │   ├── recommenders/           # Algorithmes, registre, service, évaluation
│   │   │   ├── registry.py         # Catalogue des 28 algorithmes
│   │   │   ├── service.py          # Orchestration recommandation
│   │   │   ├── evaluation.py       # Évaluation hors ligne
│   │   │   ├── rules.py            # Filtrage (règles / unseen_popularity)
│   │   │   └── ...                 # content, knn, mf, bandits, ltr, hybrid, etc.
│   │   ├── analytics.py            # Agrégations analytics
│   │   ├── metrics.py              # Calculs métriques
│   │   └── train_models.py         # Préparation/entraînement des modèles démo
│   ├── tests/                      # Tests pytest
│   ├── demo_media/                 # Médias de démo servis localement
│   └── scripts/                    # Scripts utilitaires (smoke/e2e)
├── frontend/
│   ├── src/
│   │   ├── main.tsx                # App principale (accueil, catalogue, reco)
│   │   ├── Admin.tsx               # Interface admin
│   │   ├── Algorithms.tsx          # Page laboratoire algorithmes
│   │   └── api.ts                  # Client API + gestion token
│   ├── vite.config.ts              # Proxy dev (/api, /demo-media, /storage)
│   └── package.json
├── docs/
│   ├── ALGORITHMS.md               # Catalogue des algorithmes
│   ├── DEMO.md                     # Script de démo / vérification
│   └── ...
├── compose.yaml                    # Docker compose (si utilisé)
├── pyproject.toml                  # Dépendances/config Python
└── README.md
```

---

## Prérequis

- **Python** 3.12+ (recommandé)
- **Node.js** 18+ (ou version récente compatible Vite)
- **npm**
- (Optionnel) Git

---

## Installation

### 1) Cloner le dépôt

```bash
git clone https://github.com/hajarlamharzi/sysrecomandation.git
cd sysrecomandation
```

### 2) Backend (environnement Python)

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

#### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 3) Frontend

```bash
cd frontend
npm install
```

---

## Configuration (variables d'environnement)

Le backend lit ses paramètres via variables d'environnement (préfixe `APP_`) et certaines variables utilisées au démarrage.

### Variables utiles (démo locale)

- `APP_SECRET_KEY` : clé secrète JWT (à changer hors démo)
- `APP_DATABASE_URL` : URL SQLAlchemy (par défaut SQLite locale)
- `APP_STORAGE_BACKEND` : `local` (par défaut) ou `s3`
- `APP_LOCAL_STORAGE_PATH` : dossier de stockage local
- `APP_PUBLIC_BASE_URL` : URL publique backend (utile pour liens absolus)
- `APP_DEMO_EMAIL` / `APP_DEMO_PASSWORD` : compte démo apprenant (seed)
- `APP_ADMIN_EMAIL` / `APP_ADMIN_PASSWORD` : compte admin (seed)
- `APP_CORS_ORIGINS` : origines CORS autorisées

Exemple (PowerShell, session courante) :

```powershell
$env:APP_DATABASE_URL="sqlite:///./learning.db"
$env:APP_SECRET_KEY="change-me"
$env:APP_PUBLIC_BASE_URL="http://127.0.0.1:8000"
$env:APP_DEMO_EMAIL="demo@example.com"
$env:APP_DEMO_PASSWORD="change-this-demo-password"
$env:APP_ADMIN_EMAIL="admin@example.com"
$env:APP_ADMIN_PASSWORD="change-this-admin-password"
```

> En pratique, le projet peut aussi être lancé en définissant `DEMO_*` / `ADMIN_*` dans la commande de démarrage selon votre workflow local.

---

## Lancer l'application

### Option A — Lancement local (recommandé pour développement)

#### 1. Démarrer le backend

Depuis le dossier `backend/` :

```powershell
$env:DEMO_EMAIL="demo@example.com"
$env:DEMO_PASSWORD="change-this-demo-password"
$env:ADMIN_EMAIL="admin@example.com"
$env:ADMIN_PASSWORD="change-this-admin-password"
$env:PYTHONIOENCODING="utf-8"
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend disponible sur : `http://127.0.0.1:8000`

#### 2. Démarrer le frontend

Depuis le dossier `frontend/` :

```bash
npm run dev -- --host 127.0.0.1 --port 5173
```

Frontend disponible sur : `http://127.0.0.1:5173`

> Le proxy Vite redirige `/api`, `/demo-media` et `/storage` vers le backend en développement.

### Option B — Docker Compose

Un fichier `compose.yaml` est présent. Selon votre environnement, adaptez les variables et volumes avant exécution.

```bash
docker compose up --build
```

---

## Comptes de démonstration

Comptes seedés (démo locale) :

- **Admin**
  - Email : `admin@example.com`
  - Mot de passe : `change-this-admin-password`
- **Apprenant (démo)**
  - Email : `demo@example.com`
  - Mot de passe : `change-this-demo-password`

> Changez ces identifiants/mots de passe pour tout usage hors démo locale.

---

## Utilisation (parcours démo)

### Parcours apprenant
1. Ouvrir `http://127.0.0.1:5173/`
2. Se connecter avec le compte démo
3. Explorer le catalogue (recherche / filtres)
4. Consulter la section **"Pour vous"**
5. Changer la méthode de recommandation
6. Ouvrir une ressource (vidéo/document)
7. Ouvrir la page **Algorithmes** (menu gauche) pour voir les explications

### Parcours admin
1. Se connecter avec le compte admin
2. Ouvrir **Administration**
3. Onglet **Contenus et comptes** : gérer cours/ressources/comptes
4. Onglet **Interactions** : consulter l'activité
5. Onglet **Algorithmes** : explorer le catalogue, lancer un essai, comparer les méthodes, voir l'évaluation

---

## Algorithmes de recommandation

Le registre expose **28 algorithmes** (v0.5), organisés par familles :

- **Baselines** : popularité, tendance, co-visitation, etc.
- **Contenu** : TF-IDF, similarité contenu, profil utilisateur, MMR, etc.
- **Filtrage** : `rule_profile`, `unseen_popularity`
- **Filtrage collaboratif / voisinage** : User-KNN, Item-KNN
- **Factorisation matricielle** : SVD/ALS/MF (selon variantes disponibles)
- **Bandits** : UCB, Thompson Sampling, LinUCB (selon registre)
- **Learning-to-rank** : BPR / WARP / LambdaMART (variantes démo)
- **Hybrides** : combinaisons contenu/collaboratif/popularité

### Points importants

- Les méthodes proposées au profil apprenant sont filtrées (compatibilité catalogue réel).
- Certaines méthodes sont **admin/démo uniquement** (simulation ou modèles entraînés).
- Les méthodes sémantiques (`embeddings`, `embeddings_mmr`, `hybrid_content_mmr`) peuvent être **indisponibles** si les dépendances/modèle ne sont pas installés.
- Les résultats de démo sont affichés avec un avertissement "données de démonstration" dans l'interface admin/labo.

Pour le détail complet (formules, entrées, limites) : voir [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md).

---

## Évaluation hors ligne

L'application inclut une évaluation hors ligne (démo) avec :

- séparation temporelle (train/test)
- calcul de métriques de ranking (ex. Precision@K, Recall@K, NDCG@K)
- comparaison sur la même population / mêmes candidats (selon configuration de l'évaluation)

L'évaluation est accessible depuis l'interface admin (onglet Algorithmes / panneau évaluation).

> Les résultats sont des résultats **de démonstration** sur données synthétiques/seedées (pas un benchmark production).

---

## Préparation des modèles (optionnel)

### Lister les modèles entraînables

Depuis `backend/` :

```powershell
..\.venv\Scripts\python.exe -m app.train_models --list
```

### Préparer tous les modèles démo

```powershell
..\.venv\Scripts\python.exe -m app.train_models --all
```

### Modèle sémantique (optionnel)

Les méthodes sémantiques nécessitent les dépendances correspondantes (ex. `sentence-transformers`) et le téléchargement/préparation du modèle.
Sans cela, elles restent visibles comme indisponibles (état `not_installed` / erreur contrôlée).

---

## Tests et build

### Tests backend (pytest)

Depuis `backend/` :

```powershell
$env:PYTHONIOENCODING="utf-8"
..\.venv\Scripts\python.exe -m pytest -q
```

### Build frontend

Depuis `frontend/` :

```bash
npm run build
```

---

## API (aperçu)

Quelques endpoints utiles :

### Public / auth
- `GET /health` — état du service
- `POST /auth/login` — connexion
- `POST /auth/logout` — déconnexion
- `GET /me` — profil utilisateur courant

### Catalogue / apprenant
- `GET /courses`
- `GET /resources`
- `GET /resources/{id}`
- `GET /recommendations?algorithm=...&limit=...`
- `GET /algorithms` — méthodes visibles côté apprenant
- `GET /algorithms/{id}` — détail d'une méthode (lecture)
- `POST /algorithms/{id}/preview` — essai de recommandation

### Admin (auth admin requise)
- `GET /admin/algorithms`
- `GET /admin/algorithms/{id}`
- `POST /admin/algorithms/{id}/preview`
- `GET /admin/evaluation`
- `POST /admin/semantic-model/prepare`
- `POST /admin/recommender-models/prepare`
- routes de gestion cours/ressources/utilisateurs/interactions

> La liste complète évolue avec le projet ; se référer au code backend (`backend/app/main.py`, `backend/app/recommender_routes.py`).

---

## Données, stockage et confidentialité

- Base locale par défaut : SQLite (`backend/learning.db` en local selon config).
- Les médias de démo peuvent être servis localement (`/demo-media`) ou via URLs externes de démonstration.
- Le suivi d'interactions (ouvertures, sessions vidéo, feedback) est enregistré pour la démo/évaluation.
- Ne pas committer de fichiers sensibles (`.env`, bases locales, dumps SQL contenant des données réelles).

---

## Limites connues

- Projet en mode **démo/pilote pédagogique** (pas prêt production).
- Données de démonstration seedées (pas un dataset réel).
- Méthodes sémantiques non disponibles sans installation/préparation du modèle.
- Certaines méthodes sont volontairement "démo only" (simulation / entraînement sur données de démonstration).
- Pas de suite E2E navigateur complète automatisée dans ce dépôt (tests backend + build frontend principalement).

---

## Documentation

- [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md) — catalogue et description des algorithmes
- [`docs/DEMO.md`](docs/DEMO.md) — script de démonstration / vérification
- [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) — notes de développement
- [`docs/DEPLOYMENT_DOCKER.md`](docs/DEPLOYMENT_DOCKER.md) — notes Docker

---

## Licence

Aucune licence explicite n'est définie dans ce dépôt pour le moment (ajouter un fichier `LICENSE` si nécessaire).
