# Learning Recsys Lab

Laboratoire p?dagogique de recommandation pour ressources d'apprentissage (vid?os, documents, liens).

L'application permet de :
- explorer un catalogue de ressources p?dagogiques ;
- recommander des ressources avec plusieurs familles d'algorithmes (chapitres 2 ? 7) ;
- comparer les m?thodes dans une interface d'administration/laboratoire ;
- suivre les interactions apprenant (ouverture, progression vid?o, feedback) ;
- ?valuer les recommandations hors ligne sur des donn?es de d?monstration.

> Version actuelle : **v0.5** (pilotage p?dagogique / d?mo locale).

---

## Sommaire

- [Fonctionnalit?s](#fonctionnalit?s)
- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Structure du projet](#structure-du-projet)
- [Pr?requis](#pr?requis)
- [Installation](#installation)
- [Configuration (variables d?environnement)](#configuration-variables-denvironnement)
- [Lancer l?application](#lancer-lapplication)
- [Comptes de d?monstration](#comptes-de-d?monstration)
- [Utilisation (parcours d?mo)](#utilisation-parcours-d?mo)
- [Algorithmes de recommandation](#algorithmes-de-recommandation)
- [?valuation hors ligne](#?valuation-hors-ligne)
- [Pr?paration des mod?les (optionnel)](#pr?paration-des-mod?les-optionnel)
- [Tests et build](#tests-et-build)
- [API (aper?u)](#api-aper?u)
- [Donn?es, stockage et confidentialit?](#donn?es-stockage-et-confidentialit?)
- [Limites connues](#limites-connues)
- [Documentation](#documentation)

---

## Fonctionnalit?s

### C?t? apprenant (d?mo)
- Connexion / d?connexion (session persistante c?t? navigateur).
- Consultation du catalogue de ressources (recherche, filtre par type, filtre par cours).
- Affichage des recommandations personnalis?es ("Pour vous").
- Choix de la m?thode de recommandation (m?thodes compatibles catalogue r?el).
- Page **Algorithmes** d?di?e (explication p?dagogique : formule, ?tapes, entr?es, limites, essai).
- Ouverture d'une ressource (vid?o / document / lien) avec suivi d'acc?s.
- Suivi de progression vid?o (sessions, ?v?nements, temps de lecture).
- Feedback sur les ressources (note / signal explicite).
- Mise ? jour des centres d?int?r?t du profil.

### C?t? administration
- Tableau de bord admin (contenus, comptes, interactions, algorithmes).
- Gestion des cours (cr?ation, ?dition, archivage/suppression logique).
- Gestion des ressources (cr?ation, ?dition, m?tadonn?es, visibilit?).
- Gestion des comptes / participants.
- Consultation des interactions et indicateurs.
- Laboratoire **Algorithmes** (catalogue complet, d?tails, param?tres, aper?u/recommandation de test, comparaison, code source).
- ?valuation hors ligne (m?triques de ranking).
- Pr?paration du mod?le s?mantique (si d?pendances install?es) et pr?paration des mod?les entra?n?s (d?mo).

### Recommandation (moteur)
- 28 m?thodes expos?es dans le registre (dont m?thodes r?elles catalogue, m?thodes de simulation, m?thodes entra?n?es d?mo).
- Familles couvertes : baselines, contenu, filtrage, kNN, factorisation matricielle, bandits, learning-to-rank, hybride.
- Chapitres p?dagogiques 2 ? 7 couverts.
- Fallback explicite (ex. popularit?) selon les cas (profil vide, mod?le absent, etc.).
- M?thodes s?mantiques marqu?es indisponibles tant que les d?pendances/mod?le ne sont pas install?s.

---

## Architecture

Le projet est une application web full-stack :

- **Frontend** (React + Vite + TypeScript) : interface apprenant + interface admin.
- **Backend** (FastAPI + SQLAlchemy) : API REST, authentification, catalogue, tracking, recommandation, ?valuation, admin.
- **Base de donn?es** : SQLite en local (par d?faut) via SQLAlchemy.
- **Stockage fichiers** : stockage local (et support S3-compatible pr?vu c?t? code).

### Flux simplifi?

1. L'utilisateur se connecte (`/auth/login`) et le frontend stocke le token.
2. Le frontend charge le profil (`/me`), le catalogue (`/resources`, `/courses`) et les algorithmes (`/algorithms`).
3. Le frontend demande des recommandations (`/recommendations?...`) pour la vue "Pour vous".
4. Les interactions (ouverture, feedback, ?v?nements vid?o) sont envoy?es au backend.
5. L'admin consulte le laboratoire d'algorithmes et lance des aper?us/?valuations via les endpoints admin.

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

### Donn?es / ML (selon m?thodes)
- NumPy / scikit-learn (selon environnement / m?thodes)
- Mod?les entra?n?s sauvegard?s localement (d?mo)
- M?thodes s?mantiques optionnelles (`sentence-transformers` non install? par d?faut)

---

## Structure du projet

```text
.
??? backend/
?   ??? app/
?   ?   ??? main.py                 # App FastAPI, auth, routes principales
?   ?   ??? recommender_routes.py   # Routes algorithmes/recommandations/admin
?   ?   ??? db.py                   # Mod?les SQLAlchemy / session DB
?   ?   ??? seed.py                 # Donn?es de d?mo (seed)
?   ?   ??? recommenders/           # Algorithmes, registre, service, ?valuation
?   ?   ?   ??? registry.py         # Catalogue des 28 algorithmes
?   ?   ?   ??? service.py          # Orchestration recommandation
?   ?   ?   ??? evaluation.py       # ?valuation hors ligne
?   ?   ?   ??? rules.py            # Filtrage (r?gles / unseen_popularity)
?   ?   ?   ??? ...                 # content, knn, mf, bandits, ltr, hybrid, etc.
?   ?   ??? analytics.py            # Agr?gations analytics
?   ?   ??? metrics.py              # Calculs m?triques
?   ?   ??? train_models.py         # Pr?paration/entra?nement des mod?les d?mo
?   ??? tests/                      # Tests pytest
?   ??? demo_media/                 # M?dias de d?mo servis localement
?   ??? scripts/                    # Scripts utilitaires (smoke/e2e)
??? frontend/
?   ??? src/
?   ?   ??? main.tsx                # App principale (accueil, catalogue, reco)
?   ?   ??? Admin.tsx               # Interface admin
?   ?   ??? Algorithms.tsx          # Page laboratoire algorithmes
?   ?   ??? api.ts                  # Client API + gestion token
?   ??? vite.config.ts              # Proxy dev (/api, /demo-media, /storage)
?   ??? package.json
??? docs/
?   ??? ALGORITHMS.md               # Catalogue des algorithmes
?   ??? DEMO.md                     # Script de d?mo / v?rification
?   ??? ...
??? compose.yaml                    # Docker compose (si utilis?)
??? pyproject.toml                  # D?pendances/config Python
??? README.md
```

---

## Pr?requis

- **Python** 3.12+ (recommand?)
- **Node.js** 18+ (ou version r?cente compatible Vite)
- **npm**
- (Optionnel) Git

---

## Installation

### 1) Cloner le d?p?t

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

## Configuration (variables d?environnement)

Le backend lit ses param?tres via variables d?environnement (pr?fixe `APP_`) et certaines variables utilis?es au d?marrage.

### Variables utiles (d?mo locale)

- `APP_SECRET_KEY` : cl? secr?te JWT (? changer hors d?mo)
- `APP_DATABASE_URL` : URL SQLAlchemy (par d?faut SQLite locale)
- `APP_STORAGE_BACKEND` : `local` (par d?faut) ou `s3`
- `APP_LOCAL_STORAGE_PATH` : dossier de stockage local
- `APP_PUBLIC_BASE_URL` : URL publique backend (utile pour liens absolus)
- `APP_DEMO_EMAIL` / `APP_DEMO_PASSWORD` : compte d?mo apprenant (seed)
- `APP_ADMIN_EMAIL` / `APP_ADMIN_PASSWORD` : compte admin (seed)
- `APP_CORS_ORIGINS` : origines CORS autoris?es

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

> En pratique, le projet peut aussi ?tre lanc? en d?finissant `DEMO_*` / `ADMIN_*` dans la commande de d?marrage selon votre workflow local.

---

## Lancer l?application

### Option A ? Lancement local (recommand? pour d?veloppement)

#### 1. D?marrer le backend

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

#### 2. D?marrer le frontend

Depuis le dossier `frontend/` :

```bash
npm run dev -- --host 127.0.0.1 --port 5173
```

Frontend disponible sur : `http://127.0.0.1:5173`

> Le proxy Vite redirige `/api`, `/demo-media` et `/storage` vers le backend en d?veloppement.

### Option B ? Docker Compose

Un fichier `compose.yaml` est pr?sent. Selon votre environnement, adaptez les variables et volumes avant ex?cution.

```bash
docker compose up --build
```

---

## Comptes de d?monstration

Comptes seed?s (d?mo locale) :

- **Admin**
  - Email : `admin@example.com`
  - Mot de passe : `change-this-admin-password`
- **Apprenant (d?mo)**
  - Email : `demo@example.com`
  - Mot de passe : `change-this-demo-password`

> Changez ces identifiants/mots de passe pour tout usage hors d?mo locale.

---

## Utilisation (parcours d?mo)

### Parcours apprenant
1. Ouvrir `http://127.0.0.1:5173/`
2. Se connecter avec le compte d?mo
3. Explorer le catalogue (recherche / filtres)
4. Consulter la section **"Pour vous"**
5. Changer la m?thode de recommandation
6. Ouvrir une ressource (vid?o/document)
7. Ouvrir la page **Algorithmes** (menu gauche) pour voir les explications

### Parcours admin
1. Se connecter avec le compte admin
2. Ouvrir **Administration**
3. Onglet **Contenus et comptes** : g?rer cours/ressources/comptes
4. Onglet **Interactions** : consulter l'activit?
5. Onglet **Algorithmes** : explorer le catalogue, lancer un essai, comparer les m?thodes, voir l'?valuation

---

## Algorithmes de recommandation

Le registre expose **28 algorithmes** (v0.5), organis?s par familles :

- **Baselines** : popularit?, tendance, co-visitation, etc.
- **Contenu** : TF-IDF, similarit? contenu, profil utilisateur, MMR, etc.
- **Filtrage** : `rule_profile`, `unseen_popularity`
- **Filtrage collaboratif / voisinage** : User-KNN, Item-KNN
- **Factorisation matricielle** : SVD/ALS/MF (selon variantes disponibles)
- **Bandits** : UCB, Thompson Sampling, LinUCB (selon registre)
- **Learning-to-rank** : BPR / WARP / LambdaMART (variantes d?mo)
- **Hybrides** : combinaisons contenu/collaboratif/popularit?

### Points importants

- Les m?thodes propos?es au profil apprenant sont filtr?es (compatibilit? catalogue r?el).
- Certaines m?thodes sont **admin/d?mo uniquement** (simulation ou mod?les entra?n?s).
- Les m?thodes s?mantiques (`embeddings`, `embeddings_mmr`, `hybrid_content_mmr`) peuvent ?tre **indisponibles** si les d?pendances/mod?le ne sont pas install?s.
- Les r?sultats de d?mo sont affich?s avec un avertissement "donn?es de d?monstration" dans l'interface admin/labo.

Pour le d?tail complet (formules, entr?es, limites) : voir [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md).

---

## ?valuation hors ligne

L'application inclut une ?valuation hors ligne (d?mo) avec :

- s?paration temporelle (train/test)
- calcul de m?triques de ranking (ex. Precision@K, Recall@K, NDCG@K)
- comparaison sur la m?me population / m?mes candidats (selon configuration de l'?valuation)

L'?valuation est accessible depuis l'interface admin (onglet Algorithmes / panneau ?valuation).

> Les r?sultats sont des r?sultats **de d?monstration** sur donn?es synth?tiques/seed?es (pas un benchmark production).

---

## Pr?paration des mod?les (optionnel)

### Lister les mod?les entra?nables

Depuis `backend/` :

```powershell
..\.venv\Scripts\python.exe -m app.train_models --list
```

### Pr?parer tous les mod?les d?mo

```powershell
..\.venv\Scripts\python.exe -m app.train_models --all
```

### Mod?le s?mantique (optionnel)

Les m?thodes s?mantiques n?cessitent les d?pendances correspondantes (ex. `sentence-transformers`) et le t?l?chargement/pr?paration du mod?le.
Sans cela, elles restent visibles comme indisponibles (?tat `not_installed` / erreur contr?l?e).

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

## API (aper?u)

Quelques endpoints utiles :

### Public / auth
- `GET /health` ? ?tat du service
- `POST /auth/login` ? connexion
- `POST /auth/logout` ? d?connexion
- `GET /me` ? profil utilisateur courant

### Catalogue / apprenant
- `GET /courses`
- `GET /resources`
- `GET /resources/{id}`
- `GET /recommendations?algorithm=...&limit=...`
- `GET /algorithms` ? m?thodes visibles c?t? apprenant
- `GET /algorithms/{id}` ? d?tail d?une m?thode (lecture)
- `POST /algorithms/{id}/preview` ? essai de recommandation

### Admin (auth admin requise)
- `GET /admin/algorithms`
- `GET /admin/algorithms/{id}`
- `POST /admin/algorithms/{id}/preview`
- `GET /admin/evaluation`
- `POST /admin/semantic-model/prepare`
- `POST /admin/recommender-models/prepare`
- routes de gestion cours/ressources/utilisateurs/interactions

> La liste compl?te ?volue avec le projet ; se r?f?rer au code backend (`backend/app/main.py`, `backend/app/recommender_routes.py`).

---

## Donn?es, stockage et confidentialit?

- Base locale par d?faut : SQLite (`backend/learning.db` en local selon config).
- Les m?dias de d?mo peuvent ?tre servis localement (`/demo-media`) ou via URLs externes de d?monstration.
- Le suivi d'interactions (ouvertures, sessions vid?o, feedback) est enregistr? pour la d?mo/?valuation.
- Ne pas committer de fichiers sensibles (`.env`, bases locales, dumps SQL contenant des donn?es r?elles).

---

## Limites connues

- Projet en mode **d?mo/pilote p?dagogique** (pas pr?t production).
- Donn?es de d?monstration seed?es (pas un dataset r?el).
- M?thodes s?mantiques non disponibles sans installation/pr?paration du mod?le.
- Certaines m?thodes sont volontairement "d?mo only" (simulation / entra?nement sur donn?es de d?monstration).
- Pas de suite E2E navigateur compl?te automatis?e dans ce d?p?t (tests backend + build frontend principalement).

---

## Documentation

- [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md) ? catalogue et description des algorithmes
- [`docs/DEMO.md`](docs/DEMO.md) ? script de d?monstration / v?rification
- [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) ? notes de d?veloppement
- [`docs/DEPLOYMENT_DOCKER.md`](docs/DEPLOYMENT_DOCKER.md) ? notes Docker

---

## Licence

Aucune licence explicite n'est d?finie dans ce d?p?t pour le moment (ajouter un fichier `LICENSE` si n?cessaire).
