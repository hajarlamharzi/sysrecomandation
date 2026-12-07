# Démarrer la version 0.5

Cette page décrit le démarrage local, les vérifications et l’historique des tranches. La version actuelle ajoute le laboratoire d’algorithmes des chapitres 2 à 7 : 26 méthodes, sept modèles entraînés, préparation explicite des artefacts et évaluation hors ligne. Voir [ALGORITHMS.md](ALGORITHMS.md) pour le catalogue et [DEMO.md](DEMO.md) pour le script de soutenance.

## Avec Docker Compose

Prérequis : Docker avec Compose, Git et ports locaux disponibles.

```sh
git clone https://github.com/benlahmar/elearning.git
cd elearning
cp .env.example .env
# Modifiez les mots de passe dans .env avant de partager l’environnement.
docker compose up --build
```

Ouvrir http://localhost:8013. Utiliser DEMO_EMAIL et DEMO_PASSWORD de `.env` pour se connecter. Le compte est créé uniquement s’il n’existe pas déjà. Modifier la variable ne modifie pas le mot de passe d’un compte existant. Le volume PostgreSQL conserve les utilisateurs et les événements après redémarrage.

Ce démarrage vise un pilote local. Le port web est lié à 127.0.0.1 ; ni PostgreSQL ni l’API ne sont exposés sur l’hôte.

## Sans Docker

Backend (Python 3.12) :

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r backend/requirements-dev.txt
export DEMO_EMAIL=demo@example.com
export DEMO_PASSWORD=change-this-demo-password
cd backend
uvicorn app.main:app --reload --host 127.0.0.1
```

SQLite est utilisé uniquement comme solution locale par défaut. Pour PostgreSQL, définir DATABASE_URL au format `postgresql+psycopg://user:password@host:5432/database`. Encoder les caractères spéciaux du mot de passe dans cette URL.

Dans un deuxième terminal (Node 22+) :

```sh
cd frontend
npm ci
npm run dev
```

Ouvrir l’URL affichée par Vite. Le proxy `/api` évite les configurations CORS divergentes. Documentation API : http://127.0.0.1:8000/docs.

## Vérifications

```sh
cd backend
../.venv/bin/python -m pytest -q        # Linux/macOS
..\.venv\Scripts\python.exe -m pytest -q  # Windows PowerShell
../.venv/bin/python -m app.train_models --list
cd ../frontend
npm test
npm run build
```

Les tests API utilisent une base SQLite temporaire et couvrent déduplication, contrôle des sessions, validation, déconnexion et calcul de couverture. Vérifier aussi le démarrage PostgreSQL via Compose avant déploiement.

Vérifications effectuées pour cette tranche : 7 tests API, 3 tests d’intervalles navigateur, compilation TypeScript et build Vite ; construction des deux images et démarrage Compose ; contrôle HTTP à travers Nginx avec connexion, catalogue, création de session, ingestion, déduplication et couverture sur PostgreSQL. Pas encore de vérification visuelle ni de test de lecture vidéo automatisé dans un navigateur.

Pour la version 0.5, les vérifications courantes sont détaillées dans la section [Version 0.5](#version-05) et dans le [rapport de vérification](DEMO.md#rapport-de-vérification).

Scénario manuel : connexion → ouvrir une vidéo → lire → pause → saut en avant → retour arrière → vérifier la couverture → fermer/réouvrir pour reprendre → modifier les intérêts → comparer les deux méthodes de recommandation → se déconnecter.

## Version 0.2 : administration et contenus privés

- Connexion administrateur via ADMIN_EMAIL et ADMIN_PASSWORD (12 caractères minimum), puis bouton Administration dans la barre latérale.
- Création/modification/archivage des cours et ressources ; les archives conservent les événements existants.
- Import de MP4/PDF limité à 200 Mo, en flux, avec contrôle du type et de la signature de fichier. La durée du MP4 est lue dans le navigateur et reste une métadonnée fournie par l’administrateur ; ce contrôle ne remplace pas un transcodage ou une analyse antivirus.
- Création de comptes apprenants avec mot de passe initial ; seuls les administrateurs accèdent aux routes /admin.
- MinIO (construit depuis son dépôt officiel, version RELEASE.2025-09-07T16-13-09Z, commit 07c3a429bfed433e49018cb0f78a52145d4bedeb, licence AGPL-3.0 : https://github.com/minio/minio) conserve les fichiers dans un bucket privé. L’API délivre une URL signée pour 5 minutes après authentification et vérification de l’archivage. Une URL déjà délivrée reste valable jusqu’à son expiration. Le lecteur tente de renouveler une URL signée devenue invalide en conservant la position.
- Les URLs de médias ne sont pas conservées en base ; seuls les identifiants d’objets le sont. Les médias de démonstration sont servis localement depuis `frontend/public/demo-media` pour fonctionner sans accès externe.
- Migrations Alembic exécutées au démarrage d’une instance API. La base v0.1 connue est reprise automatiquement, sans réinitialisation. Voir [la mise à jour](UPGRADE.md).

Configuration locale : WEB_PORT=8013, POSTGRES_IMAGE=postgres:17-alpine, S3_PUBLIC_ENDPOINT=http://localhost:9010. Ne pas utiliser minio:9000 comme endpoint public : ce nom appartient au réseau Docker, pas au navigateur. Le port 9010 est lié à la boucle locale ; adapter l’adresse et l’exposition réseau pour un accès depuis une autre machine.

Sans Docker, définir aussi ADMIN_EMAIL/ADMIN_PASSWORD et les variables S3 de .env.example dans le terminal du backend. S3_ENDPOINT désigne le serveur accessible à l’API ; S3_PUBLIC_ENDPOINT celui accessible au navigateur. Pour lancer uniquement les migrations : `python -m app.migrate` depuis backend.

Scénario de validation : connexion admin → créer un cours → choisir MP4/PDF → enregistrer et importer → créer un compte apprenant → connexion apprenant → ouvrir la ressource → reprendre la lecture → connexion admin → archiver le cours → vérifier sa disparition du catalogue et des recommandations.

## Limites restantes

- Pas encore d’invitation par e-mail ni de changement/réinitialisation du mot de passe. Le compte admin de bootstrap est explicitement désigné par ADMIN_EMAIL ; ses identifiants existants ne sont pas remplacés au redémarrage.
- Les administrateurs gèrent tous les contenus du pilote, les apprenants ont accès à tous les cours actifs. Pas encore d’inscription à des cours particuliers.
- Un fichier publié ne se remplace pas : créer une nouvelle ressource permet de préserver la signification des événements historiques.
- La file d’événements navigateur reste en mémoire ; fermeture d’onglet et coupure prolongée peuvent perdre des événements.
- Les jetons d’authentification restent en mémoire ; rechargement = reconnexion. HTTPS, protection anti-bruteforce, gestion des comptes et politique de données restent nécessaires pour une exposition publique.
- Pas encore de suivi d’impressions/clics de recommandation ni d’évaluation en ligne. Le tableau de bord, l’export et la rétention/suppression sont disponibles en [version 0.3](ANALYTICS.md) ; l’évaluation hors ligne comparable arrive en version 0.5 ([ALGORITHMS.md](ALGORITHMS.md#évaluation-hors-ligne)).
- Les vidéos sont servies telles quelles : utiliser un MP4 compatible avec le navigateur. Pas encore de transcodage, de sous-titres importables ou de reprise automatique d’un upload interrompu.

## Vérifications

Les tests couvrent l’ancien parcours, les permissions admin/apprenant, le cycle d’import/archivage et la reprise d’une base v0.1 avec conservation des données. Le stockage est simulé dans les tests unitaires ; un contrôle Compose séparé vérifie PostgreSQL 17 et MinIO. Aucune validation visuelle automatisée dans un navigateur.

La première construction MinIO compile les sources Go et peut prendre plusieurs minutes ; les constructions suivantes utilisent le cache Docker.

## Version 0.3

Voir [ANALYTICS.md](ANALYTICS.md) pour la mise à jour, les définitions des indicateurs et le fonctionnement des exports, de la rétention et de la suppression des comptes.

## Version 0.4

Les algorithmes de recommandation sont désormais des modules indépendants, avec catalogue par famille, fiches pédagogiques, code source et essais dans l’administration. Voir [ALGORITHMS.md](ALGORITHMS.md) pour la mise à jour et la préparation de Sentence Transformers.

## Version 0.5

Cette tranche ajoute les chapitres 2 à 7 au laboratoire d’algorithmes et une évaluation hors ligne comparable.

### Modules ajoutés

- `baselines.py` : aléatoire reproductible, popularité récente, moyenne régularisée, ε-greedy, UCB1, Thompson Sampling.
- `content_history.py` : profil TF-IDF construit sur l’historique apprécié, comparaison avec les intérêts déclarés et replis explicites.
- `knn.py` : User-KNN et Item-KNN avec centrage, support minimal, voisins et contributions numériques.
- `training.py`, `factorization.py` : SGD explicite, ALS explicite, ALS implicite, SVD tronquée, BPR-MF, WARP et LambdaMART.
- `ltr.py` : entraînement et chargement LightGBM `lambdarank`.
- `hybrid.py` : hybrides pondéré, commutant et cascade avec classement avant/après.
- `evaluation.py` : coupure temporelle, population et candidats communs, Precision@K, Recall@K, NDCG@K.
- `model_store.py` : état des artefacts, préparation, chargement et refus explicite des modèles absents.
- `train_models.py` : commande reproductible de préparation.

### Préparer les modèles

Depuis `backend/` :

```sh
python -m app.train_models --list
python -m app.train_models --all
python -m app.train_models mf_sgd bpr_mf warp lambdamart
```

`MODEL_DIR` permet de choisir un autre dossier que `backend/models/`. Les artefacts sont des fichiers JSON, sauf LambdaMART qui utilise un modèle texte LightGBM. Un modèle absent renvoie HTTP 503 avec la commande à exécuter ; l’interface affiche **À préparer**. Les sept modèles entraînés sont admin/démo seulement et ne sont pas servis dans « Pour vous ».

`lightgbm==4.5.0` est requis pour LambdaMART. Sentence Transformers reste optionnel : sans la dépendance, les trois méthodes sémantiques affichent **Dépendances à installer** et les autres méthodes continuent de fonctionner.

### Tests et vérifications

```sh
cd backend
python -m pytest -q
cd ../frontend
npm test
npm run build
```

Résultat de la tranche : **49 tests backend**, **3 tests frontend**, compilation TypeScript et build Vite réussis. La suite `backend/tests/test_advanced_recommenders.py` couvre les données manquantes, profils vides, égalités, voisins insuffisants, modèles non préparés, permissions API, paramètres typés, hybrides, LambdaMART et évaluation temporelle.

Vérifications manuelles : `python -m app.train_models --all` a préparé les sept modèles ; `--list` affiche sept états `ready` ; `GET /admin/evaluation?k=3&source=demo` renvoie huit apprenants et des métriques étiquetées `demo: true`. Le modèle sémantique reste `not_installed` dans l’environnement local. Aucun test E2E Playwright n’a encore été ajouté pour le laboratoire d’administration.

### Limites de la tranche

- Les résultats par défaut sont synthétiques et ne prouvent pas une supériorité statistique.
- Les modèles entraînés utilisent `DEMO_RATINGS` et restent des démonstrations pédagogiques.
- Le pilote est borné à 5 000 ressources actives ; les PDF et vidéos ne sont pas analysés automatiquement.
- Sans Sentence Transformers, les méthodes sémantiques restent indisponibles.
- Les temps affichés concernent le classement côté serveur, pas la latence HTTP complète.
