# Démonstration de soutenance — 5 à 7 minutes

Cette fiche donne un script minuté, les commandes de démarrage, les résultats attendus et le rapport de vérification de la version 0.5. Elle suppose que les sept modèles entraînés ont été préparés une fois (`python -m app.train_models --all`) et que l’API ainsi que le frontend sont lancés.

## Avant de passer devant le jury

### Option Docker (la plus proche du livrable)

```sh
cp .env.example .env
docker compose up --build
```

Ouvrir <http://localhost:8013>. Se connecter avec le compte administrateur défini par `ADMIN_EMAIL` / `ADMIN_PASSWORD`, puis avec un compte apprenant de démonstration.

### Option locale sans Docker

Terminal 1, depuis `backend/` :

```sh
python -m app.train_models --all
python -m app.train_models --list
uvicorn app.main:app --reload --host 127.0.0.1
```

Terminal 2, depuis `frontend/` :

```sh
npm ci
npm run dev
```

Ouvrir l’URL affichée par Vite. Le proxy `/api` évite les problèmes CORS.

### Vérification en 30 secondes

```sh
cd backend
python -m app.train_models --list          # 7 lignes "ready"
python -m pytest -q                        # 49 passed
cd ../frontend
npm test                                   # 3 tests
npm run build                              # tsc + vite
```

Si `python -m app.train_models --list` affiche `not_prepared`, lancer `python -m app.train_models --all`. Le modèle sémantique est indépendant : sans `sentence-transformers`, les trois méthodes sémantiques restent marquées **Dépendances à installer** ; les autres méthodes fonctionnent normalement.

## Script minuté (6 min 30 environ)

### 0:00–0:35 — Cadrer la démonstration

> « Learning Recsys Lab est une plateforme pédagogique de vidéos et de fichiers. La version 0.5 ajoute les algorithmes des chapitres 2 à 7 dans un laboratoire d’administration. Chaque méthode est un vrai module Python exécuté côté serveur, avec une fiche pédagogique, des paramètres typés, un essai reproductible et, quand elle le permet, une utilisation réelle dans “Pour vous”. »

Montrer rapidement l’arborescence `backend/app/recommenders/` ou le tableau du [catalogue](ALGORITHMS.md#catalogue-final). Ne pas s’attarder.

### 0:35–1:20 — Le parcours apprenant et “Pour vous”

1. Se connecter comme apprenant.
2. Ouvrir **Pour vous** : les méthodes live-compatibles sont proposées ; les simulateurs et modèles d’entraînement n’apparaissent pas.
3. Lire une vidéo quelques secondes, mettre en favori, puis rouvrir **Pour vous**.
4. Faire constater que les interactions deviennent un historique réel : favori et avis utile sont des signaux positifs, les événements faibles deviennent des forces implicites, une absence reste inconnue.

> « Le mode réel ne fabrique jamais d’avis négatif à partir d’une absence. Les modèles entraînés sur le jeu synthétique restent réservés à l’administration. »

### 1:20–2:05 — Chapitre 2 : références et exploration

Aller dans **Administration → Algorithmes → Références et exploration**.

1. Ouvrir **Popularité récente**, laisser la fenêtre à 30 jours, cliquer **Lancer l’essai**. Montrer le Top-K, les scores et l’origine des données.
2. Ouvrir **Moyenne régularisée**, garder `m = 5`, lancer. Montrer qu’une ressource peu notée est ramenée vers la moyenne globale ; si le filtre `Notes minimales` vide le classement, le repli populaire est explicite.
3. Ouvrir **ε-greedy**, garder 500 essais et la graine 42, lancer. Montrer les tirages, les succès, la récompense cumulée, le regret et la comparaison avec UCB1 et Thompson Sampling.

> « Les trois bandits partagent le même scénario Bernoulli, la même graine et le même nombre d’essais. Ce sont des simulateurs pédagogiques : les probabilités vraies sont fixées, pas apprises sur le catalogue. Ils sont donc admin seulement. »

### 2:05–2:50 — Chapitre 3 : contenu et historique

Rester dans **Basés sur le contenu**.

1. Ouvrir **TF-IDF + cosinus**, lancer avec des intérêts comme `python, données, visualisation`.
2. Ouvrir **TF-IDF + MMR**, garder `λ = 0.7`, lancer : les premiers résultats restent pertinents mais deviennent moins redondants.
3. Ouvrir **Profil historique + contenu**, garder l’apprenant `u11`, le jeu de démonstration et `Historique minimal = 2`, lancer. Montrer le classement issu de l’historique à côté du classement des intérêts déclarés.

> « Le profil historique moyenne les vecteurs TF-IDF des ressources appréciées. Avec un historique insuffisant, la fiche bascule explicitement sur les intérêts déclarés, puis sur la popularité si le profil déclaré est vide. »

### 2:50–3:30 — Chapitre 4 : User-KNN et Item-KNN

Aller dans **Collaboratifs**.

1. Ouvrir **User-KNN**, garder `k = 3`, `Observations communes = 2`, similarité Pearson, cible `u11`, lancer.
2. Lire à voix haute un voisin : similarité, moyenne de l’apprenant, note observée, contribution numérique.
3. Ouvrir **Item-KNN**, lancer. Montrer les ressources voisines et le repli explicite quand aucun voisin item ne satisfait le support minimal.

> « Les cases manquantes restent absentes ; elles ne sont jamais remplacées par zéro. Le centrage par utilisateur et le nombre minimal d’observations communes évitent de prédire à partir d’un seul hasard. »

### 3:30–4:40 — Chapitres 5 et 6 : modèles entraînés et Learning to Rank

Toujours dans **Collaboratifs**, ouvrir **Factorisation SGD explicite**.

1. Montrer **Modèle préparé** (ou cliquer **Préparer le modèle** puis attendre **Prêt**).
2. Lancer sur `u11`. Lire le détail : moyenne globale, biais utilisateur, biais ressource, produit scalaire des facteurs, prédiction finale.
3. Mentionner les variantes **ALS explicite**, **ALS implicite** et **SVD tronquée** ; pour SVD, rappeler que les zéros de remplissage sont une hypothèse, pas des notes négatives.

Aller dans **Learning to Rank**.

1. Ouvrir **LambdaMART**. Montrer le moteur **LightGBM 4.5.0**, l’objectif `lambdarank`, les groupes (un apprenant = un groupe), les variables et l’importance des variables.
2. Lancer : les scores prédits réordonnent les candidats. Insister : les ressources non observées sont exclues de l’entraînement, pas étiquetées négatives.
3. Ouvrir rapidement **BPR-MF** et **WARP** : paire positive/négative échantillonnée, sigmoïde et perte pour BPR ; marge, nombre de tirages et rang du négatif pour WARP.

> « Les sept modèles sont entraînés hors ligne sur `DEMO_RATINGS`. S’ils manquent, l’API renvoie 503 avec la commande exacte ; l’interface affiche “À préparer”. Aucun modèle absent n’est remplacé silencieusement par une autre méthode. »

### 4:40–5:25 — Chapitre 7 : hybrides

Aller dans **Hybrides**.

1. **Hybride pondéré TF-IDF + Item-KNN**, garder `α = 0.5`, lancer. Montrer les scores bruts et normalisés ; un score collaboratif absent vaut 0 après normalisation et déclenche un repli contenu si tout manque.
2. **Hybride commutant contenu / collaboratif**, seuil `τ = 3`, cible `u12` : la branche collaborative est choisie car `u12` a 3 interactions. Relancer avec `u11` : la branche contenu est choisie.
3. **Hybride en cascade**, taille de pool 6, lancer. Montrer le classement **avant** (contenu) et **après** (réordonné par Item-KNN).

> « La cascade illustre une limite importante : un bon candidat absent du pool contenu ne peut pas être récupéré par le second étage. »

### 5:25–6:20 — Chapitre 8 : évaluation hors ligne

Faire défiler jusqu’au panneau **Chapitre 8 · Évaluation hors ligne**.

1. Garder `K = 3`, source **Démonstration**, cliquer **Lancer l’évaluation**.
2. Lire le badge **DÉMONSTRATION**, la coupure au jour 20 et les 8 apprenants évalués.
3. Commenter le tableau : toutes les méthodes partagent la même population, la même coupure temporelle, les mêmes candidats non consultés avant la coupure et la même règle de pertinence (note observée ≥ 4 après la coupure).
4. Résultats attendus à `K = 3` :

| Méthode | Precision@3 | Recall@3 | NDCG@3 |
|---|---:|---:|---:|
| Popularité | 0,375 | 0,688 | 0,549 |
| Aléatoire | 0,542 | 1,000 | 0,758 |
| TF-IDF | 0,417 | 0,813 | 0,746 |
| User-KNN | 0,417 | 0,750 | 0,652 |
| Item-KNN | 0,500 | 0,938 | 0,799 |
| Hybride | 0,458 | 0,875 | 0,796 |

5. Anticiper la question « pourquoi l’aléatoire gagne-t-il ? » : le jeu est petit et synthétique ; avec 8 apprenants et 10 ressources, les écarts ne sont pas statistiquement interprétables. Le but est de vérifier la chaîne d’évaluation, pas de classer les méthodes.

### 6:20–6:50 — Limites et conclusion

> « Ce que la démonstration prouve : les méthodes sont réelles, testées, reproductibles et intégrées. Ce qu’elle ne prouve pas : une supériorité pédagogique. Les résultats par défaut sont synthétiques, les modèles entraînés sont des démonstrations, et le modèle sémantique n’est pas installé dans l’environnement local. Un vrai pilote reste nécessaire pour comparer les méthodes sur des apprenants et des expositions réelles. »

Terminer sur les tests : **49 tests backend**, **3 tests frontend**, **build Vite** et **7 modèles prêts**.

## Rapport de vérification

Vérifications exécutées le 3 décembre 2026 depuis la racine du projet.

| Contrôle | Commande | Résultat |
|---|---|---|
| Tests backend | `cd backend && python -m pytest -q` | **49 passed**, 1 avertissement de dépréciation Starlette |
| Tests frontend | `cd frontend && npm test` | **3 passed** |
| Compilation et build | `cd frontend && npm run build` | `tsc --noEmit` + Vite, **succès** |
| Modèles entraînés | `cd backend && python -m app.train_models --list` | **7/7 `ready`** (`mf_sgd`, `mf_als`, `als_implicit`, `svd_truncated`, `bpr_mf`, `warp`, `lambdamart`) |
| LambdaMART | état du modèle | LightGBM **4.5.0**, objectif `lambdarank`, artefact `backend/models/lambdamart.txt` |
| Évaluation `K = 3` | `GET /admin/evaluation?k=3&source=demo` | 8 apprenants, coupure au jour 20, `demo: true`, métriques ci-dessus |
| Modèle sémantique | `GET /admin/semantic-model` | `state: not_installed` (voir blocage ci-dessous) |

### Tests ciblés ajoutés

`backend/tests/test_advanced_recommenders.py` couvre notamment :

- données manquantes, profil vide et replis explicites ;
- égalités de scores et ordre déterministe ;
- voisins insuffisants pour User-KNN et Item-KNN ;
- modèles non préparés et réponse 503 avec commande ;
- refus 403 des méthodes de démonstration sur `/recommendations` ;
- validation des paramètres typés ;
- évaluation temporelle et absence de fuite de la cible ;
- préparation et chargement des sept modèles ;
- hybrides pondéré, commutant et cascade ;
- LambdaMART réel et état LightGBM.

La suite existante couvre l’authentification, les permissions, les événements, la couverture vidéo, les contenus et les recommandations historiques.

## Blocages connus

1. **Sentence Transformers n’est pas installé** dans le `.venv` local. Les méthodes `embeddings`, `embeddings_mmr` et `hybrid_content_mmr` affichent **Dépendances à installer** et renvoient une erreur 503 explicite. Solution : `INSTALL_SEMANTIC=true`, reconstruire l’image ou installer `sentence-transformers`, puis cliquer **Préparer le modèle**.
2. **Aucune donnée de pilote réelle.** L’évaluation par défaut est synthétique et porte le badge **DÉMONSTRATION**. En source réelle, le serveur revient explicitement au jeu de démonstration s’il y a moins de trois apprenants avec historique et cible.
3. **Les sept modèles entraînés sont admin/démo seulement.** Ils utilisent `DEMO_RATINGS`, ne sont pas exposés dans « Pour vous » et ne prouvent pas une qualité pédagogique.
4. **Pas de validation visuelle automatisée dans un navigateur.** Le build et les tests frontend passent, mais le parcours admin a été vérifié par lecture du code et appels API, pas par un test E2E Playwright.
5. **Pas de dépôt Git dans le dossier de travail.** Les changements sont des fichiers locaux non versionnés ; penser à initialiser ou archiver le dossier avant la soutenance.

## Questions probables du jury

**Pourquoi certains algorithmes ne sont-ils pas dans “Pour vous” ?**
Les bandits, les modèles entraînés sur un jeu synthétique et l’évaluation hors ligne sont des outils pédagogiques ou d’administration. Les exposer comme recommandations réelles mélangerait démonstration et production.

**Comment évitez-vous les fuites de données dans LambdaMART ?**
Les variables collaboratives sont calculées sans utiliser la note cible du groupe ; les candidats sont les ressources réellement notées, et l’évaluation utilise une coupure temporelle. Le détail des variables et des groupes est visible dans la fiche.

**Que se passe-t-il si un modèle manque ?**
L’essai renvoie 503 avec la commande `python -m app.train_models <id>`. L’interface indique **À préparer**. Aucun repli silencieux vers un autre modèle.

**Comment les égalités sont-elles traitées ?**
Les classements utilisent un second critère stable (identifiant, popularité totale ou ordre déterministe). Les tests couvrent les égalités.

**Les résultats de l’évaluation sont-ils réels ?**
Non : par défaut, ce sont des résultats de démonstration sur un journal synthétique. Ils sont étiquetés comme tels dans l’API et dans l’interface.

## Liens utiles

- [Catalogue et formules des algorithmes](ALGORITHMS.md)
- [Guide de développement](DEVELOPMENT.md)
- [Contrat des événements](EVENTS.md)
- [Analyse des interactions](ANALYTICS.md)
