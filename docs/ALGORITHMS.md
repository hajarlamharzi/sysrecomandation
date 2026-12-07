# Version 0.5 — laboratoire d’algorithmes (chapitres 2 à 7)

Cette version ajoute les méthodes des chapitres 2 à 7 au laboratoire existant. Chaque méthode est un module Python réel, enregistré dans un catalogue commun, exécuté côté serveur et testable depuis **Administration → Algorithmes**. Les résultats synthétiques sont toujours étiquetés comme données de démonstration.

## Démarrage rapide

```sh
cp .env.example .env
docker compose up --build
```

Ouvrir http://localhost:8013, se connecter avec un compte administrateur, puis **Administration → Algorithmes**. Sans Docker, voir [DEVELOPMENT.md](DEVELOPMENT.md).

### Préparer les modèles entraînés

Depuis `backend/` (adapter le chemin du Python si nécessaire) :

```sh
python -m app.train_models --list
python -m app.train_models --all
python -m app.train_models mf_sgd bpr_mf warp lambdamart
```

Les artefacts sont écrits dans `backend/models/` par défaut. `MODEL_DIR` permet de choisir un autre dossier. Un modèle absent n’est **jamais** remplacé silencieusement par une autre méthode : l’API répond 503 avec la commande à exécuter et l’interface affiche **À préparer**.

`lightgbm==4.5.0` est requis pour LambdaMART. Les six autres modèles utilisent NumPy et scikit-learn.

### Préparer Sentence Transformers

Les méthodes `embeddings`, `embeddings_mmr` et `hybrid_content_mmr` nécessitent le modèle sémantique local. Dans la fiche, cliquer **Préparer le modèle**, attendre **Prêt**, puis lancer l’essai. En l’absence des dépendances, la fiche indique **Dépendances à installer** et l’essai renvoie une erreur 503 explicite.

Variables facultatives :

```dotenv
INSTALL_SEMANTIC=true
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
EMBEDDING_REVISION=e8f8c211226b894fcb81acc59f3b34ba3efd5f42
```

## Catalogue final

Légende des états :

- **Réel** : utilise le catalogue actif et/ou les interactions collectées.
- **Démo admin** : simulateur ou jeu synthétique, jamais servi dans « Pour vous ».
- **Modèle requis** : l’artefact doit être préparé ; sinon 503 explicite.
- **Modèle sémantique** : Sentence Transformers doit être préparé ; sinon 503 explicite.

| Ch. | Méthode (id API) | Module | État / données | « Pour vous » |
|---|---|---|---|---|
| 2 | Aléatoire reproductible (`random`) | `baselines.py` | Réel, graine enregistrée | Oui |
| 2 | Popularité (`popular`) | `popular.py` | Réel | Oui |
| 2 | Popularité récente (`recent_popularity`) | `baselines.py` | Réel, fenêtre glissante | Oui |
| 2 | Moyenne régularisée (`regularized_mean`) | `baselines.py` | Réel/démo, repli populaire | Oui |
| 2 | ε-greedy (`epsilon_greedy`) | `baselines.py` | Démo admin, simulateur | Non |
| 2 | UCB1 (`ucb1`) | `baselines.py` | Démo admin, simulateur | Non |
| 2 | Thompson Sampling (`thompson_sampling`) | `baselines.py` | Démo admin, simulateur | Non |
| 3 | TF-IDF + cosinus (`tfidf`) | `tfidf.py` | Réel | Oui |
| 3 | TF-IDF + MMR (`tfidf_mmr`) | `tfidf_mmr.py` | Réel | Oui |
| 3 | Embeddings + cosinus (`embeddings`) | `embeddings.py` | Modèle sémantique | Oui si prêt |
| 3 | Embeddings + MMR (`embeddings_mmr`) | `embeddings_mmr.py` | Modèle sémantique | Oui si prêt |
| 3 | TF-IDF + embeddings + MMR (`hybrid_content_mmr`) | `hybrid_content_mmr.py` | Modèle sémantique | Oui si prêt |
| 3 | Profil historique + contenu (`content_history`) | `content_history.py` | Réel/démo, repli déclaré puis populaire | Oui |
| 3 | Similarité lexicale historique (`content`) | `legacy.py` | Réel, référence Jaccard | Oui |
| 4 | User-KNN (`user_knn`) | `knn.py` | Réel/démo, voisins + contributions | Oui |
| 4 | Item-KNN (`item_knn`) | `knn.py` | Réel/démo, voisins + contributions | Oui |
| 5 | Factorisation SGD explicite (`mf_sgd`) | `factorization.py`, `training.py` | Modèle requis | Non |
| 5 | Factorisation ALS explicite (`mf_als`) | `factorization.py`, `training.py` | Modèle requis | Non |
| 5 | ALS implicite (`als_implicit`) | `factorization.py`, `training.py` | Modèle requis | Non |
| 5 | SVD tronquée (`svd_truncated`) | `factorization.py`, `training.py` | Modèle requis | Non |
| 6 | BPR-MF (`bpr_mf`) | `factorization.py`, `training.py` | Modèle requis | Non |
| 6 | WARP (`warp`) | `factorization.py`, `training.py` | Modèle requis | Non |
| 6 | LambdaMART (`lambdamart`) | `ltr.py`, `factorization.py` | Modèle requis + LightGBM | Non |
| 7 | Hybride pondéré TF-IDF + Item-KNN (`hybrid_weighted`) | `hybrid.py` | Réel/démo | Oui |
| 7 | Hybride commutant (`hybrid_switch`) | `hybrid.py` | Réel/démo | Oui |
| 7 | Hybride en cascade (`hybrid_cascade`) | `hybrid.py` | Réel/démo | Oui |
| 7 | R?gles profil ? contenu (`rule_profile`) | `rules.py` | R?el, r?gles explicites | Oui |
| 7 | Non d?j? vu + popularit? (`unseen_popularity`) | `rules.py` | R?el/d?mo, exclut interactions connues | Oui |

La famille **Filtres et règles** contient maintenant deux méthodes explicites (`rule_profile`, `unseen_popularity`). Les anciennes méthodes de contenu restent disponibles pour compatibilité.

## Chapitre 2 — références et exploration

- **Aléatoire reproductible** : `SHA-256(graine, apprenant, ressource)` donne un tirage uniforme déterministe. Même graine et même apprenant ⇒ même classement. Les égalités sont tranchées par identifiant.
- **Popularité récente** : compte les apprenants distincts dans une fenêtre de N jours. Si la fenêtre est vide, repli explicite sur la popularité totale.
- **Moyenne régularisée** : `(Σ notes + m × μ_globale) / (n_i + m)`. Le paramètre `m` ramène les ressources peu notées vers la moyenne globale. Si le minimum de notes filtre tout, repli populaire explicite.
- **Bandits** : ε-greedy, UCB1 et Thompson Sampling partagent le même scénario Bernoulli, la même graine, le même nombre d’essais et un tirage forcé initial par option. La fiche affiche les tirages, succès, récompenses cumulées, regret et la comparaison des trois politiques.

Ces bandits sont des **simulateurs pédagogiques** : les probabilités vraies sont fixées pour la démonstration et ne sont pas apprises sur le catalogue.

## Chapitre 3 — contenu et historique

Le texte d’une ressource combine titre (deux fois), thème, mots-clés et description. TF-IDF utilise unigrammes/bigrammes, accents normalisés, mots fréquents filtrés, TF sous-linéaire et normalisation L2.

- **TF-IDF**, **embeddings** et leurs variantes MMR classent les ressources par cosinus avec le profil déclaré.
- **MMR** : `λ × pertinence − (1 − λ) × max(similarité avec la sélection)`. `λ = 1` conserve le classement de pertinence.
- **Profil historique** : moyenne pondérée des vecteurs TF-IDF des ressources appréciées (favori, avis utile ou note ≥ 4). La fiche compare le classement historique et le classement des intérêts déclarés.
- Si l’historique est insuffisant : repli explicite sur le profil déclaré. Si le profil déclaré est aussi vide : repli populaire.
- Une absence d’interaction reste **inconnue**, jamais un avis négatif.

## Chapitre 4 — User-KNN et Item-KNN

Les deux méthodes construisent une matrice apprenant × ressource. Les cases manquantes restent absentes.

- **User-KNN** : `r̂(u,i) = μ_u + Σ_v s(u,v)(r(v,i) − μ_v) / Σ_v s(u,v)`. Pearson centre les notes par apprenant ; le cosinus brut est aussi disponible.
- **Item-KNN** : `r̂(u,i) = μ_i + Σ_j s(i,j)(r(u,j) − μ_j) / Σ_j s(i,j)`. Le cosinus ajusté centre les notes par utilisateur.
- Paramètres : `k`, observations communes minimales, similarité.
- La fiche affiche les voisins, leurs similarités, les notes, les moyennes et la contribution numérique de chacun.
- Les ressources déjà notées par l’apprenant cible sont exclues.
- Si aucun voisin positif ou aucun support commun suffisant n’existe : repli populaire explicite.
- Le jeu `DEMO_RATINGS` contient un petit jeu manuel reproductible ; les tests vérifient les calculs à la main.

## Chapitre 5 — factorisation matricielle

Tous les modèles sont entraînés sur `DEMO_RATINGS` et restent **admin/démo**.

- **SGD explicite** : `r̂(u,i) = μ + b_u + b_i + p_u · q_i`, mise à jour par erreur et régularisation.
- **ALS explicite** : résolution alternée des facteurs utilisateur et item par moindres carrés.
- **ALS implicite** : préférence binaire et confiance `c_ui = 1 + α × force`; une case vide n’est pas une préférence négative.
- **SVD tronquée** : centrage par moyenne utilisateur, remplacement explicite des cases manquantes par 0, décomposition et reconstruction de rang réduit.

La fiche d’essai montre le produit scalaire, les biais, la moyenne globale, les paramètres d’entraînement et la prédiction détaillée.

## Chapitre 6 — apprentissage du classement

- **BPR-MF** : paires `(u, positif, négatif non observé)` et perte `−ln σ(p_u·q_i − p_u·q_j)`. La fiche montre une paire, la sigmoïde, la perte et l’écart avant mise à jour.
- **WARP** : rééchantillonne les négatifs jusqu’à violer la marge, puis pondère la mise à jour par le rang du négatif. La fiche montre la marge et le nombre de tirages.
- **LambdaMART** : véritable moteur LightGBM `objective='lambdarank'`. Un groupe = un apprenant, candidats = ressources réellement notées, variables = score de contenu, score collaboratif sans fuite, popularité, moyenne ressource et moyenne apprenant. La fiche affiche les groupes, les variables, l’importance des variables et les scores prédits.

Les négatifs non observés sont des **échantillons**, pas des avis négatifs confirmés.

## Chapitre 7 — hybrides

- **Pondéré** : `score = α × contenu_normalisé + (1 − α) × collaboratif_normalisé`. Normalisation min-max sur les candidats communs. Un score collaboratif absent vaut 0 après normalisation ; si tout le collaboratif manque, repli contenu explicite.
- **Commutant** : branche contenu si l’historique est inférieur au seuil, sinon branche Item-KNN. Le jeu de démonstration compare `u11` (2 interactions, contenu) et `u12` (3 interactions, collaboratif).
- **Cascade** : TF-IDF sélectionne un pool de candidats, Item-KNN réordonne ce pool. La fiche montre le classement **avant** et **après**. Un bon candidat absent du pool contenu ne peut pas être récupéré.

## Interface d’administration

Chaque fiche contient :

- le chapitre et la question pédagogique ;
- la formule, les étapes et les limites ;
- les entrées, paramètres typés (`number`, `integer`, `select`, `boolean`) et valeurs par défaut ;
- le bouton **Lancer l’essai** ;
- le Top-K, les scores, le repli éventuel et l’origine des données ;
- les détails de calcul lisibles : voisins, contributions, composantes, groupes, variables, paires ou marges ;
- l’état du modèle entraîné ou sémantique avec la commande de préparation ;
- le code source exact du module et des fichiers partagés.

Les bandits affichent en plus les options, la comparaison des trois politiques et la courbe de récompense cumulée. Le panneau d’évaluation hors ligne est accessible en bas de page.

## Évaluation hors ligne

`GET /admin/evaluation?k=5&source=auto|demo|live` compare `popular`, `random`, `tfidf`, `user_knn`, `item_knn` et `hybride` avec :

- une coupure temporelle unique ;
- la même population d’apprenants ;
- les mêmes candidats non consultés avant la coupure ;
- la même règle de pertinence : note observée ≥ 4 après la coupure ;
- Precision@K, Recall@K et NDCG@K.

Par défaut, le journal temporel synthétique est utilisé et la réponse contient `demo: true`, `origin` et une note rappelant qu’il s’agit d’une démonstration. En mode réel, si moins de trois apprenants ont un historique et une cible après la coupure, le serveur revient explicitement au jeu de démonstration.

## API

- `GET /algorithms` : méthodes compatibles avec « Pour vous ».
- `GET /recommendations?algorithm=...` : apprenant connecté, méthodes de démonstration refusées avec 403.
- `GET /admin/algorithms`, `GET /admin/algorithms/{id}` : catalogue complet et fiche avec sources.
- `POST /admin/algorithms/{id}/preview` : essai avec paramètres validés.
- `GET /admin/recommender-models` : état des sept modèles entraînés.
- `POST /admin/recommender-models/{id}/prepare` : préparation d’un modèle.
- `GET /admin/semantic-model`, `POST /admin/semantic-model/prepare` : état et préparation du modèle sémantique.
- `GET /admin/evaluation` : évaluation hors ligne.

## Vérification

```sh
cd backend
python -m pytest -q
cd ../frontend
npm test
npm run build
```

Résultat de la tranche : **49 tests backend**, **3 tests frontend**, compilation TypeScript et build Vite réussis. Les sept modèles ont été préparés avec `python -m app.train_models --all`. Voir le [guide de démonstration](DEMO.md) pour le script de 5 à 7 minutes et le rapport de vérification détaillé.

## Limites

- Le pilote est borné à 5 000 ressources actives.
- Les modèles entraînés restent des démonstrations sur données synthétiques ; ils ne prouvent pas une qualité pédagogique.
- Les résultats d’évaluation par défaut sont synthétiques et doivent être présentés comme tels.
- Sentence Transformers est optionnel ; sans lui, les trois méthodes sémantiques restent indisponibles mais les autres fonctionnent.
- Les PDF et vidéos ne sont pas analysés automatiquement ; seules les métadonnées textuelles sont utilisées.
- Les temps affichés concernent le classement côté serveur, pas toute la latence HTTP.
- Aucune supériorité statistique ne peut être affirmée sans un pilote avec suffisamment d’apprenants et d’expositions.
