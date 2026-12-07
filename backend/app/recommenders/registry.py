from pathlib import Path

from .baselines import EpsilonGreedy, RecentPopularity, RegularizedMean, RandomBaseline, ThompsonSampling, UCB1
from .content_history import ContentHistoryProfile
from .datasets import DEMO_USER_IDS
from .embeddings import Embeddings
from .embeddings_mmr import EmbeddingsMMR
from .factorization import (
    ALSImplicit,
    BPRMF,
    LambdaMARTRecommender,
    MFExplicitALS,
    MFExplicitSGD,
    TruncatedSVDRecommender,
    WARPMF,
)
from .hybrid import CascadeHybrid, SwitchingHybrid, WeightedHybrid
from .hybrid_content_mmr import HybridContentMMR
from .knn import ItemKNN, UserKNN
from .legacy import LegacyContent
from .model_store import status as model_status
from .popular import Popular
from .rules import RuleBasedProfile, UnseenPopularity
from .semantic import encoder
from .tfidf import Tfidf
from .tfidf_mmr import TfidfMMR

FAMILIES = [
    {'id': 'baselines', 'name': 'Références et exploration', 'description': 'Baselines reproductibles, popularité récente, moyenne régularisée et simulateurs de bandits.'},
    {'id': 'content', 'name': 'Basés sur le contenu', 'description': 'Comparer les intérêts et l’historique aux métadonnées des ressources.'},
    {'id': 'collaborative', 'name': 'Collaboratifs', 'description': 'Voisinage apprenant–ressource et factorisation matricielle.'},
    {'id': 'ranking', 'name': 'Learning to Rank', 'description': 'Apprendre un ordre : BPR, WARP et LambdaMART.'},
    {'id': 'hybrid', 'name': 'Hybrides', 'description': 'Combiner contenu et collaboratif : pondération, commutation et cascade.'},
    {'id': 'filtering', 'name': 'Filtres et règles', 'description': 'Famille conservée pour de futures contraintes pédagogiques.'},
]


def _number(default, minimum, maximum, label, help_text):
    return {'default': default, 'min': minimum, 'max': maximum, 'label': label, 'help': help_text, 'type': 'number'}


def _integer(default, minimum, maximum, label, help_text):
    return {'default': default, 'min': minimum, 'max': maximum, 'label': label, 'help': help_text, 'type': 'integer'}


def _select(default, options, label, help_text):
    return {'default': default, 'options': [{'value': value, 'label': text} for value, text in options], 'label': label, 'help': help_text, 'type': 'select'}


def _boolean(default, label, help_text):
    return {'default': default, 'label': label, 'help': help_text, 'type': 'boolean'}


MMR = {
    'lambda': _number(.7, 0, 1, 'λ MMR', '1 privilégie la pertinence ; une valeur plus faible pénalise davantage la redondance.'),
    'candidate_pool': _integer(50, 1, 200, 'Candidats MMR', 'MMR sélectionne dans les meilleurs candidats ; ce nombre doit être au moins égal à K.'),
}
DATASET = _select('demo', [('demo', 'Démonstration (jeu synthétique)'), ('live', 'Catalogue et interactions réelles')], 'Jeu de données', 'Le jeu de démonstration est clairement identifié ; le mode réel utilise les interactions collectées.')
TARGET_USER = _select('u11', [(user, user + ' (démonstration)') for user in DEMO_USER_IDS], 'Apprenant cible', 'Utilisé avec le jeu de démonstration. En mode réel, l’apprenant connecté est utilisé.')
TARGET_USER['default'] = 'u11'


def entry(id_, name, algorithm, summary, steps, formula, limitations, parameters=None, semantic=False, family='content', chapter=0, question='', trained=False, learner=True, demo_only=False):
    return {
        'id': id_, 'name': name, 'algorithm': algorithm, 'summary': summary,
        'steps': steps, 'formula': formula, 'limitations': limitations,
        'parameters': parameters or {}, 'semantic': semantic, 'family': family,
        'chapter': chapter, 'question': question, 'trained': trained,
        'learner': learner, 'demo_only': demo_only, 'version': '1.1.0',
    }


ENTRIES = [
    # ------------------------------------------------------------------ Chapter 2
    entry('random', 'Aléatoire reproductible', RandomBaseline(),
          'Une baseline sans signal, utile pour mesurer ce que la personnalisation apporte.',
          ['Tirer un score uniforme déterministe à partir de la graine, de l’apprenant et de la ressource.', 'Trier les scores et retenir les K premiers.', 'Rejouer avec la même graine pour obtenir exactement le même classement.'],
          'score(u, i) = U[0, 1] déterministe(graine, u, i)',
          ['Aucune personnalisation ni popularité.', 'Sert de point de comparaison, pas de recommandation à présenter seule.'],
          {'seed': _integer(42, 0, 2147483647, 'Graine', 'Même graine et même utilisateur donnent le même classement.')},
          family='baselines', chapter=2, question='Que vaut une recommandation sans aucun signal ?'),
    entry('popular', 'Popularité', Popular(), 'Nombre d’utilisateurs distincts ayant interagi.',
          ['Compter les utilisateurs distincts par ressource active.', 'Trier par ce nombre, puis identifiant.'],
          'score(i) = nombre d’utilisateurs distincts',
          ['Non personnalisé ; les administrateurs de test sont compris.', 'Une ressource ancienne peut rester artificiellement en tête.'],
          family='baselines', chapter=2, question='Quelle ressource choisir si l’on ne sait rien de l’apprenant ?'),
    entry('recent_popularity', 'Popularité récente', RecentPopularity(),
          'Popularité limitée à une fenêtre temporelle paramétrable.',
          ['Compter les utilisateurs distincts sur les interactions des N derniers jours.', 'Trier par popularité récente, puis popularité totale, puis identifiant.', 'Si la fenêtre est vide, afficher un repli explicite sur la popularité totale.'],
          'score(i, t) = |{u : interaction(u, i) dans [t − N, t]}|',
          ['La fenêtre peut vider le classement sur un petit pilote.', 'Le choix de N influence fortement les résultats.'],
          {'window_days': _integer(30, 1, 3650, 'Fenêtre (jours)', 'Fenêtre glissante utilisée pour compter les interactions.')},
          family='baselines', chapter=2, question='Comment privilégier ce qui intéresse le public en ce moment ?'),
    entry('regularized_mean', 'Moyenne régularisée', RegularizedMean(),
          'Une note moyenne ramenée vers la moyenne globale quand la ressource a peu d’avis.',
          ['Calculer la moyenne globale des notes.', 'Pour chaque ressource, combiner somme des notes et moyenne globale avec le paramètre m.', 'Trier par score régularisé ; montrer une ressource peu notée et une ressource très notée.'],
          'score(i) = (Σ r(u,i) + m × μ_globale) / (n_i + m)',
          ['Dépend de la qualité des notes disponibles.', 'Une moyenne lissée n’est pas une probabilité.', 'Sur le catalogue réel sans notes, un repli populaire est affiché.'],
          {'regularization': _number(5, 0, 100, 'm · régularisation', 'Plus m est grand, plus une ressource peu notée est ramenée vers la moyenne globale.'), 'min_ratings': _integer(0, 0, 100, 'Notes minimales', 'Filtre les ressources ayant moins de n notes observées.'), 'dataset': DATASET},
          family='baselines', chapter=2, question='Comment éviter qu’une ressource avec un seul avis domine le classement ?'),
    entry('epsilon_greedy', 'ε-greedy', EpsilonGreedy(),
          'Explorer avec probabilité ε, exploiter la meilleure option sinon.',
          ['Initialiser chaque option par un tirage forcé.', 'Avec probabilité ε choisir une option au hasard ; sinon choisir la meilleure récompense moyenne observée.', 'Mettre à jour le compteur et la récompense cumulée.', 'Comparer les trois politiques sur le même scénario, la même graine et le même nombre d’essais.'],
          'a_t = aléatoire avec probabilité ε ; sinon argmax_a μ̂_a',
          ['Le résultat dépend de ε et de la graine.', 'Simulation pédagogique : les probabilités vraies sont fixées, pas apprises sur le catalogue.'],
          {'trials': _integer(500, 10, 5000, 'Essais', 'Nombre d’impressions simulées, identique aux trois politiques.'), 'seed': _integer(42, 0, 2147483647, 'Graine', 'Même graine pour comparer les politiques.'), 'epsilon': _number(.1, 0, 1, 'ε · exploration', 'Probabilité de choisir une option au hasard.')},
          family='baselines', chapter=2, question='Comment équilibrer exploration et exploitation avec une règle simple ?', learner=False, demo_only=True),
    entry('ucb1', 'UCB1', UCB1(),
          'Explorer les options incertaines avec une borne supérieure de confiance.',
          ['Initialiser chaque option par un tirage forcé.', 'Calculer μ̂_a + c × √(ln t / n_a).', 'Choisir l’option de plus grande borne.', 'Afficher les essais par option et la récompense cumulée.'],
          'a_t = argmax_a [ μ̂_a + c × √(ln t / n_a) ]',
          ['Le paramètre c règle le prix de l’incertitude.', 'La borne suppose un cadre simplifié ; c’est une démonstration.'],
          {'trials': _integer(500, 10, 5000, 'Essais', 'Nombre d’impressions simulées.'), 'seed': _integer(42, 0, 2147483647, 'Graine', 'Même graine pour les trois politiques.'), 'c': _number(1.4, 0, 5, 'c · exploration', 'Plus c est grand, plus les options peu essayées sont favorisées.')},
          family='baselines', chapter=2, question='Comment choisir sans trop regretter une option mal connue ?', learner=False, demo_only=True),
    entry('thompson_sampling', 'Thompson Sampling', ThompsonSampling(),
          'Échantillonner une croyance bayésienne et choisir la meilleure option tirée.',
          ['Initialiser une loi Beta(α, β) par option.', 'Échantillonner une récompense pour chaque option.', 'Choisir l’option au plus grand échantillon.', 'Mettre à jour α ou β selon le résultat.', 'Comparer avec ε-greedy et UCB1 sur le même scénario.'],
          'a_t = argmax_a θ̃_a, θ̃_a ∼ Beta(α_a, β_a)',
          ['Démonstration avec récompense Bernoulli.', 'Les priors influencent les premiers essais.', 'Ce n’est pas un modèle entraîné sur le catalogue réel.'],
          {'trials': _integer(500, 10, 5000, 'Essais', 'Nombre d’impressions simulées.'), 'seed': _integer(42, 0, 2147483647, 'Graine', 'Même graine pour les trois politiques.'), 'alpha_prior': _number(1, .1, 20, 'α prior', 'Succès virtuels initiaux de la loi Beta.'), 'beta_prior': _number(1, .1, 20, 'β prior', 'Échecs virtuels initiaux de la loi Beta.')},
          family='baselines', chapter=2, question='Comment apprendre en continu le meilleur choix avec une incertitude bayésienne ?', learner=False, demo_only=True),

    # ------------------------------------------------------------------ Chapter 3
    entry('tfidf', 'TF-IDF + cosinus', Tfidf(), 'Une référence lexicale pondérant les mots distinctifs du catalogue.',
          ['Construire un texte par ressource : titre (deux fois), thème, mots-clés, description.', 'Apprendre TF-IDF sur le catalogue actif : mots et bigrammes, normalisation L2.', 'Transformer les intérêts déclarés avec le même vocabulaire.', 'Trier par similarité cosinus, puis identifiant en cas d’égalité.'],
          'score(u, i) = cosinus(TF-IDF(intérêts), TF-IDF(ressource))',
          ['Les synonymes sans mot commun restent difficiles.', 'Profil vide ou vocabulaire sans recouvrement : repli explicite sur la popularité.'],
          chapter=3, question='Comment recommander à partir des intérêts déclarés et du texte des ressources ?'),
    entry('tfidf_mmr', 'TF-IDF + MMR', TfidfMMR(), 'Diversifier les meilleurs résultats lexicaux.',
          ['Calculer les scores TF-IDF.', 'Retenir les meilleurs candidats.', 'Choisir progressivement le contenu qui combine pertinence et faible similarité avec les contenus déjà sélectionnés.'],
          'MMR(i) = λ × pertinence(i) − (1 − λ) × max(similarité(i, sélection))',
          ['MMR est un réordonnancement, pas un encodeur.', 'Une diversité plus forte peut diminuer la pertinence.', 'λ = 1 reproduit le classement de pertinence.'],
          MMR, chapter=3, question='Comment éviter de proposer plusieurs ressources presque identiques ?'),
    entry('embeddings', 'Sentence Transformers + cosinus', Embeddings(), 'Retrouver des ressources sémantiquement proches, même sans mots identiques.',
          ['Préparer le modèle multilingue sur le serveur.', 'Encoder et mettre en cache les textes des ressources.', 'Encoder localement les intérêts de l’utilisateur.', 'Classer par cosinus positif entre vecteurs normalisés.'],
          'score(u, i) = max(0, cosinus(embedding(intérêts), embedding(ressource)))',
          ['Premier téléchargement et chargement plus coûteux.', 'Le modèle tronque les textes au nombre de tokens qu’il accepte.', 'Les recommandations dépendent de la qualité des métadonnées.'],
          semantic=True, chapter=3, question='Comment dépasser les mots exacts grâce au sens ?'),
    entry('embeddings_mmr', 'Sentence Transformers + MMR', EmbeddingsMMR(), 'Associer proximité sémantique et diversité.',
          ['Calculer les scores sémantiques.', 'Retenir un ensemble de candidats.', 'Appliquer MMR avec la similarité sémantique entre ressources.'],
          'MMR(i) = λ × cosinus(profil, i) − (1 − λ) × max(cosinus(i, sélection))',
          ['Même modèle et mêmes limites que la variante embeddings.', 'Une diversité sémantique ne garantit pas une progression pédagogique.'],
          MMR, semantic=True, chapter=3, question='Comment diversifier des recommandations sémantiques ?'),
    entry('hybrid_content_mmr', 'TF-IDF + embeddings + MMR', HybridContentMMR(), 'Fusionner les représentations lexicales et sémantiques avant diversification.',
          ['Calculer les scores lexicaux et sémantiques entre 0 et 1.', 'Combiner les scores avec le poids α.', 'Combiner de la même façon les similarités entre contenus.', 'Appliquer MMR sur les meilleurs candidats de la fusion.'],
          'pertinence = α × TF-IDF + (1 − α) × embeddings ; puis MMR',
          ['Cette hybridation reste basée sur le contenu : aucun filtrage collaboratif.', 'Les cosinus ne sont pas des probabilités calibrées.', 'Les poids doivent être évalués sur un jeu de validation.'],
          {**MMR, 'alpha': _number(.5, 0, 1, 'α lexical', '1 = lexical uniquement ; 0 = sémantique uniquement. La variante utilise le modèle sémantique dans les deux cas.')},
          semantic=True, chapter=3, question='Comment combiner deux représentations du contenu avant de diversifier ?'),
    entry('content_history', 'Profil historique + contenu', ContentHistoryProfile(),
          'Construire le profil avec les vecteurs des ressources déjà appréciées, puis comparer au profil déclaré.',
          ['Extraire les ressources appréciées (favori, avis utile ou note ≥ 4).', 'Moyenner leurs vecteurs TF-IDF avec un poids par note.', 'Classer les ressources par cosinus avec ce profil historique.', 'Afficher côte à côte le classement historique et le classement des intérêts déclarés.', 'Si l’historique est insuffisant, utiliser explicitement le profil déclaré.'],
          'p_hist(u) = Σ w_ui × TF-IDF(i) / Σ w_ui ; score = cosinus(p_hist, TF-IDF(i))',
          ['Un historique ancien peut figer les recommandations.', 'Peu d’interactions : le profil déclaré reste la solution de repli.', 'Une absence d’interaction n’est pas un avis négatif.'],
          {'dataset': DATASET, 'target_user': TARGET_USER, 'min_history': _integer(2, 1, 20, 'Historique minimal', 'Nombre de ressources appréciées nécessaire avant d’utiliser le profil historique.'), 'weighting': _select('rating', [('rating', 'Pondérer par la note'), ('uniform', 'Poids uniforme')], 'Pondération', 'La note 4 ou 5 donne un poids plus fort que 4.')},
          chapter=3, question='Que recommander à partir de ce que l’apprenant a réellement apprécié ?'),

    # ------------------------------------------------------------------ Chapter 4
    entry('user_knn', 'User-KNN', UserKNN(),
          'Prédire une note à partir des apprenants les plus similaires.',
          ['Construire la matrice apprenant × ressource.', 'Centrer les notes par utilisateur (Pearson) ou utiliser le cosinus brut.', 'Garder les k voisins de similarité positive ayant au moins min_common observations communes.', 'Prédire μ_u + Σ s(u,v)(r(v,i) − μ_v) / Σ s(u,v).', 'Afficher les voisins, leurs similarités et la contribution de chacun.'],
          'r̂(u,i) = μ_u + Σ_v s(u,v) × (r(v,i) − μ_v) / Σ_v s(u,v)',
          ['Peu de voisins communs : repli populaire.', 'Les notes manquantes restent inconnues.', 'Le centrage change les similarités et doit être documenté.'],
          {'dataset': DATASET, 'target_user': TARGET_USER, 'k': _integer(3, 1, 20, 'k · voisins', 'Nombre maximal de voisins retenus.'), 'min_common': _integer(2, 1, 10, 'Observations communes', 'Nombre minimal de ressources notées en commun.'), 'similarity': _select('pearson', [('pearson', 'Pearson (notes centrées)'), ('cosine', 'Cosinus (notes brutes)')], 'Similarité', 'Pearson centre chaque utilisateur par sa moyenne ; le cosinus utilise les notes brutes.')},
          family='collaborative', chapter=4, question='Quels apprenants me ressemblent et qu’ont-ils aimé ?'),
    entry('item_knn', 'Item-KNN', ItemKNN(),
          'Prédire une note à partir des ressources similaires déjà notées.',
          ['Construire la matrice apprenant × ressource.', 'Calculer la similarité ajustée entre ressources sur les utilisateurs communs.', 'Garder les k ressources voisines déjà notées par l’apprenant.', 'Prédire μ_i + Σ s(i,j)(r(u,j) − μ_j) / Σ s(i,j).', 'Montrer les voisins item et leur contribution.'],
          'r̂(u,i) = μ_i + Σ_j s(i,j) × (r(u,j) − μ_j) / Σ s(i,j)',
          ['Une ressource sans voisin suffisant reçoit sa moyenne ou un repli.', 'Le nombre d’utilisateurs communs doit être contrôlé.', 'Une absence de note n’est pas une note négative.'],
          {'dataset': DATASET, 'target_user': TARGET_USER, 'k': _integer(3, 1, 20, 'k · voisins', 'Nombre maximal de ressources voisines.'), 'min_common': _integer(2, 1, 10, 'Observations communes', 'Nombre minimal d’utilisateurs communs.'), 'similarity': _select('pearson', [('pearson', 'Cosinus ajusté (centré utilisateur)'), ('cosine', 'Cosinus brut')], 'Similarité', 'Le cosinus ajusté retire la moyenne de chaque utilisateur avant de comparer les ressources.')},
          family='collaborative', chapter=4, question='Quelles ressources se ressemblent, et comment noter une nouvelle ressource ?'),

    # ------------------------------------------------------------------ Chapter 5
    entry('mf_sgd', 'Factorisation SGD explicite', MFExplicitSGD(),
          'Apprendre des facteurs latents par descente de gradient stochastique.',
          ['Initialiser les facteurs et les biais.', 'Parcourir les notes observées et mettre à jour biais et facteurs avec l’erreur.', 'Régulariser les paramètres.', 'Prédire μ + b_u + b_i + p_u · q_i et afficher le détail du calcul.'],
          'r̂(u,i) = μ + b_u + b_i + p_u · q_i',
          ['Modèle entraîné sur un jeu de démonstration synthétique.', 'Il doit être préparé avant l’essai.', 'Le nombre d’époques et la régularisation influencent le résultat.'],
          {'target_user': TARGET_USER}, family='collaborative', chapter=5, question='Comment résumer un apprenant et une ressource par des facteurs latents ?', trained=True, learner=False, demo_only=True),
    entry('mf_als', 'Factorisation ALS explicite', MFExplicitALS(),
          'Résoudre alternativement les facteurs utilisateur et item par moindres carrés.',
          ['Fixer les facteurs item et résoudre chaque utilisateur.', 'Fixer les facteurs utilisateur et résoudre chaque item.', 'Répéter et prédire μ + p_u · q_i.', 'Afficher le produit scalaire et les paramètres d’entraînement.'],
          'r̂(u,i) = μ + p_u · q_i',
          ['Modèle de démonstration préparé hors ligne.', 'Les notes manquantes ne sont pas des zéros.', 'ALS suppose un problème quadratique régularisé.'],
          {'target_user': TARGET_USER}, family='collaborative', chapter=5, question='Comment factoriser une matrice de notes creuse par moindres carrés alternés ?', trained=True, learner=False, demo_only=True),
    entry('als_implicit', 'ALS implicite', ALSImplicit(),
          'Transformer les interactions en préférences et en niveaux de confiance.',
          ['Marquer comme préférence les interactions positives.', 'Définir la confiance c_ui = 1 + α × force observée.', 'Résoudre alternativement les facteurs avec la pondération de confiance.', 'Classer les ressources non observées par p_u · q_i.'],
          'préférence p_ui ∈ {0,1} ; confiance c_ui = 1 + α × r_ui ; score = p_u · q_i',
          ['Une interaction absente n’est pas une préférence négative.', 'Le seuil et α sont des choix de modélisation.', 'Le modèle doit être préparé avant l’essai.'],
          {'target_user': TARGET_USER}, family='collaborative', chapter=5, question='Comment apprendre à partir d’interactions implicites plutôt que de notes ?', trained=True, learner=False, demo_only=True),
    entry('svd_truncated', 'SVD tronquée', TruncatedSVDRecommender(),
          'Décomposer la matrice de notes centrées et reconstruire une approximation de rang réduit.',
          ['Centrer les notes par la moyenne utilisateur.', 'Remplacer les cases manquantes par 0 (hypothèse explicite).', 'Appliquer TruncatedSVD et reconstruire la matrice.', 'Prédire μ_u + reconstruction(u,i).'],
          'M ≈ U Σ Vᵀ ; r̂(u,i) = μ_u + (U Σ Vᵀ)[u,i]',
          ['Les zéros de remplissage ne sont pas des notes négatives.', 'La SVD est une démonstration de réduction de dimension.', 'Le modèle doit être préparé avant l’essai.'],
          {'target_user': TARGET_USER}, family='collaborative', chapter=5, question='Comment approximer une matrice de notes par un petit nombre de composantes ?', trained=True, learner=False, demo_only=True),

    # ------------------------------------------------------------------ Chapter 6
    entry('bpr_mf', 'BPR-MF', BPRMF(),
          'Apprendre à classer une paire préférée plutôt qu’à prédire une note exacte.',
          ['Former des paires (u, i positif, j non observé).', 'Maximiser σ(p_u · q_i − p_u · q_j).', 'Mettre à jour les facteurs par SGD.', 'Afficher une paire d’entraînement et un exemple de score.'],
          'L_BPR = −ln σ(p_u · q_i − p_u · q_j) + λ‖Θ‖²',
          ['L’item non observé est un négatif échantillonné, pas un avis négatif confirmé.', 'Le modèle doit être préparé.', 'La qualité dépend de l’échantillonnage.'],
          {'target_user': TARGET_USER}, family='ranking', chapter=6, question='Comment optimiser directement l’ordre des ressources ?', trained=True, learner=False, demo_only=True),
    entry('warp', 'WARP', WARPMF(),
          'Rééchantillonner les négatifs jusqu’à violer une marge de classement.',
          ['Tirer un positif (u, i).', 'Tirer un négatif j non observé et vérifier 1 − (s_ui − s_uj) > 0.', 'Répéter jusqu’à trouver une violation, puis pondérer par le rang du négatif.', 'Afficher la marge avant mise à jour et le nombre de tirages.'],
          'marge = 1 − (p_u · q_i − p_u · q_j) ; mise à jour pondérée par ln((|I|−1)/rang)',
          ['Le nombre maximal de tirages borne le coût.', 'Un négatif échantillonné n’est pas une opinion négative.', 'Le modèle doit être préparé.'],
          {'target_user': TARGET_USER}, family='ranking', chapter=6, question='Comment se concentrer sur les paires qui violent la marge ?', trained=True, learner=False, demo_only=True),
    entry('lambdamart', 'LambdaMART', LambdaMARTRecommender(),
          'Réordonner les candidats d’un apprenant avec un véritable moteur LambdaMART.',
          ['Créer un groupe de candidats par apprenant.', 'Calculer les variables : score de contenu, score collaboratif, popularité, moyennes.', 'Entraîner LightGBM avec l’objectif lambdarank.', 'Afficher les variables, les groupes, l’importance et le score prédit.'],
          'gradient Λ = Σ |ΔNDCG| × σ(s_i − s_j) ; arbres boostés LightGBM',
          ['Nécessite LightGBM et une préparation du modèle.', 'Les ressources non observées sont exclues de l’entraînement, pas étiquetées négatives.', 'Les variables doivent être calculées sans fuite temporelle.'],
          {'target_user': TARGET_USER}, family='ranking', chapter=6, question='Comment apprendre un classement supervisé à partir de plusieurs variables ?', trained=True, learner=False, demo_only=True),

    # ------------------------------------------------------------------ Chapter 7
    entry('hybrid_weighted', 'Hybride pondéré TF-IDF + Item-KNN', WeightedHybrid(),
          'Fusionner un score de contenu et un score collaboratif après normalisation.',
          ['Calculer le score TF-IDF du profil déclaré.', 'Calculer la prédiction Item-KNN.', 'Normaliser chaque score par min-max sur les candidats.', 'Combiner α × contenu + (1 − α) × collaboratif.', 'Afficher les scores bruts, normalisés et le traitement d’un score absent.'],
          'score(i) = α × norm(contenu(i)) + (1 − α) × norm(collaboratif(i))',
          ['Un score collaboratif absent est traité comme 0 après normalisation, jamais comme une note négative.', 'Les échelles doivent être normalisées.', 'Si tout le collaboratif manque, le contenu est utilisé seul avec un repli déclaré.'],
          {'dataset': DATASET, 'target_user': TARGET_USER, 'alpha': _number(.5, 0, 1, 'α contenu', '1 = contenu seul ; 0 = collaboratif seul.'), 'k': _integer(3, 1, 20, 'k · voisins', 'Voisins Item-KNN.'), 'min_common': _integer(2, 1, 10, 'Observations communes', 'Support minimal Item-KNN.')},
          family='hybrid', chapter=7, question='Comment combiner deux familles de méthodes aux échelles différentes ?'),
    entry('hybrid_switch', 'Hybride commutant contenu / collaboratif', SwitchingHybrid(),
          'Utiliser le contenu quand l’historique est insuffisant, puis le collaboratif quand il devient exploitable.',
          ['Compter les interactions de l’apprenant.', 'Si le compte est inférieur au seuil, utiliser TF-IDF sur les intérêts.', 'Sinon utiliser Item-KNN.', 'Afficher la branche choisie, le compte et le seuil.'],
          'branche = contenu si n_u < τ ; sinon collaboratif',
          ['Le seuil est un choix de conception.', 'Un historique court peut être bruité.', 'Le mode démonstration compare u11 (2 interactions, branche contenu) et u12 (3 interactions, branche collaborative).'],
          {'dataset': DATASET, 'target_user': TARGET_USER, 'switch_threshold': _integer(3, 1, 50, 'Seuil τ', 'Nombre d’interactions à partir duquel le collaboratif est utilisé.'), 'k': _integer(3, 1, 20, 'k · voisins', 'Voisins Item-KNN.'), 'min_common': _integer(2, 1, 10, 'Observations communes', 'Support minimal Item-KNN.')},
          family='hybrid', chapter=7, question='Que faire pour un nouvel apprenant, puis quand les données arrivent ?'),
    entry('hybrid_cascade', 'Hybride en cascade', CascadeHybrid(),
          'Un premier moteur sélectionne les candidats, un second les réordonne.',
          ['Le contenu TF-IDF sélectionne un pool de candidats.', 'Item-KNN calcule un score collaboratif pour ce pool.', 'Réordonner le pool ; conserver le contenu si le collaboratif manque.', 'Afficher le classement avant et après.'],
          'pool = top_p TF-IDF ; classement final = tri par score Item-KNN(pool)',
          ['Un bon candidat absent du pool contenu ne peut pas être récupéré.', 'Le réordonnancement hérite des limites d’Item-KNN.', 'Si le collaboratif manque, la cascade est explicitement contenu seul.'],
          {'dataset': DATASET, 'target_user': TARGET_USER, 'pool_size': _integer(6, 1, 50, 'Taille du pool', 'Nombre de candidats retenus par le contenu.'), 'k': _integer(3, 1, 20, 'k · voisins', 'Voisins Item-KNN.'), 'min_common': _integer(2, 1, 10, 'Observations communes', 'Support minimal Item-KNN.')},
          family='hybrid', chapter=7, question='Comment combiner rappel du contenu et précision du collaboratif ?'),

    # ------------------------------------------------------------------ Filtering / rules
    entry('rule_profile', 'Règles profil → contenu', RuleBasedProfile(),
          'Appliquer des règles explicites entre les intérêts déclarés et les métadonnées (thème, tags, texte).',
          ['Extraire les mots-clés du profil déclaré.', 'Attribuer +2 pour une correspondance thème, +1 pour tags/texte.', 'Trier par score de règles puis popularité.', 'Afficher les règles satisfaites pour chaque ressource recommandée.', 'Si aucune règle ne correspond, repli explicite sur la popularité.'],
          'score(i) = 2×|intérêts ∩ thème(i)| + 1×|intérêts ∩ tags(i)| + 1×|intérêts ∩ texte(i)|',
          ['Règles simples et transparentes, mais pas de pondération apprise.', 'Dépend de la qualité des métadonnées et des intérêts déclarés.', 'Profil vide ou sans recouvrement : repli popularité.'],
          family='filtering', chapter=7, question='Comment recommander avec des règles explicites et auditables ?'),
    entry('unseen_popularity', 'Non déjà vu + popularité', UnseenPopularity(),
          'Exclure les ressources déjà consultées par l’apprenant, puis classer le reste par popularité.',
          ['Identifier les ressources ayant déjà une interaction connue pour l’apprenant.', 'Exclure ces ressources des candidats.', 'Classer les candidats restants par popularité.', 'Si tout a déjà été vu, afficher un repli explicite (pas d’exclusion).'],
          'candidats = {i | i non vu par u} ; score(i)=popularité(i)',
          ['Règle utile pour éviter les répétitions, mais non personnalisée au-delà de l’exclusion.', 'Une absence d’interaction est traitée comme inconnue (non vu).', 'Sur un petit catalogue, le filtre peut vite se vider.'],
          {'dataset': DATASET, 'target_user': TARGET_USER},
          family='filtering', chapter=7, question='Comment éviter de recommander ce que l’apprenant a déjà consulté ?'),

    # ------------------------------------------------------------------ Legacy reference
    entry('content', 'Similarité lexicale historique', LegacyContent(), 'Référence Jaccard conservée pour compatibilité avec les premières versions.',
          ['Comparer les ensembles de mots du profil et de chaque ressource.'],
          'Jaccard(A, B) = |A ∩ B| / |A ∪ B|',
          ['Pas de pondération TF-IDF ni de compréhension sémantique.'],
          family='baselines', chapter=3, question='Quelle est la référence lexicale historique du projet ?'),
]
REGISTRY = {row['id']: row for row in ENTRIES}


def describe(row, include_source=False):
    result = {key: value for key, value in row.items() if key != 'algorithm'}
    state = encoder.status()
    if row['semantic']:
        result['available'] = state['state'] == 'ready'
        result['model_status'] = state
    elif row['trained']:
        trained_state = model_status(row['id'])
        result['available'] = trained_state['state'] == 'ready'
        result['model_status'] = trained_state
    else:
        result['available'] = True
        result['model_status'] = None
    if include_source:
        own_file = row['algorithm'].__class__.__module__.rsplit('.', 1)[-1] + '.py'
        companions = ['base.py', 'popular.py']
        if row['id'] in ('tfidf', 'tfidf_mmr', 'hybrid_content_mmr', 'content_history', 'hybrid_weighted', 'hybrid_switch', 'hybrid_cascade'):
            companions.append('text_features.py')
        if 'lambda' in row['parameters']:
            companions.append('mmr.py')
        if row['semantic']:
            companions.append('semantic.py')
        if row['id'] in ('random', 'popular', 'recent_popularity', 'regularized_mean', 'epsilon_greedy', 'ucb1', 'thompson_sampling'):
            companions.extend(['baselines.py', 'datasets.py', 'sources.py'])
        if row['id'] in ('content_history',):
            companions.extend(['datasets.py', 'sources.py'])
        if row['id'] in ('user_knn', 'item_knn'):
            companions.extend(['knn.py', 'datasets.py', 'sources.py'])
        if row['trained']:
            companions.extend(['factorization.py', 'model_store.py', 'training.py', 'datasets.py', 'sources.py'])
            if row['id'] == 'lambdamart':
                companions.extend(['ltr.py', 'knn.py'])
        if row['family'] == 'hybrid':
            companions.extend(['hybrid.py', 'knn.py', 'datasets.py', 'sources.py'])
        if row['family'] == 'filtering':
            companions.extend(['rules.py', 'datasets.py', 'sources.py'])
        # Only files derived from this fixed registry are readable. No client paths.
        root = Path(__file__).resolve().parent
        result['sources'] = [{'path': 'app/recommenders/' + filename, 'content': (root / filename).read_text(encoding='utf-8')} for filename in dict.fromkeys([own_file, *companions])]
    return result
