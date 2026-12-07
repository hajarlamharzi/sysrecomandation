import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { api } from './api'
import './algorithms.css'

type ParameterValue = number | string | boolean
type ParameterOption = { value: string; label: string }
type Parameter = { default: ParameterValue; min?: number; max?: number; label: string; help: string; type?: string; options?: ParameterOption[] }
type ModelStatus = {
  state: string
  model?: string
  command?: string
  artifact?: string
  error?: string | null
  requested_revision?: string
  resolved_revision?: string | null
  device?: string
  lightgbm_version?: string
  [key: string]: unknown
}
type Algorithm = {
  id: string
  name: string
  family: string
  chapter: number
  question: string
  version: string
  summary: string
  steps: string[]
  formula: string
  limitations: string[]
  parameters: Record<string, Parameter>
  semantic: boolean
  trained: boolean
  learner: boolean
  demo_only: boolean
  available: boolean
  model_status: ModelStatus | null
  sources?: { path: string; content: string }[]
}
type Catalogue = { families: { id: string; name: string; description: string }[]; algorithms: Algorithm[] }
type ResultItem = { id: string; title: string; score: number; kind?: string; demo?: boolean; estimated_reward?: number; description?: string }
type Result = { algorithm: string; effective_algorithm: string; fallback: boolean; version: string; elapsed_ms: number; reason: string; parameters: Record<string, ParameterValue>; metadata: Record<string, unknown>; items: ResultItem[] }
type Metric = { method: string; precision_at_k: number; recall_at_k: number; ndcg_at_k: number; evaluated_users: number }
type Evaluation = {
  source: string
  demo: boolean
  origin: string
  k: number
  cutoff: number
  evaluated_users: number
  relevance: string
  candidate_rule: string
  metrics: Metric[]
  per_user: Record<string, Record<string, unknown>>
  notes: string
}

const stateLabel: Record<string, string> = {
  not_prepared: 'À préparer',
  not_installed: 'Dépendances à installer',
  loading: 'Préparation en cours…',
  ready: 'Prêt',
  error: 'Préparation échouée',
}

const keyLabels: Record<string, string> = {
  algorithm: 'Algorithme', effective_algorithm: 'Algorithme effectif', fallback: 'Repli', demo: 'Démonstration',
  dataset: 'Jeu de données', dataset_origin: 'Origine des données', target_user: 'Apprenant cible', target_ratings: 'Notes de l’apprenant',
  seed: 'Graine', trials: 'Essais', arms: 'Options', counts: 'Tirages', successes: 'Succès', cumulative: 'Récompense cumulée',
  comparison: 'Comparaison des politiques', choices_first_30: '30 premiers choix', method: 'Méthode', total_reward: 'Récompense totale',
  mean_reward: 'Récompense moyenne', regret: 'Regret', best_arm: 'Meilleure option', best_estimated_arm: 'Meilleure option estimée',
  true_probability: 'Probabilité vraie', estimated_reward: 'Récompense estimée', pulls: 'Tirages', simulator: 'Simulateur',
  scenario: 'Scénario', initialisation: 'Initialisation', reading: 'Lecture', formula: 'Formule', example: 'Exemple de calcul',
  neighbours: 'Voisins', neighbours_items: 'Ressources voisines', predictions: 'Prédictions', prediction: 'Prédiction',
  similarity: 'Similarité', common: 'Observations communes', contribution: 'Contribution', neighbour: 'Voisin',
  neighbour_item: 'Ressource voisine', rating: 'Note', neighbour_mean: 'Moyenne du voisin', neighbour_item_mean: 'Moyenne de la ressource',
  rating_given: 'Note donnée', user_mean: 'Moyenne de l’apprenant', item_mean: 'Moyenne de la ressource', global_mean: 'Moyenne globale',
  regularization: 'Régularisation', min_ratings: 'Notes minimales', min_common: 'Observations communes minimales', min_history: 'Historique minimal',
  item_stats: 'Statistiques par ressource', low_count_item: 'Ressource peu notée', high_count_item: 'Ressource très notée',
  history: 'Historique apprécié', history_count: 'Ressources appréciées', history_top: 'Classement historique',
  declared_top: 'Classement des intérêts déclarés', profile_weights: 'Poids du profil', weighting: 'Pondération',
  fallback_reason: 'Raison du repli', components: 'Composantes de la fusion', content_raw: 'Contenu brut',
  content_normalized: 'Contenu normalisé', collaborative_raw: 'Collaboratif brut', collaborative_normalized: 'Collaboratif normalisé',
  missing_collaborative: 'Collaboratif manquant', missing_count: 'Scores collaboratifs manquants', final: 'Score final',
  missing_policy: 'Traitement des valeurs manquantes', normalization: 'Normalisation', component_ranges: 'Plages de normalisation',
  branch: 'Branche choisie', switch_threshold: 'Seuil de commutation', decision: 'Décision', first_stage: 'Premier étage',
  second_stage: 'Second étage', before: 'Avant (contenu)', after: 'Après (collaboratif)', pool_size: 'Taille du pool',
  content_score: 'Score de contenu', collaborative_score: 'Score collaboratif', factors: 'Facteurs latents',
  model_state: 'État du modèle', seen_excluded: 'Ressources déjà vues exclues', feature_names: 'Variables',
  feature_importance_gain: 'Importance des variables', feature_rows: 'Variables des candidats', groups: 'Groupes de candidats',
  group_sizes: 'Tailles des groupes', label_rule: 'Règle d’étiquetage', candidate_rule: 'Règle des candidats',
  engine: 'Moteur', lightgbm_version: 'Version LightGBM', params: 'Paramètres d’entraînement', labels: 'Étiquettes',
  pair_example: 'Paire d’entraînement', margin_example: 'Exemple de marge', sampling: 'Échantillonnage',
  positive_item: 'Ressource préférée', sampled_unobserved_item: 'Ressource non observée', violating_negative_item: 'Négatif violant la marge',
  score_difference_before: 'Écart avant mise à jour', sigmoid: 'Sigmoïde', pairwise_loss: 'Perte de paire',
  positive_rating: 'Note positive', margin_target: 'Marge cible', margin_before: 'Marge avant', rank_weight: 'Poids de rang',
  sampled_negatives_until_violation: 'Négatifs tirés avant violation', note: 'Note', details: 'Détail du calcul',
  factor_dot_product: 'Produit scalaire des facteurs', user_bias: 'Biais apprenant', item_bias: 'Biais ressource',
  training: 'Entraînement', epochs: 'Époques', learning_rate: 'Pas d’apprentissage', observed_ratings: 'Notes observées',
  positive_pairs: 'Paires positives', preference_rule: 'Règle de préférence', alpha: 'Alpha', confidence_note: 'Confiance',
  explained_variance: 'Variance expliquée', reconstructed_component: 'Composante reconstruite', hypothesis: 'Hypothèse',
  window_days: 'Fenêtre (jours)', draw_definition: 'Tirage aléatoire', tie_rule: 'Règle d’égalité',
  exclusion: 'Exclusion', users: 'Apprenants', items: 'Ressources', target_ratings_count: 'Notes observées',
  components_count: 'Composantes', content_info: 'Informations contenu', collaborative_info: 'Informations collaboratif',
  availability: 'Disponibilité', models: 'Modèles combinés', decision_rule: 'Règle de décision', origin: 'Origine',
  candidate_pool: 'Candidats', lambda: 'Lambda MMR', k: 'Voisins K', similarity_label: 'Similarité',
}

function humanKey(key: string) {
  return keyLabels[key] || key.replaceAll('_', ' ')
}

function formatValue(value: unknown) {
  if (value === null || value === undefined || value === '') return '—'
  if (typeof value === 'boolean') return value ? 'Oui' : 'Non'
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(4)
  return String(value)
}

function isPrimitive(value: unknown) {
  return value === null || ['string', 'number', 'boolean'].includes(typeof value)
}

function Series({ values }: { values: number[] }) {
  if (values.length < 2) return <code>{values.map(formatValue).join(', ')}</code>
  const low = Math.min(...values), high = Math.max(...values), span = high - low || 1
  const points = values.map((value, index) => `${(index / (values.length - 1)) * 100},${28 - ((value - low) / span) * 24}`).join(' ')
  return <div className="series"><svg viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden="true"><polyline points={points} /></svg><span>{formatValue(low)} → {formatValue(high)} · {values.length} points</span></div>
}

function DataTable({ rows }: { rows: unknown[] }) {
  const objects = rows.filter((row): row is Record<string, unknown> => Boolean(row) && typeof row === 'object' && !Array.isArray(row))
  if (!objects.length) return <div className="chips">{rows.slice(0, 30).map((row, index) => <span key={index}>{formatValue(row)}</span>)}</div>
  const columns = Array.from(new Set(objects.flatMap(row => Object.keys(row)))).slice(0, 8)
  return <div className="metadata-table-wrap"><table><thead><tr>{columns.map(column => <th key={column}>{humanKey(column)}</th>)}</tr></thead><tbody>{objects.slice(0, 12).map((row, index) => <tr key={index}>{columns.map(column => <td key={column}>{isPrimitive(row[column]) ? formatValue(row[column]) : <code>{JSON.stringify(row[column])}</code>}</td>)}</tr>)}</tbody></table>{objects.length > 12 && <p className="small muted">Affichage des 12 premières lignes sur {objects.length}.</p>}</div>
}

function ValueView({ value, depth = 0 }: { value: unknown; depth?: number }) {
  if (isPrimitive(value)) return <span>{formatValue(value)}</span>
  if (Array.isArray(value)) {
    if (value.every(item => typeof item === 'number')) return <Series values={value as number[]} />
    if (depth >= 3) return <code>{JSON.stringify(value)}</code>
    return <DataTable rows={value} />
  }
  if (depth >= 3) return <code>{JSON.stringify(value)}</code>
  const entries = Object.entries(value as Record<string, unknown>)
  if (!entries.length) return <span>—</span>
  return <dl className="metadata-grid">{entries.map(([key, child]) => <div className={isPrimitive(child) ? '' : 'wide'} key={key}><dt>{humanKey(key)}</dt><dd><ValueView value={child} depth={depth + 1} /></dd></div>)}</dl>
}

function BanditPanel({ metadata }: { metadata: Record<string, unknown> }) {
  const comparison = Array.isArray(metadata.comparison) ? metadata.comparison.filter((row): row is Record<string, unknown> => Boolean(row) && typeof row === 'object' && !Array.isArray(row)) : []
  const arms = Array.isArray(metadata.arms) ? metadata.arms.filter((row): row is Record<string, unknown> => Boolean(row) && typeof row === 'object' && !Array.isArray(row)) : []
  if (!comparison.length && !arms.length) return null
  const maximum = Math.max(1, ...comparison.map(row => Number(row.total_reward) || 0))
  return <div className="bandit-panel"><div className="panel-heading"><h3>Simulateur de bandit</h3><span className="small muted">Même scénario, même graine et même nombre d’essais pour les trois politiques.</span></div>{arms.length > 0 && <DataTable rows={arms} />}{comparison.length > 0 && <div className="comparison-bars">{comparison.map(row => <div key={String(row.method)} className="comparison-row"><span>{String(row.method)}</span><div><i style={{ width: `${Math.max(2, ((Number(row.total_reward) || 0) / maximum) * 100)}%` }} /></div><code>{formatValue(row.total_reward)} · regret {formatValue(row.regret)}</code></div>)}</div>}<Series values={Array.isArray(metadata.cumulative) ? metadata.cumulative as number[] : []} /></div>
}

function EvaluationPanel() {
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null)
  const [k, setK] = useState(5), [source, setSource] = useState('auto'), [busy, setBusy] = useState(false), [error, setError] = useState('')
  async function run(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('')
    try { setEvaluation(await api<Evaluation>(`/admin/evaluation?k=${k}&source=${source}`)) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  return <section className="detail evaluation-panel"><span className="eyebrow">CHAPITRE 8 · ÉVALUATION HORS LIGNE</span><h2>Comparer dans les mêmes conditions</h2><p className="small muted">Même coupure temporelle, même population, mêmes candidats et mêmes exclusions pour toutes les méthodes. Une ressource pertinente est une note observée ≥ 4 après la coupure. Une absence reste inconnue.</p><form className="algorithm-form compact-form" onSubmit={run}><div className="algorithm-parameters"><label>K<input type="number" min="1" max="20" value={k} onChange={event => setK(Number(event.target.value))} /></label><label>Source<select value={source} onChange={event => setSource(event.target.value)}><option value="auto">Auto (réel si possible)</option><option value="demo">Démonstration</option><option value="live">Interactions réelles</option></select></label></div><button className="secondary" disabled={busy}>{busy ? 'Évaluation…' : 'Lancer l’évaluation'}</button></form>{error && <p className="alert" role="alert">{error}</p>}{evaluation && <div className="evaluation-results"><p role="status"><span className={`badge ${evaluation.demo ? 'demo' : 'live'}`}>{evaluation.demo ? 'DÉMONSTRATION' : 'DONNÉES RÉELLES'}</span> {evaluation.origin}</p><p className="small">Coupure au jour {evaluation.cutoff} · {evaluation.evaluated_users} apprenants · K = {evaluation.k}</p><div className="metadata-table-wrap"><table><thead><tr><th>Méthode</th><th>Precision@K</th><th>Recall@K</th><th>NDCG@K</th></tr></thead><tbody>{evaluation.metrics.map(row => <tr key={row.method}><td>{row.method}</td><td>{row.precision_at_k.toFixed(3)}</td><td>{row.recall_at_k.toFixed(3)}</td><td>{row.ndcg_at_k.toFixed(3)}</td></tr>)}</tbody></table></div><p className="small muted">{evaluation.relevance}. {evaluation.candidate_rule}</p><p className="small muted">{evaluation.notes}</p><details><summary>Détail par apprenant</summary><ValueView value={evaluation.per_user} /></details></div>}</section>
}

export function Algorithms({ mode = 'admin' }: { mode?: 'admin' | 'learner' }) {
  const [catalogue, setCatalogue] = useState<Catalogue | null>(null)
  const [family, setFamily] = useState('content'), [id, setId] = useState('tfidf')
  const [algorithm, setAlgorithm] = useState<Algorithm | null>(null)
  const [source, setSource] = useState(0), [model, setModel] = useState<ModelStatus | null>(null), [trainedModel, setTrainedModel] = useState<ModelStatus | null>(null)
  const [interests, setInterests] = useState('recommandation, apprentissage'), [limit, setLimit] = useState(6)
  const [parameters, setParameters] = useState<Record<string, ParameterValue>>({})
  const [result, setResult] = useState<Result | null>(null), [busy, setBusy] = useState(false)
  const [error, setError] = useState(''), [revision, setRevision] = useState(0)
  useEffect(() => {
    let active = true
    api<Catalogue>(mode === 'admin' ? '/admin/algorithms' : '/algorithms').then(data => { if (active) setCatalogue(data) }).catch(e => { if (active) setError(e.message) })
    return () => { active = false }
  }, [revision])
  useEffect(() => {
    let active = true
    setAlgorithm(null); setResult(null); setSource(0); setError(''); setModel(null); setTrainedModel(null)
    if (id) api<Algorithm>(`${mode === 'admin' ? '/admin/algorithms' : '/algorithms'}/${id}`).then(data => {
      if (!active) return
      setAlgorithm(data)
      setParameters(Object.fromEntries(Object.entries(data.parameters).map(([key, value]) => [key, value.default])))
      if (data.semantic) setModel(data.model_status)
      if (data.trained) setTrainedModel(data.model_status)
    }).catch(e => { if (active) setError(e.message) })
    return () => { active = false }
  }, [id])
  useEffect(() => {
    if (model?.state !== 'loading') return
    let active = true
    const timer = window.setInterval(() => {
      api<ModelStatus>('/admin/semantic-model').then(data => {
        if (!active) return
        setModel(data)
        if (data.state !== 'loading') setRevision(r => r + 1)
      }).catch(e => { if (active) setError(e.message) })
    }, 3000)
    return () => { active = false; clearInterval(timer) }
  }, [model?.state])
  function chooseFamily(value: string) {
    setFamily(value); setId(catalogue?.algorithms.find(a => a.family === value)?.id || '')
  }
  async function prepare() {
    setError(''); setBusy(true)
    try { setModel(await api<ModelStatus>('/admin/semantic-model/prepare', { method: 'POST' })) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  async function prepareTrained() {
    if (!algorithm) return
    setError(''); setBusy(true)
    try {
      const state = await api<ModelStatus>(`/admin/recommender-models/${algorithm.id}/prepare`, { method: 'POST' })
      setTrainedModel(state); setAlgorithm({ ...algorithm, available: state.state === 'ready', model_status: state })
      setRevision(r => r + 1)
    } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  async function preview(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError(''); setResult(null)
    try { const base = mode === 'admin' ? '/admin/algorithms' : '/algorithms'; setResult(await api<Result>(`${base}/${id}/preview`, { method: 'POST', body: JSON.stringify({ interests: interests.split(',').map(v => v.trim()).filter(Boolean), limit, parameters }) })) }
    catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  function changeParameter(key: string, spec: Parameter, raw: string | boolean) {
    let value: ParameterValue = raw
    if (spec.type === 'boolean') value = Boolean(raw)
    else if (spec.type === 'select') value = String(raw)
    else value = Number(raw)
    setParameters({ ...parameters, [key]: value })
  }
  const selectedFamily = catalogue?.families.find(f => f.id === family)
  const metadata = result?.metadata || {}
  return <section className="algorithm-lab"><span className="eyebrow">COMPRENDRE · LIRE LE CODE · EXPÉRIMENTER</span><h1>Les algorithmes de recommandation</h1><p className="muted">Chaque méthode possède son module et utilise la même interface de classement. Les chapitres 2 à 7 sont exécutés réellement côté serveur, avec un repli explicite et des données de démonstration clairement identifiées.</p>
    {error && <p className="alert" role="alert">{error}</p>}
    <div className="algorithm-layout"><nav className="algorithm-menu" aria-label="Familles d'algorithmes">{catalogue?.families.map(f => <div key={f.id}><button className={family === f.id ? 'active' : ''} aria-pressed={family === f.id} onClick={() => chooseFamily(f.id)}>{f.name}<small>{catalogue.algorithms.filter(a => a.family === f.id).length}</small></button>{family === f.id && catalogue.algorithms.filter(a => a.family === f.id).map(a => <button className={`algorithm-child ${id === a.id ? 'selected' : ''}`} key={a.id} aria-pressed={id === a.id} onClick={() => setId(a.id)}>{a.name}</button>)}</div>)}</nav>
    <div className="algorithm-content">{!id ? <section className="detail"><h2>{selectedFamily?.name}</h2><p>{selectedFamily?.description}</p><p className="muted">Aucun algorithme implémenté dans cette famille pour le moment.</p></section> : algorithm ? <>
      <section className="detail"><div className="algorithm-title"><div><span className="eyebrow">{selectedFamily?.name}{algorithm.chapter ? ` · Chapitre ${algorithm.chapter}` : ''} · V{algorithm.version}</span><h2>{algorithm.name}</h2></div><div className="badges">{algorithm.demo_only && <span className="badge demo">DÉMONSTRATION</span>}{algorithm.trained && <span className="badge model">MODÈLE ENTRAÎNÉ</span>}{!algorithm.trained && !algorithm.demo_only && <span className="badge live">CATALOGUE RÉEL</span>}</div></div>{algorithm.question && <p className="algorithm-question">{algorithm.question}</p>}<p>{algorithm.summary}</p><div className="formula">{algorithm.formula}</div><ol>{algorithm.steps.map(step => <li key={step}>{step}</li>)}</ol><h3>Entrées et valeurs par défaut</h3><p className="small">Profil : intérêts déclarés ou historique selon la méthode. Ressources : titre, thème, mots-clés et description. Les fichiers PDF et vidéos ne sont pas analysés automatiquement.</p>{Object.keys(algorithm.parameters).length > 0 ? <div className="metadata-table-wrap"><table><thead><tr><th>Paramètre</th><th>Type</th><th>Défaut</th><th>Rôle</th></tr></thead><tbody>{Object.entries(algorithm.parameters).map(([key, spec]) => <tr key={key}><td>{spec.label}</td><td>{spec.type || 'number'}</td><td><code>{formatValue(spec.default)}</code></td><td>{spec.help}</td></tr>)}</tbody></table></div> : <p className="small muted">Cette méthode ne prend aucun paramètre.</p>}<h3>Limites illustratives</h3><ul>{algorithm.limitations.map(limitation => <li key={limitation}>{limitation}</li>)}</ul></section>

      {mode === 'admin' && algorithm.semantic && <section className="detail"><h3>Modèle sémantique local</h3><p><strong role="status">{stateLabel[model?.state || 'not_prepared']}</strong></p><code className="model-name">{model?.model}</code><p className="small">Révision : {model?.resolved_revision || model?.requested_revision} · CPU</p><p className="muted small">La première préparation télécharge le modèle. Les encodages suivants sont exécutés localement ; les intérêts et ressources ne sont pas envoyés au service de téléchargement.</p>{model?.error && <p role="alert">{model.error}</p>}<button className="secondary" disabled={busy || model?.state === 'loading' || model?.state === 'ready'} onClick={() => void prepare()}>{model?.state === 'ready' ? 'Modèle prêt' : 'Préparer le modèle'}</button></section>}

      {mode === 'admin' && algorithm.trained && <section className="detail"><h3>Modèle entraîné de démonstration</h3><p><strong role="status">{stateLabel[trainedModel?.state || 'not_prepared']}</strong></p><p className="small">Les modèles sont préparés hors ligne sur le jeu synthétique <code>DEMO_RATINGS</code>. Ils ne sont jamais présentés comme des recommandations réelles.</p><div className="metadata-grid"><div><dt>Commande</dt><dd><code>{trainedModel?.command}</code></dd></div><div><dt>Artefact</dt><dd><code>{trainedModel?.artifact}</code></dd></div>{trainedModel?.lightgbm_version && <div><dt>LightGBM</dt><dd>{trainedModel.lightgbm_version}</dd></div>}</div>{trainedModel?.error && <p role="alert">{trainedModel.error}</p>}<button className="secondary" disabled={busy || trainedModel?.state === 'ready'} onClick={() => void prepareTrained()}>{trainedModel?.state === 'ready' ? 'Modèle préparé' : 'Préparer le modèle'}</button></section>}

      <section className="detail"><h3>Lancer l’essai</h3><p className="small muted">Ce profil de test ne modifie aucun compte. Les brouillons et archives sont exclus. Le jeu de démonstration est explicitement étiqueté dans les résultats.</p><form className="algorithm-form" onSubmit={preview}><label>Centres d’intérêt séparés par des virgules<input value={interests} onChange={event => setInterests(event.target.value)}/></label><div className="algorithm-parameters"><label>K · nombre de résultats<input type="number" min="1" max="20" required value={limit} onChange={event => setLimit(Number(event.target.value))}/></label>{Object.entries(algorithm.parameters).map(([key, spec]) => {
        const min = key === 'candidate_pool' ? Math.max(Number(spec.min ?? 1), limit) : spec.min
        if (spec.type === 'select') return <label key={key}>{spec.label}<select value={String(parameters[key] ?? spec.default)} onChange={event => changeParameter(key, spec, event.target.value)}>{spec.options?.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}</select><small>{spec.help}</small></label>
        if (spec.type === 'boolean') return <label key={key} className="checkbox-label">{spec.label}<input type="checkbox" checked={Boolean(parameters[key] ?? spec.default)} onChange={event => changeParameter(key, spec, event.target.checked)}/><small>{spec.help}</small></label>
        return <label key={key}>{spec.label}<input type="number" min={min} max={spec.max} step={spec.type === 'integer' ? '1' : '.05'} required value={Number(parameters[key] ?? spec.default)} onChange={event => changeParameter(key, spec, event.target.value)}/><small>{spec.help}</small></label>
      })}</div><button className="primary" disabled={busy}>{busy ? 'Calcul en cours…' : 'Lancer l’essai'}</button></form>
      {result && <div className="algorithm-results"><p role="status"><span className={`badge ${String(metadata.demo) === 'true' ? 'demo' : 'live'}`}>{metadata.demo ? 'DÉMONSTRATION' : 'CATALOGUE RÉEL'}</span> {result.fallback ? `Repli explicite : ${result.effective_algorithm}. ` : ''}{result.reason} · {result.elapsed_ms} ms</p>{result.items.length ? <ol>{result.items.map(item => <li key={item.id}><span>{item.title}<small>{item.demo ? 'Donnée de démonstration' : item.kind === 'video' ? 'Vidéo' : 'Document'}{item.description ? ` · ${item.description}` : ''}</small></span><code>{item.score.toFixed(4)}</code></li>)}</ol> : <p>Aucun contenu actif dans le catalogue.</p>}<p className="small muted">Les scores affichés mesurent la pertinence ou la préférence apprise selon la méthode. Les détails de calcul, les composantes et les replis sont conservés ci-dessous.</p>{Boolean(metadata.simulator) && <BanditPanel metadata={metadata} />}<details open={Boolean(metadata.example)}><summary>Détails de l’exécution et du calcul</summary><ValueView value={metadata} /></details></div>}
      </section>

      {mode === 'admin' && <EvaluationPanel />}

      <section className="detail"><h3>Implémentation utilisée par l’application</h3><p className="small muted">Le module de l’algorithme et ses fonctions partagées sont lus depuis le code du serveur. Cette vue est en lecture seule.</p><label>Fichier<select value={source} onChange={event => setSource(Number(event.target.value))}>{algorithm.sources?.map((file, index) => <option key={file.path} value={index}>{file.path}</option>)}</select></label><pre className="implementation"><code>{algorithm.sources?.[source]?.content}</code></pre></section>
    </> : <p role="status">Chargement de l’algorithme…</p>}</div></div>
  </section>
}
