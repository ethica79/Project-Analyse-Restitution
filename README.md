---

editor_options: 
  markdown: 
    wrap: 72
---

# Analyse intelligente des avis clients (NLP)

Projet réalisé dans le cadre de la matière \*\*Analyse et restitution.

## 1. Problématique et objectifs

Transformer un volume important d'avis textuels clients en informations actionnables pour un décideur non technique (niveau de satisfaction, thèmes dominants, points de friction et recommandations), tout en mesurant par les chiffres l'apport réel des modèles Transformers (DistilBERT, BERT) face à une baseline classique (TF-IDF).

Objectifs principaux : - Construire une chaîne de nettoyage paramétrable et mesurer son impact étape par étape sur la baseline et les Transformers. - Classer le sentiment en 3 classes (`négatif`, `neutre`, `positif`) et comparer les modèles en F1 macro, temps d'inférence et empreinte mémoire. - Analyser spécifiquement la classe neutre et les avis difficiles (ironie, avis mixtes, contradictions note/texte). - Extraire et valider humainement les thèmes dominants et mots-clés (LDA, BERTopic, clustering, KeyBERT). - Restituer les résultats via un tableau de bord interactif et une note de synthèse décideur.

## 2. Niveau visé

- **Socle complet :** pipeline de nettoyage paramétrable, benchmark TF-IDF vs DistilBERT vs `bert-base-uncased`, modélisation de thèmes (LDA, BERTopic, clustering, KeyBERT), évaluation humaine (100 avis, kappa de Cohen), tableau de bord Streamlit et note de synthèse.
- **Extensions avancées (selon avancement) :** analyse par aspects (service, drive, attente, qualité) et extraction d'avis représentatifs par thème.

## 3. Jeu de données

- **Source :** `McDonald_s_Reviews.csv` (fourni dans le dossier du cours, langue : **anglais**).
- **Volume :** 33 396 avis bruts couvrant 40 établissements, soit **22 153 avis uniques** après suppression des doublons de texte (effectuée impérativement avant le découpage).
- **Règle d'étiquetage (obligatoire) :**
  - `1–2 étoiles` → `négatif` (42,5 % après déduplication)
  - `3 étoiles` → `neutre` (14,1 % après déduplication)
  - `4–5 étoiles` → `positif` (43,4 % après déduplication)
- **Points d'attention identifiés :** forte proportion de doublons génériques dans le fichier brut, présence de caractères mal encodés (`\ufffd` sur \~10,5 % des avis uniques) traitée dans l'étude de nettoyage, et horodatage relatif (`review_time`) exploité par périodes.
- **Protocole :** découpage stratifié entraînement / validation / test fixé une fois pour toutes (graine fixe `SEED = 42`).

## 4. Répartition du binôme

Suivi des tâches sur Jira (`Project-Analyse-Restitution`, clé `KAN`) et historique détaillé dans `CONTRIBUTIONS.md`.

| Périmètre | Membre A — Ghiles Mansouri (*Sentiment*) | Membre B — Therence Thai (*Thèmes & Restitution*) |
|------------------------|------------------------|------------------------|
| **Données** | Conversion des étoiles, déduplication, split fixe, équilibrage | Exploration initiale (EDA), analyse temporelle |
| **Nettoyage** | Pipeline paramétrable et étude d'ablation sur les modèles | Nettoyage adapté aux thèmes (mots vides, lemmatisation) |
| **Modèles** | Baseline TF-IDF (RegLog, SVM, NB), DistilBERT, `bert-base-uncased` | LDA, BERTopic, clustering sur embeddings, KeyBERT, aspects |
| **Évaluation** | F1 macro, F1 par classe, matrice de confusion, temps, mémoire | Cohérence des thèmes (`c_v`, NPMI), étiquetage humain |
| **Restitution** | Galerie d'erreurs (ironie, avis mixtes, contradictions) | Tableau de bord interactif, note de synthèse décideur |
| **Commun** | Annotation indépendante de 100 avis (kappa de Cohen), interprétation, rapport, présentation | Annotation indépendante de 100 avis (kappa de Cohen), interprétation, rapport, présentation |

## 5. Installation et données

\`\`\`bash python -m venv .venv source .venv/bin/activate pip install -r requirements.txt
