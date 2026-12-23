
# RAG Amazon

## Description
Projet de question-réponse intelligent basé sur
la technique Retrieval-Augmented Generation (RAG).

Le système utilise le rapport annuel Amazon 10-K
comme source documentaire.

## Fonctionnalités
- Importation et traitement du PDF
- Découpage du document en chunks
- Recherche sémantique
- Génération de réponses avec un LLM
- Évaluation de la qualité des réponses
- Interface utilisateur avec Streamlit

## Technologies
- Python
- Streamlit
- ChromaDB
- RAG
- LLM
- Embeddings

## Installation

```bash
python -m venv .venv
```

Activation sous Windows :

```bash
.venv\Scripts\activate
```

Installation des dépendances :

```bash
pip install -r requirements.txt
```

Lancement :

```bash
streamlit run app.py
```
