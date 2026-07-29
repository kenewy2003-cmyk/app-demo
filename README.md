# 🖥️ Démo IA appliquée à la presse — Application web
🔗 **[▶️ Voir l'appli en ligne](https://app-demo-qcyc9f2bnyyhenuuvs5s92.streamlit.app/)**
Application **Streamlit** interactive qui réunit les deux briques d'IA
développées dans les projets voisins :

- 🏷️ **Classification de rubrique** d'un article (NLP)
- 🔎 **Question-Réponse (RAG)** sur un corpus d'articles, avec citation des sources

Une seule interface, lançable en une commande, **sans clé API** — pensée pour
une démonstration en direct.

---

## 🚀 Lancement

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

L'application s'ouvre dans le navigateur. Deux onglets :

1. **Classer un article** — collez un texte, obtenez la rubrique prédite et la
   répartition des probabilités.
2. **Interroger le corpus (RAG)** — posez une question, obtenez une réponse
   ancrée sur les articles pertinents, avec leurs sources.

## 🧩 Autonomie

L'appli est **auto-suffisante** : les modèles (classifieur + index RAG) sont
construits à la volée au démarrage à partir de jeux d'exemple embarqués. Aucun
fichier externe ni service payant n'est requis. Les modèles sont mis en cache
(`st.cache_resource`) pour un affichage instantané.

## 🏗️ Ce que la démo illustre

- La chaîne complète *donnée → modèle → interface utilisateur*.
- Deux tâches NLP complémentaires pour un média : ranger les contenus
  (classification) et interroger les archives (RAG).
- Une interface claire, utilisable par des profils non techniques — utile pour
  **vulgariser l'IA** auprès des équipes métier.

## ⚠️ Portée & limites

Version de démonstration : jeux de données réduits, retrieval TF-IDF (par mots).
Les versions complètes (avec montée en gamme Transformer / embeddings
sémantiques / LLM branchable) sont décrites dans les projets dédiés :
`classif-articles-presse` et `rag-articles-presse`.

## 🛠️ Stack

Python · Streamlit · scikit-learn

---

*Démo personnelle : IA appliquée à la presse, de la donnée à l'interface.*
