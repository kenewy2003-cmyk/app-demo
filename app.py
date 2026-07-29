"""
app.py
------
Application de démonstration réunissant les deux briques IA :
  1. Classification de rubrique d'un article (NLP)
  2. Question-Réponse (RAG) sur un corpus d'articles

Lancement :
    streamlit run src/app.py

L'appli est autonome : elle embarque un petit modèle de classification (entraîné
à la volée sur un jeu d'exemple) et un moteur RAG en mémoire. Aucune clé API,
aucun fichier externe requis — idéal pour une démo en direct.
"""

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Données d'exemple (embarquées pour rendre l'appli 100% autonome)
# --------------------------------------------------------------------------

ARTICLES_ENTRAINEMENT = [
    ("Le club local s'est imposé lors du match de championnat.", "Sport"),
    ("Les joueurs préparent la prochaine rencontre avec confiance.", "Sport"),
    ("Le gardien a réalisé plusieurs arrêts décisifs en finale.", "Sport"),
    ("L'équipe vise la qualification pour la coupe d'Europe.", "Sport"),
    ("Le maire a présenté son budget pour l'année à venir.", "Politique"),
    ("Le conseil municipal débat d'une réforme de l'urbanisme.", "Politique"),
    ("Le gouvernement annonce des mesures pour les collectivités.", "Politique"),
    ("L'opposition réagit aux résultats des dernières élections.", "Politique"),
    ("Le festival ouvre ses portes au public ce samedi.", "Culture"),
    ("Le musée accueille une rétrospective très attendue.", "Culture"),
    ("Le théâtre présente une nouvelle programmation cette saison.", "Culture"),
    ("Le concert réunit des milliers de spectateurs.", "Culture"),
    ("Les pompiers sont intervenus rapidement sur les lieux.", "Faits divers"),
    ("Un accident s'est produit sur la route départementale.", "Faits divers"),
    ("La gendarmerie a ouvert une enquête après le cambriolage.", "Faits divers"),
    ("Un incendie a été maîtrisé avant de causer des dégâts.", "Faits divers"),
    ("L'entreprise annonce la création de nouveaux emplois.", "Économie"),
    ("La start-up locale investit dans une nouvelle production.", "Économie"),
    ("Le commerce s'adapte à la transition écologique.", "Économie"),
    ("Le secteur agricole fait face à une conjoncture difficile.", "Économie"),
]

CORPUS_RAG = [
    {"id": "art-001", "titre": "Festival des Vieilles Charrues : la programmation dévoilée",
     "contenu": "Le festival des Vieilles Charrues à Carhaix attend plus de 300 000 spectateurs sur quatre jours, avec une trentaine d'artistes."},
    {"id": "art-002", "titre": "Le Stade Rennais recrute un milieu de terrain",
     "contenu": "Le Stade Rennais a officialisé l'arrivée d'un milieu de 23 ans, sous contrat de quatre ans, pour renforcer l'entrejeu en Ligue 1."},
    {"id": "art-003", "titre": "Rennes vote un plan mobilités douces",
     "contenu": "La métropole de Rennes a adopté un plan de nouvelles pistes cyclables et d'extension des transports en commun sur cinq ans."},
    {"id": "art-004", "titre": "Investissement dans l'énergie marine dans le Morbihan",
     "contenu": "Une entreprise du Morbihan investit dans les hydroliennes exploitant les courants marins, avec une centaine d'emplois à la clé."},
    {"id": "art-005", "titre": "Incendie maîtrisé près de Nantes",
     "contenu": "Un incendie en zone industrielle proche de Nantes a été maîtrisé par les pompiers en quelques heures, sans victime."},
    {"id": "art-006", "titre": "Le musée des Beaux-Arts de Rennes prolonge son exposition",
     "contenu": "Le musée des Beaux-Arts de Rennes prolonge son exposition sur la peinture du XIXe siècle, avec visites guidées et ateliers."},
    {"id": "art-007", "titre": "Bonne récolte pour les légumes bretons",
     "contenu": "Les producteurs de légumes bretons anticipent une bonne récolte, misant sur la qualité et les circuits courts."},
    {"id": "art-008", "titre": "La Bretagne soutient la formation au numérique",
     "contenu": "Le conseil régional finance des formations aux métiers du numérique, data et intelligence artificielle, pour répondre aux besoins des entreprises."},
]


# --------------------------------------------------------------------------
# Modèles (mis en cache pour ne les construire qu'une fois)
# --------------------------------------------------------------------------

@st.cache_resource
def charger_classifieur():
    textes = [t for t, _ in ARTICLES_ENTRAINEMENT]
    labels = [l for _, l in ARTICLES_ENTRAINEMENT]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(textes, labels)
    return pipe


@st.cache_resource
def charger_index_rag():
    textes = [f"{a['titre']}. {a['contenu']}" for a in CORPUS_RAG]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    matrice = vec.fit_transform(textes)
    return vec, matrice


def recuperer(question, vec, matrice, k=3):
    q = vec.transform([question])
    scores = cosine_similarity(q, matrice)[0]
    idx = scores.argsort()[::-1][:k]
    return [(CORPUS_RAG[i], float(scores[i])) for i in idx if scores[i] > 0]


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------

st.set_page_config(page_title="Démo IA — Presse", page_icon="📰", layout="centered")

st.title("📰 Démo IA appliquée à la presse")
st.caption("Classification de contenus (NLP) + Question-Réponse ancré sur les sources (RAG)")

onglet1, onglet2 = st.tabs(["🏷️ Classer un article", "🔎 Interroger le corpus (RAG)"])

# --- Onglet 1 : classification ---
with onglet1:
    st.subheader("Classification automatique de rubrique")
    st.write("Collez le texte d'un article : le modèle prédit sa rubrique.")
    texte = st.text_area(
        "Texte de l'article",
        value="Le club local s'est imposé lors du match de championnat ce week-end.",
        height=120,
    )
    if st.button("Classer", key="btn_classer"):
        modele = charger_classifieur()
        probas = modele.predict_proba([texte])[0]
        classes = modele.classes_
        ordre = probas.argsort()[::-1]
        rubrique = classes[ordre[0]]
        st.success(f"Rubrique prédite : **{rubrique}**  ({probas[ordre[0]]:.0%} de confiance)")
        st.write("Répartition des probabilités :")
        for i in ordre:
            st.write(f"- {classes[i]} : {probas[i]:.0%}")
            st.progress(float(probas[i]))

# --- Onglet 2 : RAG ---
with onglet2:
    st.subheader("Question-Réponse sur le corpus d'articles")
    st.write("Posez une question : le système retrouve les articles pertinents et cite ses sources.")
    question = st.text_input("Votre question", value="Quels événements culturels sont prévus cet été ?")
    k = st.slider("Nombre d'articles à récupérer", 1, 5, 3)
    if st.button("Rechercher", key="btn_rag"):
        vec, matrice = charger_index_rag()
        resultats = recuperer(question, vec, matrice, k)
        if not resultats:
            st.warning("Aucun article pertinent trouvé.")
        else:
            st.write("**Réponse (extractive, ancrée sur les sources) :**")
            for art, score in resultats:
                st.markdown(f"> {art['contenu']}")
            st.write("**Sources :**")
            for art, score in resultats:
                st.write(f"- `{art['id']}` — {art['titre']}  *(pertinence {score:.2f})*")
        st.info(
            "Note : le retrieval utilise ici TF-IDF (comparaison de mots). "
            "Pour capter le *sens*, on le remplacerait par des embeddings "
            "sémantiques + une base vectorielle (FAISS/Chroma)."
        )

st.divider()
st.caption(
    "Démo autonome sans clé API. Modèles entraînés à la volée sur un jeu "
    "d'exemple. Voir les projets détaillés pour les versions complètes."
)
