
import streamlit as st
import pandas as pd
from recommender import ItemItemRecommender

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Recommandation de films: Filtrage Item-Item",
    page_icon="🎬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Data loading (cached so it runs once per session)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")
    return ratings, movies


@st.cache_resource
def build_recommender(ratings, movies):
    """Cached so the model is fitted only once."""
    return ItemItemRecommender(ratings, movies)


ratings_df, movies_df = load_data()
recommender = build_recommender(ratings_df, movies_df)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🎬 Recommandation de films")
st.caption("Filtrage collaboratif Item-Item · Top-N · Développé avec Streamlit")

with st.expander("ℹ️ Comment ça fonctionne ?"):
    st.markdown(
        """
        Ce système utilise le **Filtrage collaboratif Item-Item** :

        1. On construit une matrice utilisateurs × films remplie de notes.
        2. Pour chaque paire de films, on calcule la **similarité cosinus** à partir
           des vecteurs de notes. Deux films notés de façon similaire par les mêmes
           utilisateurs sont considérés comme proches.
        3. Pour recommander des films à un utilisateur, on examine ce qu'il a déjà noté
           et on prédit les scores des films non vus comme une moyenne pondérée
           des notes sur les films les plus similaires.
        4. On retourne les **N** scores prédits les plus élevés.

        Cette approche est la même idée que la fonctionnalité
        *« Les clients qui ont acheté cet article ont aussi acheté… »* sur les sites e-commerce.
        """
    )

# ---------------------------------------------------------------------------
# Sidebar — mode selector and dataset stats
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Paramètres")

mode = st.sidebar.radio(
    "Mode de recommandation",
    [
        "👤 Utilisateur existant",
        "🎞️ Similaire à un film",
        "✨ Nouvel utilisateur (démarrage à froid)",
    ],
)

n_recs = st.sidebar.slider("Combien de recommandations (N) ?", 1, 8, 5)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Jeu de données")
st.sidebar.metric("Utilisateurs", ratings_df["user_id"].nunique())
st.sidebar.metric("Films", movies_df["movie_id"].nunique())
st.sidebar.metric("Évaluations", len(ratings_df))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def movie_label(movie_id: str) -> str:
    row = movies_df[movies_df.movie_id == movie_id].iloc[0]
    return f"{row['title']} ({row['genre']})"


def show_recommendations(df: pd.DataFrame, score_col: str, score_label: str):
    """Render a recommendations dataframe nicely."""
    if df.empty:
        st.warning("Aucune recommandation disponible.")
        return
    display = df[["title", "genre", score_col]].copy()
    display.columns = ["Movie", "Genre", score_label]
    display.index = range(1, len(display) + 1)
    display[score_label] = display[score_label].round(3)
    st.dataframe(display, use_container_width=True)


# ---------------------------------------------------------------------------
# MODE 1 — Existing user
# ---------------------------------------------------------------------------
if mode == "👤 Utilisateur existant":
    st.subheader("Recommandations pour un utilisateur existant")

    user_ids = sorted(ratings_df["user_id"].unique())
    user_id = st.selectbox("Sélectionner un utilisateur", user_ids)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("##### 🎯 Ce que cet utilisateur a déjà noté")
        user_history = (
            ratings_df[ratings_df.user_id == user_id]
            .merge(movies_df, on="movie_id")
            .sort_values("rating", ascending=False)
            [["title", "genre", "rating"]]
            .reset_index(drop=True)
        )
        user_history.columns = ["Titre", "Genre", "Note"]
        user_history.index = range(1, len(user_history) + 1)
        st.dataframe(user_history, use_container_width=True)

    with col2:
        st.markdown(f"##### ⭐ Top {n_recs} recommandations")
        recs = recommender.recommend_for_user(user_id, n=n_recs)
        show_recommendations(recs, "predicted_score", "Note prédite")

# ---------------------------------------------------------------------------
# MODE 2 — Similar movies
# ---------------------------------------------------------------------------
elif mode == "🎞️ Similaire à un film":
    st.subheader("Films similaires à…")

    movie_ids = movies_df["movie_id"].tolist()
    chosen = st.selectbox(
        "Sélectionner un film",
        movie_ids,
        format_func=movie_label,
    )

    st.markdown(f"##### 🎯 Top {n_recs} films les plus similaires")
    similar = recommender.recommend_similar_items(chosen, n=n_recs)
    show_recommendations(similar, "similarity", "Similarité cosinus")

# ---------------------------------------------------------------------------
# MODE 3 — New user (cold start)
# ---------------------------------------------------------------------------
else:
    st.subheader("Nouvel utilisateur: choisissez quelques films que vous aimez")
    st.caption(
        "Nous ne vous connaissons pas encore, indiquez-nous quelques films que vous"
        " avez appréciés et nous trouverons des suggestions similaires."
    )

    movie_ids = movies_df["movie_id"].tolist()
    liked = st.multiselect(
        "Films que vous aimez",
        movie_ids,
        format_func=movie_label,
    )

    if liked:
        st.markdown(f"##### ✨ Top {n_recs} recommandations pour vous")
        recs = recommender.recommend_for_new_user(liked, n=n_recs)
        show_recommendations(recs, "score", "Score de correspondance")
    else:
        st.info("Sélectionnez au moins un film ci-dessus pour obtenir des recommandations.")

# ---------------------------------------------------------------------------
# Footer — show the similarity matrix for transparency
# ---------------------------------------------------------------------------
with st.expander("🔬 La matrice de similarité entre films"):
    st.caption(
        "C'est le cœur du système : la similarité cosinus entre chaque "
        "paire de films. Plus la valeur est élevée, plus les habitudes de visionnage sont similaires."
    )
    sim_display = recommender.item_similarity_df.copy()
    # Show movie titles instead of IDs for readability
    title_map = dict(zip(movies_df.movie_id, movies_df.title))
    sim_display.index = sim_display.index.map(title_map)
    sim_display.columns = sim_display.columns.map(title_map)
    st.dataframe(
        sim_display.style.background_gradient(cmap="Blues", axis=None).format("{:.2f}"),
        use_container_width=True,
    )
