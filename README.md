# 🎬 Movie Recommender — Item-Item Collaborative Filtering

A movie recommendation system built with **Item-Item Collaborative Filtering** (Top-N)
and an interactive **Streamlit** web interface.

## 📚 Concept

Item-Item Collaborative Filtering is the algorithm behind Amazon's
"Customers who bought this also bought…" feature. Instead of asking
"which users are similar to me?", it asks "which items are similar to
items I already like?"

### How it works

1. **User-item matrix** — rows are users, columns are movies, cells are ratings.
2. **Item similarity** — for every pair of movies, compute *cosine similarity*
   on their rating vectors. Movies that get similar ratings from the same
   users are similar.
3. **Prediction** — for a target user and an unseen movie, predict the rating
   as a weighted average of that user's ratings on the most similar movies.
4. **Top-N** — sort predicted scores and return the top N.

## 🗂️ Project structure

```
movie_recommender/
├── app.py              # Streamlit interface
├── recommender.py      # Item-Item CF engine
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── data/
    ├── ratings.csv     # user_id, movie_id, rating
    └── movies.csv      # movie_id, title, genre
```

## 🚀 Installation & launch

```bash
# 1. (optional but recommended) create a virtual environment
python -m venv venv
source venv/bin/activate           # Linux/macOS
venv\Scripts\activate              # Windows

# 2. install dependencies
pip install -r requirements.txt

# 3. run the app
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

## 🎮 Usage

The app offers three modes:

- **👤 Existing user** — pick a user ID, see their rating history and the
  top-N predicted movies they haven't seen yet.
- **🎞️ Similar to a movie** — pick a movie, see the top-N most similar
  movies based on rating patterns.
- **✨ New user (cold start)** — tell the system a few movies you like and
  get personalized recommendations without any account history.

The sidebar lets you adjust **N** (number of recommendations).

## 📊 Dataset

Hand-crafted toy dataset:
- 10 users, 10 movies, 50 ratings
- Two implicit clusters: Sci-Fi fans (U1, U2, U3, U6, U7, U9) and
  Romance/Drama fans (U4, U5, U8, U10).

This makes it easy to verify the algorithm: if you ask for movies similar
to *The Matrix*, you should get other Sci-Fi titles.

## 🧠 Going further

- Replace the toy dataset with the [MovieLens dataset](https://grouplens.org/datasets/movielens/)
  for real-world results.
- Try **mean-centering** the ratings before computing similarity — it
  corrects for users who systematically rate higher or lower than average.
- Compare with **user-user CF** or **matrix factorization (SVD)**.
- Add an evaluation routine: split into train/test and compute RMSE or
  Precision@N to measure recommendation quality.
