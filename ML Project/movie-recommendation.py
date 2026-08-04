"""
Movie Recommendation System
============================
Two approaches included:
  1. Content-Based Filtering  -> recommends movies similar in genre/description
  2. Collaborative Filtering  -> recommends movies liked by similar users

No external dataset download needed — a small sample dataset is built in.
To use a real dataset later, swap in the MovieLens dataset (movielens.org).

Requirements: pandas, numpy, scikit-learn
Install with: pip install pandas numpy scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# 1. SAMPLE DATA
# ---------------------------------------------------------

# Movies with genres/description (used for content-based filtering)
movies = pd.DataFrame({
    "movie_id": [1, 2, 3, 4, 5, 6, 7, 8],
    "title": [
        "The Matrix", "John Wick", "Inception",
        "The Notebook", "Titanic", "La La Land",
        "Interstellar", "Gravity"
    ],
    "genres": [
        "Action Sci-Fi Thriller",
        "Action Thriller Crime",
        "Action Sci-Fi Thriller Mystery",
        "Romance Drama",
        "Romance Drama Tragedy",
        "Romance Musical Drama",
        "Sci-Fi Drama Adventure",
        "Sci-Fi Drama Thriller"
    ]
})

# User ratings (used for collaborative filtering) -> rows: users, cols: movies
ratings_data = {
    1: [5, 4, 5, 1, 1, 1, 4, 4],   # User 1 likes Action/Sci-Fi
    2: [1, 1, 2, 5, 5, 5, 2, 2],   # User 2 likes Romance/Drama
    3: [4, 5, 4, 1, 2, 1, 3, 4],   # User 3 similar to User 1
    4: [2, 1, 1, 4, 5, 4, 2, 1],   # User 4 similar to User 2
    5: [5, 4, 4, 2, 1, 2, 5, 5],   # User 5 likes Action/Sci-Fi
}
ratings = pd.DataFrame(ratings_data, index=movies["title"]).T  # users as rows


# ---------------------------------------------------------
# 2. CONTENT-BASED FILTERING
# ---------------------------------------------------------

def content_based_recommend(movie_title, top_n=3):
    """Recommend movies similar to the given movie based on genre text."""
    tfidf = TfidfVectorizer()
    genre_matrix = tfidf.fit_transform(movies["genres"])

    sim_matrix = cosine_similarity(genre_matrix, genre_matrix)

    idx = movies.index[movies["title"] == movie_title][0]
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]

    return [(movies.iloc[i]["title"], round(score, 3)) for i, score in scores]


# ---------------------------------------------------------
# 3. COLLABORATIVE FILTERING (user-based)
# ---------------------------------------------------------

def collaborative_recommend(user_id, top_n=3):
    """Recommend movies based on ratings from similar users."""
    user_sim = cosine_similarity(ratings)
    user_sim_df = pd.DataFrame(user_sim, index=ratings.index, columns=ratings.index)

    similar_users = user_sim_df[user_id].drop(user_id).sort_values(ascending=False)
    top_similar_user = similar_users.index[0]

    target_ratings = ratings.loc[user_id]
    similar_ratings = ratings.loc[top_similar_user]

    # Recommend movies the target user hasn't rated highly but similar user has
    unseen_or_low = target_ratings[target_ratings <= 2].index
    candidates = similar_ratings[unseen_or_low].sort_values(ascending=False)

    return list(candidates.head(top_n).items())


# ---------------------------------------------------------
# 4. DEMO
# ---------------------------------------------------------

if __name__ == "__main__":
    print("=== Content-Based Recommendations ===")
    movie = "Inception"
    recs = content_based_recommend(movie, top_n=3)
    print(f"Because you watched '{movie}':")
    for title, score in recs:
        print(f"  -> {title}  (similarity: {score})")

    print("\n=== Collaborative Filtering Recommendations ===")
    user = 2
    recs = collaborative_recommend(user, top_n=3)
    print(f"Recommended for User {user} (based on similar users):")
    for title, rating in recs:
        print(f"  -> {title}  (predicted interest: {rating})")