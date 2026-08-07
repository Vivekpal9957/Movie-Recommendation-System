# movie-recommendation-system
A content based movie recommender system using cosine similarity
# 🎬 Movie Recommendation System

A simple movie recommendation system built in Python using the **TMDB 5000 Movie Dataset**. It suggests movies to users based on two popular approaches:

- **Content-Based Filtering** — recommends movies similar in genre/description to a movie you like
- **Collaborative Filtering** — recommends movies based on what similar users have rated highly

---

## 📌 Features

- Recommend movies similar to a given movie (content-based)
- Recommend movies based on similar users' preferences (collaborative filtering)
- Uses TF-IDF and cosine similarity for content matching
- Uses user-user similarity for collaborative recommendations
- Simple, beginner-friendly, and easy to extend

---

## 🗂️ Dataset

This project uses the **TMDB 5000 Movie Dataset**, which includes:

- `tmdb_5000_movies.csv` — movie details (genres, overview, keywords, etc.)
- `tmdb_5000_credits.csv` — cast and crew information

Dataset source: [Kaggle - TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

---

## 🛠️ Tech Stack

- Python 3.x
- pandas
- numpy
- scikit-learn

---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Vivekpal9957/Movie-Recommendation-System.git
   cd Movie-Recommendation-System
   ```

2. **Create a virtual environment (optional but recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn
   ```

---

## ▶️ Usage

Run the main script:
```bash
python movie-recommendation.py
```

Example output:
```
=== Content-Based Recommendations ===
Because you watched 'Inception':
  -> The Matrix       (similarity: 0.796)
  -> Gravity           (similarity: 0.592)
  -> John Wick          (similarity: 0.404)

=== Collaborative Filtering Recommendations ===
Recommended for User 2 (based on similar users):
  -> The Matrix        (predicted interest: 2)
  -> Interstellar        (predicted interest: 2)
  -> John Wick          (predicted interest: 1)
```

---

## 📁 Project Structure

```
movie-recommender-system-tmdb-dataset/
│
├── ML Project/
│   └── movie-recommendation.py   # Main script
├── model/                        # Saved models (if any)
├── data/                         # Dataset files
├── app.py                        # App entry point (if applicable)
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
└── README.md
```

---

## 🚀 Future Improvements

- Add matrix factorization (SVD) for improved collaborative filtering
- Build a web interface using Streamlit or Flask
- Incorporate cast/crew data for richer content-based recommendations
- Deploy the app for public use

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to fork this repo and submit a pull request.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

**Vivek Pal**
GitHub: [@Vivekpal9957](https://github.com/Vivekpal9957)
