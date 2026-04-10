# RecoAI — Movie & Music Recommendation System

A content-based filtering recommendation engine using TF-IDF + Cosine Similarity.

## Project Structure
```
recommender/
├── app.py              ← Flask backend (loads .pkl, serves routes)
├── train_model.py      ← Trains & saves models as .pkl files
├── movies.csv          ← Movie dataset (110 movies)
├── music.csv           ← Music dataset (110 tracks)
├── movie_model.pkl     ← Generated after training
├── music_model.pkl     ← Generated after training
├── templates/
│   └── index.html      ← Dark UI frontend
└── README.md
```

## Setup & Run

### 1. Install dependencies
```bash
pip install flask pandas scikit-learn
```

### 2. Train the models (generates .pkl files)
```bash
python train_model.py
```
Output:
```
Training movie recommendation model...
Movie model saved! (110 movies)
Training music recommendation model...
Music model saved! (110 tracks)
All models trained and saved!
```

### 3. Start the Flask server
```bash
python app.py
```
Then open: **http://localhost:5000**

## How It Works

### ML Pipeline
1. **Feature Engineering**: Combines genres/mood/artist into a `tags` column
2. **TF-IDF Vectorization**: Converts text tags into numerical vectors
3. **Cosine Similarity**: Measures angle between vectors (0-100% similarity)
4. **Pickle**: Pre-computed matrices saved to .pkl for fast load times

### Evaluation Metric (Precision@K)
- Items with similarity score > 30% are considered "relevant"
- `Precision@K = (relevant items in top K) / K`
- Displayed live in the UI after each recommendation

## API Routes
| Route | Method | Body | Description |
|-------|--------|------|-------------|
| `/` | GET | — | Main UI |
| `/recommend/movies` | POST | `{"title": "..."}` | Get movie recs |
| `/recommend/music` | POST | `{"track": "..."}` | Get music recs |
| `/search/movies?q=` | GET | — | Autocomplete movies |
| `/search/music?q=` | GET | — | Autocomplete tracks |

## Add Your Own Data
Replace `movies.csv` and `music.csv` with your datasets:
- `movies.csv` needs: `movieId`, `title`, `genres`
- `music.csv` needs: `track_id`, `track_name`, `artist`, `genre`, `mood`

Then re-run `python train_model.py` to rebuild the models.
