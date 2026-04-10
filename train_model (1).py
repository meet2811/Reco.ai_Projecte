"""
train_model.py  —  Hybrid Recommendation Model
================================================
Trains TWO models per domain and saves to .pkl:
  1. Content-Based  : TF-IDF + Cosine Similarity  (genres / mood / artist)
  2. Collaborative  : SVD Matrix Factorisation     (user ratings)
  3. Hybrid weight  : alpha * CB  +  (1-alpha) * CF

Run once (or whenever you update CSV data):
    python train_model.py

Datasets:
  Movies  : movies.csv   (movieId, title, genres)
            ratings.csv  (userId, movieId, rating)  <- from MovieLens
  Music   : music.csv    (track_id, track_name, artist, genre, mood)
            [ratings auto-generated from popularity if not present]
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler


def build_cb_model(df, tags_col):
    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    mat = tfidf.fit_transform(df[tags_col])
    return cosine_similarity(mat, mat)


def build_cf_model(ratings_df, item_col, n_components=50):
    pivot = ratings_df.pivot_table(
        index=item_col, columns='userId', values='rating'
    ).fillna(0)
    n_components = min(n_components, min(pivot.shape) - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    latent = svd.fit_transform(pivot)
    cf_sim = cosine_similarity(latent, latent)
    return cf_sim, pivot.index.tolist()


def generate_synthetic_ratings(df, id_col, popularity_col, n_users=300, seed=42):
    rng = np.random.default_rng(seed)
    scaler = MinMaxScaler((0.1, 1.0))
    pop = scaler.fit_transform(df[[popularity_col]]).flatten()
    rows = []
    for i, row in df.iterrows():
        prob = pop[i]
        n_raters = int(prob * n_users)
        if n_raters == 0:
            continue
        user_ids = rng.choice(n_users, size=n_raters, replace=False)
        base = 2.5 + prob * 2.0
        ratings = np.clip(rng.normal(base, 0.8, size=n_raters), 1, 5).round(1)
        for u, r in zip(user_ids, ratings):
            rows.append({'userId': int(u), id_col: row[id_col], 'rating': r})
    return pd.DataFrame(rows)


def hybrid_scores(cb_vec, cf_vec, alpha=0.4):
    def norm(v):
        mn, mx = v.min(), v.max()
        return (v - mn) / (mx - mn + 1e-9)
    return alpha * norm(cb_vec) + (1 - alpha) * norm(cf_vec)


def train_movie_model(alpha=0.4):
    print("Training movie hybrid model...")
    df = pd.read_csv("movies.csv")
    df['title']  = df['title'].fillna('')
    df['genres'] = df['genres'].fillna('')
    df['tags']   = df['genres'].str.lower().str.replace('-', ' ')

    cb_sim = build_cb_model(df, 'tags')
    print(f"  CB matrix: {cb_sim.shape}")

    if os.path.exists("ratings.csv"):
        ratings = pd.read_csv("ratings.csv")[['userId', 'movieId', 'rating']]
        print(f"  Loaded ratings.csv ({len(ratings):,} ratings)")
    else:
        print("  ratings.csv not found -> generating synthetic ratings")
        df['_pop'] = df['genres'].str.split().str.len().fillna(1)
        ratings = generate_synthetic_ratings(df, 'movieId', '_pop', n_users=400)
        print(f"  Synthetic ratings: {len(ratings):,}")

    common_ids = set(df['movieId']).intersection(set(ratings['movieId']))
    df_cf = df[df['movieId'].isin(common_ids)].reset_index(drop=True)
    ratings_cf = ratings[ratings['movieId'].isin(common_ids)]

    cf_sim, cf_order = build_cf_model(ratings_cf, 'movieId', n_components=50)
    print(f"  CF matrix: {cf_sim.shape}")

    content_idx = {mid: i for i, mid in enumerate(df_cf['movieId'])}
    cf_idx      = {mid: i for i, mid in enumerate(cf_order)}

    n = len(df_cf)
    model = {
        'df':          df_cf[['movieId', 'title', 'genres']],
        'cb_sim':      cb_sim[:n, :n],
        'cf_sim':      cf_sim,
        'content_idx': content_idx,
        'cf_idx':      cf_idx,
        'alpha':       alpha,
        'indices':     pd.Series(df_cf.index, index=df_cf['title'].str.lower()),
    }

    with open("movie_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"  movie_model.pkl saved! (alpha={alpha})\n")


def train_music_model(alpha=0.4):
    print("Training music hybrid model...")
    if not os.path.exists('music.csv'):
        print("music.csv not found!")
        return
        
    df = pd.read_csv("music.csv")

    # 1. FIX COLUMN NAMES (Kaggle Mapping)
    mapping = {'artists': 'artist', 'track_genre': 'genre'}
    df = df.rename(columns={col: mapping[col] for col in mapping if col in df.columns})

    # 2. REMOVE DUPLICATES (Fixes the Broadcast Error)
    # This ensures each track_id appears only once
    df = df.drop_duplicates(subset=['track_id']).reset_index(drop=True)

    # 3. LIMIT DATA SIZE (Fixes MemoryError)
    if len(df) > 10000:
        print(f"  Sampling 10,000 unique tracks for performance...")
        df = df.sample(n=10000, random_state=42).reset_index(drop=True)

    # 4. GENERATE MOOD (From Kaggle energy/valence)
    if 'mood' not in df.columns and 'energy' in df.columns and 'valence' in df.columns:
        print("  Deriving 'mood' from energy + valence columns")
        def get_mood(row):
            if row['energy'] > 0.6 and row['valence'] > 0.6: return "Energetic Happy"
            if row['energy'] > 0.6 and row['valence'] <= 0.6: return "Aggressive Energetic"
            if row['energy'] <= 0.6 and row['valence'] > 0.6: return "Calm Relaxed"
            return "Sad Melancholic"
        df['mood'] = df.apply(get_mood, axis=1)

    # 5. DATA CLEANING & TAGS
    df['track_name'] = df['track_name'].fillna('')
    df['artist']     = df['artist'].fillna('')
    df['genre']      = df['genre'].fillna('')
    df['mood']       = df['mood'].fillna('')
    df['tags'] = (df['genre'] + ' ' + df['mood'] + ' ' + df['artist'])\
                 .str.lower().str.replace('-', ' ')

    # 6. GENERATE RATINGS
    if 'popularity' in df.columns:
        ratings = generate_synthetic_ratings(df, 'track_id', 'popularity', n_users=500)
    else:
        df['_pop'] = df['genre'].str.split().str.len().fillna(1)
        ratings = generate_synthetic_ratings(df, 'track_id', '_pop', n_users=300)

    # 7. ALIGN MODELS (Ensure both use the same tracks in the same order)
    common_ids = sorted(list(set(df['track_id']).intersection(set(ratings['track_id']))))
    df_final = df[df['track_id'].isin(common_ids)].sort_values('track_id').reset_index(drop=True)
    ratings_final = ratings[ratings['track_id'].isin(common_ids)]

    print(f"  Training on {len(df_final)} aligned tracks...")

    # 8. BUILD MODELS
    cb_sim = build_cb_model(df_final, 'tags')
    cf_sim, cf_order = build_cf_model(ratings_final, 'track_id', n_components=40)

    # Create Index Maps
    content_idx = {tid: i for i, tid in enumerate(df_final['track_id'])}
    cf_idx      = {tid: i for i, tid in enumerate(cf_order)}

    model = {
        'df':          df_final[['track_id', 'track_name', 'artist', 'genre', 'mood']],
        'cb_sim':      cb_sim,
        'cf_sim':      cf_sim,
        'content_idx': content_idx,
        'cf_idx':      cf_idx,
        'alpha':       alpha,
        'indices':     pd.Series(df_final.index, index=df_final['track_name'].str.lower()),
    }

    with open("music_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"  music_model.pkl saved! (Matrix size: {cb_sim.shape})\n")

def evaluate_precision_at_k(model, sample=20, k=8, threshold=0.3):
    df = model['df']
    cb_sim      = model['cb_sim']
    cf_sim      = model['cf_sim']
    content_idx = model['content_idx']
    cf_idx      = model['cf_idx']
    alpha       = model['alpha']
    id_col = 'movieId' if 'movieId' in df.columns else 'track_id'
    sample_rows = df.sample(min(sample, len(df)), random_state=1)
    precisions = []
    for _, row in sample_rows.iterrows():
        iid = row[id_col]
        ci = content_idx.get(iid)
        fi = cf_idx.get(iid)
        if ci is None or fi is None:
            continue
        scores = hybrid_scores(cb_sim[ci], cf_sim[fi], alpha)
        scores[ci] = -1
        top_k = np.argsort(scores)[::-1][:k]
        relevant = (scores[top_k] > threshold).sum()
        precisions.append(relevant / k)
    return round(np.mean(precisions) * 100, 1) if precisions else 0.0


if __name__ == "__main__":
    ALPHA = 0.4   # tune: 0 = pure CF,  1 = pure CB

    train_movie_model(alpha=ALPHA)
    train_music_model(alpha=ALPHA)

    print("-" * 45)
    print("Evaluating models (Precision@8)...")
    with open("movie_model.pkl", "rb") as f:
        mm = pickle.load(f)
    with open("music_model.pkl", "rb") as f:
        sm = pickle.load(f)

    print(f"  Movie Precision@8 : {evaluate_precision_at_k(mm)}%")
    print(f"  Music Precision@8 : {evaluate_precision_at_k(sm)}%")
    print("-" * 45)
    print("Done! Run: python app.py")