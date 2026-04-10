from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

movie_model = None
music_model = None


def load_models():
    global movie_model, music_model
    for name, path in [('movie', 'movie_model.pkl'), ('music', 'music_model.pkl')]:
        try:
            with open(path, "rb") as f:
                if name == 'movie':
                    movie_model = pickle.load(f)
                else:
                    music_model = pickle.load(f)
            print(f"{name} model loaded.")
        except FileNotFoundError:
            print(f"WARNING: {path} not found. Run train_model.py first.")


def hybrid_scores(cb_vec, cf_vec, alpha):
    def norm(v):
        mn, mx = v.min(), v.max()
        return (v - mn) / (mx - mn + 1e-9)
    return alpha * norm(np.array(cb_vec)) + (1 - alpha) * norm(np.array(cf_vec))


def get_movie_recommendations(title, top_n=8):
    if movie_model is None:
        return {"error": "Model not loaded. Run train_model.py first."}

    indices     = movie_model['indices']
    df          = movie_model['df']
    cb_sim      = movie_model['cb_sim']
    cf_sim      = movie_model['cf_sim']
    content_idx = movie_model['content_idx']
    cf_idx      = movie_model['cf_idx']
    alpha       = movie_model['alpha']

    title_lower = title.lower()
    if title_lower not in indices:
        return {"error": f"Movie '{title}' not found in database."}

    row_idx = indices[title_lower]
    if isinstance(row_idx, pd.Series):
        row_idx = int(row_idx.iloc[0])

    movie_id = df.iloc[row_idx]['movieId']
    ci = content_idx.get(movie_id)
    fi = cf_idx.get(movie_id)

    if ci is None or fi is None:
        return {"error": "Item not in hybrid index."}

    scores = hybrid_scores(cb_sim[ci], cf_sim[fi], alpha)
    cb_raw = np.array(cb_sim[ci])
    cf_raw = np.array(cf_sim[fi])
    scores[ci] = -1

    top_indices = np.argsort(scores)[::-1][:top_n]
    recommendations = []
    for idx in top_indices:
        row = df.iloc[idx]
        recommendations.append({
            "title":    row['title'],
            "genres":   row['genres'],
            "score":    round(float(scores[idx]) * 100, 1),
            "cb_score": round(float(cb_raw[idx]) * 100, 1),
            "cf_score": round(float(cf_raw[idx]) * 100, 1),
        })

    return {
        "recommendations": recommendations,
        "query": title,
        "alpha": alpha
    }


def get_music_recommendations(track_name, top_n=8):
    if music_model is None:
        return {"error": "Model not loaded. Run train_model.py first."}

    indices     = music_model['indices']
    df          = music_model['df']
    cb_sim      = music_model['cb_sim']
    cf_sim      = music_model['cf_sim']
    content_idx = music_model['content_idx']
    cf_idx      = music_model['cf_idx']
    alpha       = music_model['alpha']

    track_lower = track_name.lower()
    if track_lower not in indices:
        return {"error": f"Track '{track_name}' not found in database."}

    row_idx = indices[track_lower]
    if isinstance(row_idx, pd.Series):
        row_idx = int(row_idx.iloc[0])

    track_id = df.iloc[row_idx]['track_id']
    ci = content_idx.get(track_id)
    fi = cf_idx.get(track_id)

    if ci is None or fi is None:
        return {"error": "Item not in hybrid index."}

    scores = hybrid_scores(cb_sim[ci], cf_sim[fi], alpha)
    cb_raw = np.array(cb_sim[ci])
    cf_raw = np.array(cf_sim[fi])
    scores[ci] = -1

    top_indices = np.argsort(scores)[::-1][:top_n]
    recommendations = []
    for idx in top_indices:
        row = df.iloc[idx]
        recommendations.append({
            "track_name": row['track_name'],
            "artist":     row['artist'],
            "genre":      row['genre'],
            "mood":       row['mood'],
            "score":      round(float(scores[idx]) * 100, 1),
            "cb_score":   round(float(cb_raw[idx]) * 100, 1),
            "cf_score":   round(float(cf_raw[idx]) * 100, 1),
        })

    return {
        "recommendations": recommendations,
        "query": track_name,
        "alpha": alpha
    }


@app.route('/')
def index():
    movie_titles  = []
    music_tracks  = []
    movie_alpha   = 0.4
    music_alpha   = 0.4

    if movie_model:
        movie_titles = movie_model['df']['title'].tolist()
        movie_alpha  = movie_model.get('alpha', 0.4)
    if music_model:
        mdf = music_model['df']
        music_tracks = [f"{r['track_name']} - {r['artist']}" for _, r in mdf.iterrows()]
        music_alpha  = music_model.get('alpha', 0.4)

    return render_template('index.html',
                           movie_titles=movie_titles,
                           music_tracks=music_tracks,
                           movie_alpha=movie_alpha,
                           music_alpha=music_alpha)


@app.route('/recommend/movies', methods=['POST'])
def recommend_movies():
    data = request.get_json()
    title = data.get('title', '').strip()
    if not title:
        return jsonify({"error": "Please provide a movie title."})
    return jsonify(get_movie_recommendations(title))


@app.route('/recommend/music', methods=['POST'])
def recommend_music():
    data = request.get_json()
    track = data.get('track', '').strip()
    if not track:
        return jsonify({"error": "Please provide a track name."})
    track_name = track.split(' - ')[0] if ' - ' in track else track
    return jsonify(get_music_recommendations(track_name))


@app.route('/search/movies')
def search_movies():
    q = request.args.get('q', '').lower()
    if movie_model and q:
        titles = movie_model['df']['title'].tolist()
        return jsonify([t for t in titles if q in t.lower()][:10])
    return jsonify([])


@app.route('/search/music')
def search_music():
    q = request.args.get('q', '').lower()
    if music_model and q:
        df = music_model['df']
        results = [f"{r['track_name']} - {r['artist']}"
                   for _, r in df.iterrows()
                   if q in f"{r['track_name']} {r['artist']}".lower()]
        return jsonify(results[:10])
    return jsonify([])


if __name__ == '__main__':
    load_models()
    app.run(debug=True, port=5000)
