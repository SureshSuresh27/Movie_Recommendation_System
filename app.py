from flask import Flask, render_template, request
import pandas as pd
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)

df = pd.read_csv("ratings.csv")
movie_matrix = df.pivot_table(index='title', columns='userId', values='rating').fillna(0)

model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(movie_matrix)

def recommend_movie(movie_name, n_recommendations=5):
    if movie_name not in movie_matrix.index:
        return [f"'{movie_name}' not found in database."]
    
    movie_index = movie_matrix.index.get_loc(movie_name)
    n_neighbors = min(n_recommendations + 1, len(movie_matrix))

    distances, indices = model.kneighbors(
        movie_matrix.iloc[movie_index, :].values.reshape(1, -1),
        n_neighbors=n_neighbors)
    
    similar_movies = []
    for i in range(1, len(distances.flatten())):
        similar_movies.append(f"{movie_matrix.index[indices.flatten()[i]]} (Score: {1 - distances.flatten()[i]:.2f})")
    
    return similar_movies


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    movie_name = request.form['movie']
    recommendations = recommend_movie(movie_name)
    return render_template('index.html', movie_name=movie_name, recommendations=recommendations)

if __name__ == '__main__':
    app.run(debug=True)
