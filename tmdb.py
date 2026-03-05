import json
import requests
import time
import os
from dotenv import load_dotenv

load_dotenv()
imdb_key = os.getenv("IMDB_API_KEY")

client = OpenAI(api_key=key)
API_KEY = "e19156645085d5723db2c3708ae2559d"
YEAR = 2020
MAX_PAGES = 5  # limite pour tester, augmente plus tard si tu veux

def get_movies_by_year(year, max_pages=5):
    movies = []
    base_url = "https://api.themoviedb.org/3/discover/movie"

    for page in range(1, max_pages + 1):
        params = {
            "api_key": API_KEY,
            "language": "en-US",
            "sort_by": "popularity.desc",
            "include_adult": False,
            "include_video": False,
            "page": page,
            "primary_release_year": year,
        }
        response = requests.get(base_url, params=params)
        if response.status_code != 200:
            print(f"Erreur page {page} : {response.status_code}")
            break

        data = response.json()
        movies.extend(data.get("results", []))

        print(f"Page {page} récupérée, total films: {len(movies)}")

        # Gestion rate limit simple, attends 0.25s entre les appels
        time.sleep(0.25)

        # Si on a récupéré toutes les pages dispo, stoppe
        if page >= data.get("total_pages", 0):
            break

    return movies

if __name__ == "__main__":


    films = get_movies_by_year(YEAR, MAX_PAGES)

    with open("movies.json", "w", encoding="utf-8") as f:
        json.dump(films, f, ensure_ascii=False, indent=4)

    # Affiche les 3 premiers films avec titre et genres
    for film in films[:3]:
        print(f"Titre: {film['title']}")
        print(f"Date de sortie: {film.get('release_date')}")
        print(f"Genres IDs: {film.get('genre_ids')}")
        print("---")
