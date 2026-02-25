# ============================================================
# SVD (MovieLens 100k) - CC3074 Minería de Datos
# Descarga -> carga -> matriz user-item -> TruncatedSVD -> gráficos -> interpretación simple
# ============================================================

import os
import zipfile
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import TruncatedSVD

# -----------------------------
# 1) Descargar y descomprimir MovieLens 100k
# -----------------------------
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
ZIP_NAME = "ml-100k.zip"
DATA_DIR = "ml-100k"

def download_and_extract_movielens(url=URL, zip_name=ZIP_NAME, data_dir=DATA_DIR):
    if not os.path.exists(zip_name):
        print(f"Descargando {zip_name} ...")
        urllib.request.urlretrieve(url, zip_name)
        print("Descarga completa.")

    if not os.path.exists(data_dir):
        print(f"Extrayendo en ./{data_dir} ...")
        with zipfile.ZipFile(zip_name, "r") as z:
            z.extractall(".")
        print("Extracción completa.")
    else:
        print(f"Carpeta ./{data_dir} ya existe. No se vuelve a extraer.")

download_and_extract_movielens()

# Rutas de archivos
ratings_path = os.path.join(DATA_DIR, "u.data")
items_path = os.path.join(DATA_DIR, "u.item")

if not os.path.exists(ratings_path):
    raise FileNotFoundError(f"No encuentro {ratings_path}. Revisa que el zip se haya extraído bien.")

if not os.path.exists(items_path):
    raise FileNotFoundError(f"No encuentro {items_path}. Revisa que el zip se haya extraído bien.")

# -----------------------------
# 2) Cargar ratings (u.data) y movies (u.item)
# -----------------------------
ratings = pd.read_csv(
    ratings_path,
    sep="\t",
    names=["user_id", "item_id", "rating", "timestamp"],
)

# u.item está separado por '|' y viene en latin-1
movies_raw = pd.read_csv(
    items_path,
    sep="|",
    header=None,
    encoding="latin-1",
)

movies = movies_raw[[0, 1]].copy()
movies.columns = ["item_id", "title"]
movie_title = dict(zip(movies["item_id"], movies["title"]))

print("Ratings shape:", ratings.shape)
print("Movies shape:", movies.shape)
print("Usuarios únicos:", ratings["user_id"].nunique())
print("Películas únicas:", ratings["item_id"].nunique())

# -----------------------------
# 3) Construir matriz usuario-película (user-item matrix)
# -----------------------------
R = ratings.pivot_table(
    index="user_id",
    columns="item_id",
    values="rating",
    aggfunc="mean"
).fillna(0.0)

print("Matriz R (usuarios x películas):", R.shape)  # esperado ~ (943, 1682)

# centrar ratings por usuario 
CENTER_BY_USER = True
if CENTER_BY_USER:
    R_used = R.sub(R.mean(axis=1), axis=0).fillna(0.0)
    print("Usando R centrada por usuario.")
else:
    R_used = R
    print("Usando R sin centrar.")

# -----------------------------
# 4) Aplicar SVD (TruncatedSVD)
# -----------------------------
k = 50  
svd = TruncatedSVD(n_components=k, random_state=42)
U_k = svd.fit_transform(R_used)     # embedding de usuarios (n_users x k)
V_k = svd.components_               # (k x n_items)

explained = svd.explained_variance_ratio_
cum_explained = np.cumsum(explained)

print(f"\nSVD listo con k={k}")
print("Varianza explicada total (acumulada):", float(cum_explained[-1]))

# -----------------------------
# 5) Gráfica: varianza explicada acumulada
# -----------------------------
plt.figure()
plt.plot(range(1, k + 1), cum_explained)
plt.xlabel("Número de componentes (k)")
plt.ylabel("Varianza explicada acumulada")
title_center = "centrado por usuario" if CENTER_BY_USER else "sin centrar"
plt.title(f"MovieLens 100k - TruncatedSVD ({title_center})")
plt.grid(True)
plt.show()

# -----------------------------
# 6) Mostrar top películas por componente (interpretación)
# -----------------------------
item_ids = R_used.columns.to_numpy()

def top_movies_for_component(comp_idx, topn=10):
    """
    Devuelve listas de (item_id, title, weight) para:
      - top positivos (pesos más altos)
      - top negativos (pesos más bajos)
    """
    weights = V_k[comp_idx]
    top_pos_idx = np.argsort(weights)[-topn:][::-1]
    top_neg_idx = np.argsort(weights)[:topn]

    top_pos = [(int(item_ids[i]), movie_title.get(int(item_ids[i]), "??"), float(weights[i])) for i in top_pos_idx]
    top_neg = [(int(item_ids[i]), movie_title.get(int(item_ids[i]), "??"), float(weights[i])) for i in top_neg_idx]
    return top_pos, top_neg

# Muestra interpretación para primeras 3 componentes
n_components_to_show = 3
for c in range(min(n_components_to_show, k)):
    pos, neg = top_movies_for_component(c, topn=10)

    print("\n" + "=" * 60)
    print(f"Componente {c+1}")
    print("- Top 10 películas (+) (peso alto):")
    for mid, title, w in pos:
        print(f"{mid:4d} | {w: .4f} | {title}")

    print("- Top 10 películas (-) (peso bajo):")
    for mid, title, w in neg:
        print(f"{mid:4d} | {w: .4f} | {title}")

# -----------------------------
# 7) (Opcional) Ejemplo simple: recomendaciones aproximadas para un usuario
# -----------------------------
# Reconstrucción aproximada: R_hat = U_k * V_k
# Nota: si CENTER_BY_USER=True, la reconstrucción está centrada. Se puede sumar la media del usuario para regresar a escala.
DO_RECOMMENDATION_EXAMPLE = True

if DO_RECOMMENDATION_EXAMPLE:
    user_id = 1  # cambia esto a un usuario 1..943
    user_index = list(R_used.index).index(user_id)

    R_hat_centered = U_k @ V_k  # (n_users x n_items)
    user_scores = R_hat_centered[user_index, :]  # score por película

    # Si centramos, volvemos a sumar la media original del usuario para scores comparables
    if CENTER_BY_USER:
        user_mean = R.loc[user_id].mean()  # media de sus ratings (en la matriz sin centrar)
        user_scores = user_scores + user_mean

    # Evitar recomendar películas ya calificadas (rating > 0 en R original)
    already_rated = (R.loc[user_id].to_numpy() > 0)
    user_scores = np.where(already_rated, -np.inf, user_scores)

    topN = 10
    top_items_idx = np.argsort(user_scores)[-topN:][::-1]
    recs = [(int(item_ids[i]), movie_title.get(int(item_ids[i]), "??"), float(user_scores[i])) for i in top_items_idx]

    print("\n" + "=" * 60)
    print(f"Top {topN} recomendaciones (aprox) para user_id={user_id}:")
    for mid, title, score in recs:
        print(f"{mid:4d} | score={score: .4f} | {title}")