# ============================================================
# UMAP (Breast Cancer Wisconsin - Kaggle)
# Dataset: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
# Archivo típico: data.csv con columnas id, diagnosis, ... , Unnamed: 32
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

# Requiere: pip install umap-learn
import umap

# -----------------------------
# 1) Cargar dataset (Kaggle)
# -----------------------------
# Opción A: si corres el script como archivo (.py)
CSV_PATH = os.path.join(os.path.dirname(__file__), "data.csv")

# Opción B: si lo corres en notebook, usa:
# CSV_PATH = "data.csv"

df = pd.read_csv(CSV_PATH)

# Limpieza típica del dataset Kaggle:
# - quitar columna vacía 'Unnamed: 32' si existe
# - quitar 'id' (no aporta al análisis)
drop_cols = []
if "Unnamed: 32" in df.columns:
    drop_cols.append("Unnamed: 32")
if "id" in df.columns:
    drop_cols.append("id")

df = df.drop(columns=drop_cols, errors="ignore")

# Validación mínima
if "diagnosis" not in df.columns:
    raise ValueError("No encuentro la columna 'diagnosis'. Revisa que cargaste el 'data.csv' correcto.")

# -----------------------------
# 2) Separar X (features) y y (clase) para colorear la gráfica
# -----------------------------
y = df["diagnosis"].map({"M": 1, "B": 0}).astype(int)  # M=maligno, B=benigno
X = df.drop(columns=["diagnosis"])

print("Shape X:", X.shape)   # esperado: (569, 30)
print("Distribución clases (1=Maligno, 0=Benigno):")
print(y.value_counts())

# -----------------------------
# 3) Estandarizar (importante para UMAP)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 4) Ejecutar UMAP
# -----------------------------
# Parámetros típicos:
# - n_neighbors: controla el balance local/global (15 es default común)
# - min_dist: qué tan apretados quedan los clusters (0.1–0.5 típico)
reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="euclidean",
    random_state=42
)

X_umap = reducer.fit_transform(X_scaled)

# -----------------------------
# 5) Visualización
# -----------------------------
plt.figure()
plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y)
plt.title("UMAP - Breast Cancer Wisconsin (Kaggle)")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.show()