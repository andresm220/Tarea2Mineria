# ============================================================
# t-SNE (Breast Cancer Wisconsin - Kaggle)
# Dataset: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
# Archivo típico: data.csv con columnas id, diagnosis, ... , Unnamed: 32
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# -----------------------------
# 1) Cargar dataset (Kaggle)
# -----------------------------
CSV_PATH = os.path.join(os.path.dirname(__file__), "data.csv")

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

print("Shape X:", X.shape)   # esperado: (569, 30) :contentReference[oaicite:1]{index=1}
print("Distribución clases (1=Maligno, 0=Benigno):")
print(y.value_counts())

# -----------------------------
# 3) Estandarizar (muy importante para t-SNE)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 4) Ejecutar t-SNE
# -----------------------------
# Nota: random_state para reproducibilidad.
# perplexity común: 5..50 (siempre < n_samples)
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    random_state=42
)

X_tsne = tsne.fit_transform(X_scaled)

# -----------------------------
# 5) Visualización
# -----------------------------
plt.figure()
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y)
plt.title("t-SNE - Breast Cancer Wisconsin (Kaggle)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.show()

