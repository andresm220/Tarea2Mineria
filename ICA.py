# ============================================================
# ICA (FastICA) - Señales biomédicas (ejemplo reproducible)
# - Si ya tienes un dataset (MIT-BIH P-Wave o EEG Mental Arithmetic),
#   solo reemplaza la sección 1) de carga para leer tus señales reales.
# - Este script genera una mezcla de señales y luego las separa con ICA,
#   mostrando cómo interpretar la separación de fuentes.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1) Señales de ejemplo (simulación)  <-- reemplaza esto por tu dataset real
# -----------------------------
# Nota: para la tarea, idealmente cargas un archivo real de EEG/ECG
# y armas una matriz X con shape (n_muestras, n_canales).

np.random.seed(42)
n_samples = 4000
t = np.linspace(0, 8, n_samples)

# "Fuentes" originales (no observables directamente)
s1 = np.sin(2 * t)                  # señal tipo seno (simula patrón periódico)
s2 = np.sign(np.sin(3 * t))         # señal tipo cuadrada
s3 = np.sin(5 * t)                  # otra frecuencia

S = np.c_[s1, s2, s3]
S = StandardScaler().fit_transform(S)  # normalizar fuentes

# Mezcla lineal (lo que "medimos" en sensores/canales)
A = np.array([[1, 1, 0.5],
              [0.5, 2, 1.0],
              [1.5, 1, 2.0]])
X = S @ A.T  # X: señales mezcladas (observadas)

# -----------------------------
# 2) Aplicar ICA
# -----------------------------
n_components = 3
ica = FastICA(n_components=n_components, random_state=42, max_iter=2000)
S_hat = ica.fit_transform(X)   # fuentes estimadas (separadas)
A_hat = ica.mixing_            # matriz de mezcla estimada

# -----------------------------
# 3) Gráficas: fuentes reales vs mezclas vs fuentes separadas
# -----------------------------
plt.figure()
plt.plot(t, S[:, 0], label="Fuente 1")
plt.plot(t, S[:, 1], label="Fuente 2")
plt.plot(t, S[:, 2], label="Fuente 3")
plt.title("Fuentes originales (simuladas)")
plt.xlabel("Tiempo")
plt.ylabel("Amplitud (normalizada)")
plt.legend()
plt.show()

plt.figure()
plt.plot(t, X[:, 0], label="Canal 1 (mezcla)")
plt.plot(t, X[:, 1], label="Canal 2 (mezcla)")
plt.plot(t, X[:, 2], label="Canal 3 (mezcla)")
plt.title("Señales observadas (mezcladas)")
plt.xlabel("Tiempo")
plt.ylabel("Amplitud")
plt.legend()
plt.show()

plt.figure()
plt.plot(t, S_hat[:, 0], label="Componente ICA 1")
plt.plot(t, S_hat[:, 1], label="Componente ICA 2")
plt.plot(t, S_hat[:, 2], label="Componente ICA 3")
plt.title("Componentes separados por ICA (FastICA)")
plt.xlabel("Tiempo")
plt.ylabel("Amplitud")
plt.legend()
plt.show()

# -----------------------------
# 4) Tips para usar con dataset real (EEG/ECG)
# -----------------------------
# - Si tu dataset tiene múltiples canales: X debe ser (n_muestras, n_canales).
# - Estandariza por canal: StandardScaler().fit_transform(X).
# - Elige n_components <= n_canales.
# - Grafica canales originales y componentes ICA para mostrar separación
#   (artefactos, ruido, latidos, parpadeos, etc.).