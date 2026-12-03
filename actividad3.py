
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==========================================
# ACTIVIDAD 3. K-MEANS
# ==========================================

print("=" * 65)
print("ACTIVIDAD 3: K-MEANS")
print("LOGISTICA MEXICANA S.A. DE C.V.")
print("=" * 65)

# Crear carpetas
os.makedirs("modelos", exist_ok=True)
os.makedirs("resultados", exist_ok=True)

# Cargar datos de la actividad 1
datos = pd.read_csv("datos/envios_logistica.csv")

print("\nDATOS CARGADOS CORRECTAMENTE")
print("Total de registros:", len(datos))

# Seleccionar variables
variables = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes"
]

X_kmeans = datos[variables]

# Estandarizar los datos
print("\nESTANDARIZANDO DATOS...")

escalador = StandardScaler()

X_escalado = escalador.fit_transform(X_kmeans)

# Crear modelo K-Means
modelo_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Entrenar modelo y obtener grupos
print("\nENTRENANDO MODELO K-MEANS...")

datos["cluster"] = modelo_kmeans.fit_predict(
    X_escalado
)

# Mostrar cantidad de registros por grupo
print("\nCANTIDAD POR CLUSTER:")

print(
    datos["cluster"].value_counts().sort_index()
)

# Analizar perfiles de los grupos
perfil = datos.groupby("cluster")[
    variables + ["retraso"]
].mean()

perfil["porcentaje_retrasos"] = (
    datos.groupby("cluster")["retraso"].mean() * 100
)

print("\nPERFILES DE CLUSTERS:")
print(perfil)

# Guardar perfiles
perfil.to_csv(
    "resultados/perfil_clusters.csv"
)

# Crear muestra para grafica
muestra = datos.sample(
    15000,
    random_state=42
)

# Grafica de dispersion
plt.figure(figsize=(9, 6))

plt.scatter(
    muestra["distancia_km"],
    muestra["peso_kg"],
    c=muestra["cluster"],
    alpha=0.5
)

plt.xlabel("Distancia km")
plt.ylabel("Peso kg")

plt.title("Segmentacion de envios - K-Means")

plt.tight_layout()

plt.savefig(
    "resultados/segmentacion_kmeans.png"
)

plt.close()

# Guardar modelo
joblib.dump(
    modelo_kmeans,
    "modelos/kmeans.joblib"
)

# Guardar escalador
joblib.dump(
    escalador,
    "modelos/escalador.joblib"
)

# Guardar envios segmentados
datos.to_csv(
    "resultados/envios_segmentados.csv",
    index=False
)

print("\nMODELO K-MEANS GUARDADO CORRECTAMENTE")

print("\nACTIVIDAD 3 FINALIZADA CORRECTAMENTE.")
