
import os
import pandas as pd
import joblib
import torch

# ==========================================
# ACTIVIDAD 5. VERIFICACION GENERAL
# ==========================================

print("=" * 65)
print("ACTIVIDAD 5: VERIFICACION GENERAL")
print("LOGISTICA MEXICANA S.A. DE C.V.")
print("=" * 65)

# Cargar datos
print("\nCARGANDO DATOS...")

datos = pd.read_csv("resultados/envios_segmentados.csv")

# Verificar cantidad de registros
TOTAL_ENVIOS = 1_000_000

print("\nTOTAL DE REGISTROS:", len(datos))

# Mostrar columnas
print("\nCOLUMNAS:")
print(list(datos.columns))

# Verificar valores nulos
print("\nVALORES NULOS:")

print(datos.isnull().sum())

total_nulos = datos.isnull().sum().sum()

print("\nTOTAL DE VALORES NULOS:", total_nulos)

# Verificar clusters
print("\nCANTIDAD DE CLUSTERS:")

cantidad_clusters = datos["cluster"].nunique()

print(cantidad_clusters)

print("\nDISTRIBUCION DE CLUSTERS:")

print(datos["cluster"].value_counts().sort_index())

# Verificar variable retraso
print("\nVALORES DE RETRASO:")

print(datos["retraso"].value_counts())

# Verificar archivos generados
print("\nVERIFICANDO ARCHIVOS...")

archivos = [
    "datos/envios_logistica.csv",
    "modelos/random_forest.joblib",
    "modelos/kmeans.joblib",
    "modelos/escalador.joblib",
    "resultados/matriz_confusion.png",
    "resultados/importancia_variables.csv",
    "resultados/perfil_clusters.csv",
    "resultados/segmentacion_kmeans.png",
    "resultados/envios_segmentados.csv",
    "modelos/cnn_logistica.pth",
    "resultados/prediccion_cnn.png"
]

for archivo in archivos:

    if os.path.exists(archivo):

        print("[OK] Archivo encontrado:", archivo)

    else:

        print("[FALTA] Archivo no encontrado:", archivo)

# ==========================================
# VALIDACIONES
# ==========================================

print("\n" + "=" * 65)
print("VALIDACIONES GENERALES")
print("=" * 65)

assert len(datos) == TOTAL_ENVIOS, "Cantidad incorrecta de registros"

assert total_nulos == 0, "Existen valores nulos"

assert cantidad_clusters == 3, "La cantidad de clusters no es 3"

assert datos["retraso"].isin([0, 1]).all(), "Valores de retraso incorrectos"

assert datos["cluster"].isin([0, 1, 2]).all(), "Clusters incorrectos"

print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")

print("\nPROYECTO FINALIZADO.")
