
import os
import numpy as np
import pandas as pd

# ==========================================
# ACTIVIDAD 1. GENERACION DE DATOS
# ==========================================

print("=" * 65)
print("GENERACION DE DATOS DE LOGISTICA")
print("LOGISTICA MEXICANA S.A. DE C.V.")
print("=" * 65)

# Configuracion
np.random.seed(42)

TOTAL_ENVIOS = 1_000_000

# Crear carpetas
os.makedirs("datos", exist_ok=True)

print("\nGENERANDO DATOS DE ENVIOS...")

# Generar variables
distancia_km = np.random.uniform(1, 1500, TOTAL_ENVIOS)

peso_kg = np.random.uniform(0.1, 40, TOTAL_ENVIOS)

trafico = np.random.randint(1, 11, TOTAL_ENVIOS)

preparacion_horas = np.random.uniform(0.1, 12, TOTAL_ENVIOS)

paquetes = np.random.randint(1, 21, TOTAL_ENVIOS)

# Calcular puntuacion de riesgo
puntuacion = (
    -3.8
    + 0.85 * (distancia_km / 100)
    + 0.32 * (trafico - 5)
    + 0.55 * (preparacion_horas - 2)
    + 0.08 * ((peso_kg - 20) / 5)
    + 0.18 * (paquetes - 2)
)

# Convertir puntuacion en probabilidad
probabilidad = 1 / (1 + np.exp(-puntuacion))

# Generar variable de retraso
retraso = (
    np.random.random(TOTAL_ENVIOS) < probabilidad
).astype(int)

# Crear DataFrame
datos = pd.DataFrame({
    "distancia_km": distancia_km,
    "peso_kg": peso_kg,
    "trafico": trafico,
    "preparacion_horas": preparacion_horas,
    "paquetes": paquetes,
    "retraso": retraso
})

# Mostrar informacion
print("\nPRIMEROS REGISTROS:")
print(datos.head())

print("\nINFORMACION DE LOS DATOS:")
print(datos.info())

print("\nRESUMEN ESTADISTICO:")
print(datos.describe())

print("\nDISTRIBUCION DE RETRASOS:")
print(datos["retraso"].value_counts())

# Guardar archivo CSV
datos.to_csv(
    "datos/envios_logistica.csv",
    index=False
)

print("\nDATOS GENERADOS:", len(datos))

print("\nACTIVIDAD 1 FINALIZADA CORRECTAMENTE.")
