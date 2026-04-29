"""
main.py

Pipeline completo de mantenimiento predictivo
Aplicado a maquinaria minera (simulación con NASA C-MAPSS)
"""

import pandas as pd

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from src.data_loading import cargar_datos
from src.preprocessing import calcular_rul, eliminar_sensores_constantes
from src.feature_engineering import crear_features
from src.modeling import entrenar_modelo
from src.evaluation import evaluar_modelo, plot_pred_vs_real, nasa_score
from src.utils import split_por_unidad, obtener_ultimo_ciclo_por_unidad


# =========================
# 1. CARGA
# =========================
BASE_DIR = Path(__file__).resolve().parent

df = cargar_datos(BASE_DIR / "data" / "train_FD001.txt")

# =========================
# 2. PREPROCESAMIENTO
# =========================
df = calcular_rul(df)
df, columnas_eliminadas = eliminar_sensores_constantes(df)

# =========================
# 3. FEATURES
# =========================
df = crear_features(df)

# =========================
# 4. SPLIT
# =========================
train, val = split_por_unidad(df)

drop_cols = ['unidad', 'ciclo', 'RUL']

X_train = train.drop(columns=drop_cols)
y_train = train['RUL']

X_val = val.drop(columns=drop_cols)
y_val = val['RUL']

# =========================
# 5. MODELO
# =========================
modelo = entrenar_modelo(X_train, y_train)

# =========================
# 6. VALIDACIÓN INTERNA
# =========================
pred_val = modelo.predict(X_val)

print("=== VALIDACIÓN INTERNA ===")
evaluar_modelo(y_val, pred_val)

# =========================
# 7. TEST REAL (NASA)
# =========================
df_test = cargar_datos(BASE_DIR / "data" / "test_FD001.txt")

# aplicar mismas columnas eliminadas
df_test = df_test.drop(columns=columnas_eliminadas, errors='ignore')

df_test = crear_features(df_test)

df_test_final = obtener_ultimo_ciclo_por_unidad(df_test)

X_test = df_test_final.drop(columns=['unidad', 'ciclo'])

# cargar RUL real
rul_test = pd.read_csv(BASE_DIR / "data" / "RUL_FD001.txt", header=None, names=["RUL"])
    
pred_test = modelo.predict(X_test)

print("\n=== TEST REAL NASA ===")
evaluar_modelo(rul_test['RUL'], pred_test)

print(f"NASA Score: {nasa_score(rul_test['RUL'], pred_test):.2f}")

# =========================
# 8. VISUALIZACIÓN
# =========================
plot_pred_vs_real(rul_test['RUL'], pred_test)