"""
predict_rul.py

Consulta el RUL estimado para registros nuevos usando el mismo pipeline de entrenamiento.

Uso:
    python predict_rul.py --input data/nuevo_registro.csv

El CSV de entrada debe tener las columnas originales de C-MAPSS:
unidad,ciclo,conf1,conf2,conf3,sensor_1,...,sensor_21

Puedes incluir una sola fila o varios ciclos por unidad. Si incluyes varios ciclos,
el script predice sobre el ultimo ciclo disponible de cada unidad.
"""

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

from src.data_loading import COLUMNAS_CMAPSS, cargar_datos
from src.preprocessing import calcular_rul, eliminar_sensores_constantes
from src.feature_engineering import crear_features
from src.modeling import entrenar_modelo
from src.utils import obtener_ultimo_ciclo_por_unidad


BASE_DIR = Path(__file__).resolve().parent


def entrenar_pipeline():
    """Entrena el modelo y devuelve tambien las columnas esperadas."""
    df_train = cargar_datos(BASE_DIR / "data" / "train_FD001.txt")
    df_train = calcular_rul(df_train)
    df_train, columnas_eliminadas = eliminar_sensores_constantes(df_train)
    df_train = crear_features(df_train)

    drop_cols = ["unidad", "ciclo", "RUL"]
    X_train = df_train.drop(columns=drop_cols)
    y_train = df_train["RUL"]

    modelo = entrenar_modelo(X_train, y_train)
    return modelo, columnas_eliminadas, X_train.columns


def cargar_registros_nuevos(ruta: Path) -> pd.DataFrame:
    """Carga y valida un CSV con registros nuevos."""
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontro el archivo: {ruta}")

    df = pd.read_csv(ruta)
    columnas_faltantes = [col for col in COLUMNAS_CMAPSS if col not in df.columns]
    if columnas_faltantes:
        raise ValueError(
            "Al CSV le faltan estas columnas: " + ", ".join(columnas_faltantes)
        )

    return df[COLUMNAS_CMAPSS].copy()


def predecir_rul(ruta_csv: Path) -> pd.DataFrame:
    """Predice RUL para el ultimo ciclo de cada unidad del CSV."""
    modelo, columnas_eliminadas, columnas_modelo = entrenar_pipeline()

    df_nuevo = cargar_registros_nuevos(ruta_csv)
    df_nuevo = df_nuevo.drop(columns=columnas_eliminadas, errors="ignore")
    df_nuevo = crear_features(df_nuevo)
    df_final = obtener_ultimo_ciclo_por_unidad(df_nuevo)

    X_nuevo = df_final.drop(columns=["unidad", "ciclo"])
    X_nuevo = X_nuevo.reindex(columns=columnas_modelo)

    pred = modelo.predict(X_nuevo)

    resultado = df_final[["unidad", "ciclo"]].copy()
    resultado["RUL_estimado"] = pred.round(2)
    return resultado


def main():
    parser = argparse.ArgumentParser(
        description="Predice la vida util restante para registros nuevos."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Ruta del CSV con los registros nuevos.",
    )
    args = parser.parse_args()

    resultado = predecir_rul(args.input)
    print("\n=== CONSULTA RUL ===")
    print(resultado.to_string(index=False))


if __name__ == "__main__":
    main()