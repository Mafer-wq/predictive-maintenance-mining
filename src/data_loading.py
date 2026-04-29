"""Funciones para cargar los archivos del dataset NASA C-MAPSS FD001."""
from pathlib import Path
import pandas as pd

# El dataset original tiene 26 columnas:
# 1 unidad, 1 ciclo, 3 condiciones operativas y 21 sensores.
COLUMNAS_CMAPSS = (
    ["unidad", "ciclo", "conf1", "conf2", "conf3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def cargar_datos(ruta: str | Path) -> pd.DataFrame:
    """Carga train_FD001.txt o test_FD001.txt en un DataFrame con nombres claros.

    Los archivos vienen separados por espacios y pueden tener espacios extra al final
    de cada linea. Por eso se usa sep=r"\\s+".
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontro el archivo: {ruta}")

    return pd.read_csv(ruta, sep=r"\s+", header=None, names=COLUMNAS_CMAPSS)


def cargar_rul(ruta: str | Path) -> pd.Series:
    """Carga RUL_FD001.txt.

    Este archivo contiene una fila por motor del conjunto test. Cada valor es el RUL
    real en el ultimo ciclo observado de ese motor.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontro el archivo: {ruta}")

    rul = pd.read_csv(ruta, sep=r"\s+", header=None, names=["RUL"])
    
    #Añadimos índice por unidad para facilitar merges posteriores. El índice original es 0-based, pero las unidades empiezan en 1.
    rul.index = range(1, len(rul) + 1)
    
    return rul["RUL"]




