# -*- coding: utf-8 -*-
"""
utils.py

Funciones auxiliares
"""

from sklearn.model_selection import train_test_split

def split_por_unidad(df):
    """
    Divide dataset evitando data leakage

    Se separa por unidad (máquina), no por filas
    """
    unidades = df['unidad'].unique()
    
    train_ids, val_ids = train_test_split(
        unidades,
        test_size=0.2,
        random_state=42
    )
    
    train = df[df['unidad'].isin(train_ids)]
    val = df[df['unidad'].isin(val_ids)]
    
    return train, val


def obtener_ultimo_ciclo_por_unidad(df):
    """
    Extrae el último registro de cada máquina

    Simula escenario real: solo conocemos el estado actual
    """
    return (
        df.sort_values(['unidad', 'ciclo'])
        .groupby('unidad', sort=False)
        .tail(1)
        .sort_values('unidad')
        .reset_index(drop=True)
    )