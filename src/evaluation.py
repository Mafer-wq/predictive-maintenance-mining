"""
evaluation.py

Funciones de evaluación del modelo
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

def evaluar_modelo(y_true, y_pred):
    """
    Métricas básicas de regresión
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")


def plot_pred_vs_real(y_true, y_pred):
    """
    Visualización de predicción vs valor real
    """
    plt.figure(figsize=(8,6))
    plt.scatter(y_true, y_pred, alpha=0.3)
    plt.plot([0,150],[0,150])
    plt.xlabel("RUL Real")
    plt.ylabel("RUL Predicho")
    plt.title("Predicción vs Real")
    plt.show()


def nasa_score(y_true, y_pred):
    """
    Métrica oficial NASA (penaliza errores de forma asimétrica)
    """
    score = 0
    for yt, yp in zip(y_true, y_pred):
        d = yp - yt
        if d < 0:
            score += np.exp(-d/13) - 1
        else:
            score += np.exp(d/10) - 1
    return score