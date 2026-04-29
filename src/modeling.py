"""
modeling.py

Entrenamiento de modelos de Machine Learning
"""
"""
modeling.py

Entrenamiento del modelo de machine learning
"""

from xgboost import XGBRegressor

def entrenar_modelo(X_train, y_train):
    """
    Modelo XGBoost optimizado manualmente (más estable que GridSearch en este punto)
    """
    modelo = XGBRegressor(
        n_estimators=600,
        max_depth=7,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    modelo.fit(X_train, y_train)
    
    return modelo
