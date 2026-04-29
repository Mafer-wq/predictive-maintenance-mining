"""
feature_engineering.py

Genera variables temporales:
- Lags (memoria)
- Diferencias (tendencia)
- Rolling (suavizado)

Estas features capturan degradación progresiva de maquinaria
"""
import pandas as pd

def crear_features(df):
    sensores = [col for col in df.columns if 'sensor' in col] #Seleccionamos solo las columnas de sensores para crear las nuevas features
    
    df_final = []
    
    for unidad in df['unidad'].unique(): #Iteramos por cada máquina para crear features temporalmente coherentes, evitando mezclar ciclos de diferentes máquinas
        temp = df[df['unidad'] == unidad].copy()
        
        # Ciclo crudo (le da contexto al modelo)
        temp['ciclo_raw'] = temp['ciclo']
        # =========================
        # LAGS (memoria temporal)
        # =========================
        for lag in [1, 3, 5]:
            temp[[f'{s}_lag{lag}' for s in sensores]] = temp[sensores].shift(lag) 
        #Creamos nuevas columnas para cada sensor con su valor desplazado hacia abajo (lag), esto captura la memoria temporal de cada sensor, es decir, cómo ha evolucionado en los ciclos anteriores.
        
        # =========================
        # DIFERENCIAS (velocidad de degradación)
        # =========================
        temp[[f'{s}_diff' for s in sensores]] = temp[sensores].diff()  
        #Creamos nuevas columnas para cada sensor con la diferencia entre el valor actual y el anterior, esto captura la tendencia de cada sensor, es decir, si está aumentando o disminuyendo, lo cual puede ser indicativo de degradación.
        
        # =========================
        # ROLLING MEAN (suavizado)
        # =========================
        temp[[f'{s}_roll_mean10' for s in sensores]] = temp[sensores].rolling(10).mean()  
        #Creamos nuevas columnas para cada sensor con la media móvil de los últimos 10 ciclos, esto suaviza las fluctuaciones y resalta tendencias a largo plazo en los sensores, lo cual puede ser útil para detectar patrones de degradación.
        
        df_final.append(temp)
    
    df_final = pd.concat(df_final)

    #No uso fillna(0) puesto que XGBoost maneja NaN
    return df_final        