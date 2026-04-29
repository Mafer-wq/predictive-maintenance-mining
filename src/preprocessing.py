"""
preprocessing.py

Incluye:
- Cálculo de RUL
- Eliminación de sensores irrelevantes

Nota: Se aplica lógica estándar de mantenimiento predictivo
"""

import pandas as pd
def calcular_rul(df):
    """
    Calcula Remaining Useful Life (RUL)

    Se aplica un límite superior (clip) para modelar degradación por tramos
    """
    max_ciclos = df.groupby('unidad')['ciclo'].max().reset_index() #Obtenemos cuándo falló cada máquina
    max_ciclos.columns = ['unidad', 'max_ciclo']
    
    df = df.merge(max_ciclos, on='unidad', how='left') #Unimos el número de ciclo actual con el número de ciclo máximo para cada máquina
    
    df['RUL'] = df['max_ciclo'] - df['ciclo'] #Calculamos el RUL restando el ciclo actual al ciclo máximo (cuando falla la máquina)
    
    #Aplicamos modelo por tramos para limitar el RUL a 125 ciclos, ya que así asumimos que la máquina no empieza a deteriorarse hasta ese 
    # punto de esa forma evitamos que se pierda precisión donde importa que es cerca del fallo.

    df['RUL'] = df['RUL'].clip(upper=125)
    
    return df.drop(columns=['max_ciclo']) #Eliminamos la columna temporal que contiene el número de ciclo máximo, ya que no es necesaria para el análisis posterior
    
def eliminar_sensores_constantes(df):
    """
    Elimina sensores que no aportan información (sin variabilidad)

    Retorna:
    - DataFrame limpio
    - Lista de columnas eliminadas (clave para aplicar en test)
    """
    sensores = df.filter(like='sensor_') #Seleccionamos solo las columnas de sensores para analizar su variabilidad
    
    nunique = sensores.nunique() #Cuenta cuántos valores distintos tiene cada sensor
    
    sensores_constantes = nunique[nunique == 1].index.tolist()
    #Identificamos los sensores que tienen solo un valor distinto (constantes) y obtenemos sus nombres, si solo tiene 1 valor -> no sirve

    columnas_a_eliminar = sensores_constantes + ['conf1', 'conf2', 'conf3']
    
    df_limpio = df.drop(columns=columnas_a_eliminar) #Eliminamos ruido 
    
    return df_limpio, columnas_a_eliminar
