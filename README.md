# Predictive Maintenance Mining

Proyecto de mantenimiento predictivo para estimar la **vida util restante (Remaining Useful Life, RUL)** de equipos usando el dataset NASA C-MAPSS FD001.

El objetivo es entrenar un modelo de machine learning que, a partir de lecturas historicas de sensores, estime cuantos ciclos le quedan a un equipo antes de fallar.

## Dataset

Este proyecto usa el dataset **NASA C-MAPSS FD001**.

Los archivos esperados deben colocarse en la carpeta `data/`:

```text
data/
├── train_FD001.txt
├── test_FD001.txt
├── RUL_FD001.txt
└── nuevo_registro.csv
```

Por defecto, los archivos `.txt` del dataset estan ignorados en `.gitignore`, por lo que no se suben a GitHub. Esto mantiene el repositorio mas liviano. Para ejecutar el proyecto en otra computadora, descarga el dataset y copia esos archivos dentro de `data/`.

## Estructura

```text
predictive-maintenance-mining/
├── data/
│   └── nuevo_registro.csv
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   ├── evaluation.py
│   └── utils.py
├── main.py
├── predict_rul.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Flujo del proyecto

1. Cargar los datos NASA C-MAPSS FD001.
2. Calcular el RUL del conjunto de entrenamiento.
3. Limitar el RUL superior a 125 ciclos para enfocarse en la zona de degradacion relevante.
4. Eliminar sensores constantes y columnas operativas que no aportan informacion en este enfoque.
5. Crear variables temporales por unidad: lags, diferencias y medias moviles.
6. Dividir entrenamiento y validacion por unidad para evitar data leakage.
7. Entrenar un modelo `XGBRegressor`.
8. Evaluar con RMSE, MAE y NASA Score.
9. Consultar predicciones nuevas con `predict_rul.py`.

## Instalacion

```bash
pip install -r requirements.txt
```

## Entrenamiento y evaluacion

Ejecuta el pipeline principal:

```bash
python main.py
```

Ejemplo de salida esperada:

```text
=== VALIDACION INTERNA ===
RMSE: 15.45
MAE: 10.10

=== TEST REAL NASA ===
RMSE: 20.01
MAE: 14.68
NASA Score: 813.47
```

## Consulta de vida util para nuevos registros

Puedes colocar tus valores en:

```text
data/nuevo_registro.csv
```

El archivo debe tener estas columnas:

```text
unidad,ciclo,conf1,conf2,conf3,sensor_1,...,sensor_21
```

Luego ejecuta:

```bash
python predict_rul.py --input data/nuevo_registro.csv
```

Ejemplo de salida:

```text
=== CONSULTA RUL ===
 unidad  ciclo  RUL_estimado
      1      2        124.90
```

Importante: como el RUL se limita a 125 durante el entrenamiento, una prediccion cercana a `125` significa que el equipo parece estar sano o lejos de la falla. En la practica se interpreta como **125 ciclos o mas**, no como un valor exacto.

Para mejores predicciones, conviene ingresar varios ciclos de la misma unidad, no solo una fila, porque el modelo usa variables temporales como lags, diferencias y medias moviles.

## Analisis exploratorio

El notebook `notebooks/eda.ipynb` incluye una guia para revisar:

- Cantidad de unidades y ciclos.
- Distribucion de ciclos por motor.
- Calculo y distribucion del RUL.
- Sensores constantes.
- Evolucion de sensores por unidad.
- Correlacion entre sensores y RUL.

## Notas metodologicas

- La validacion se hace separando motores completos, no filas individuales.
- El test NASA se evalua usando el ultimo ciclo observado de cada unidad.
- El archivo `RUL_FD001.txt` viene ordenado por unidad; por eso las predicciones del test tambien deben alinearse por unidad.
- El limite `RUL <= 125` es una practica comun en este benchmark para representar una etapa inicial saludable y enfocarse en la degradacion cercana a la falla.

## Tecnologias

- Python
- pandas
- numpy
- scikit-learn
- XGBoost
- matplotlib
- seaborn

## Referencia   

A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA