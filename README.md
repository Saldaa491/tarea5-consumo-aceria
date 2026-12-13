# Tarea 5 - Consumo de energía eléctrica de una acería

**Estudiante:** Adrián Saldaña Pacheco  
**Tutor:** Andrés Felipe Valencia  
**Curso:** Fundamentos de Análisis Cuantitativo (553318631)  
**Fecha:** Diciembre de 2026  
**Versión:** 2.0

## 1. Descripción del proyecto

Este proyecto analiza el consumo de energía eléctrica de una acería durante el año 2018, utilizando datos reales registrados cada 15 minutos.

El análisis busca identificar las diferencias de consumo entre días hábiles y fines de semana, estudiar el comportamiento horario de la energía y evaluar modelos de pronóstico del consumo diario.

## 2. Pregunta de investigación

Durante 2018, ¿cuánta más energía consume en promedio un día hábil que un día de fin de semana, cómo se reparte el consumo durante el día y qué tan bien se puede pronosticar el consumo diario?

## 3. Fuente de datos

Sathishkumar V E, Shin y Cho (2021).  
Steel Industry Energy Consumption. UCI Machine Learning Repository.

- DOI: https://doi.org/10.24432/C52G8C
- Registros: 35.040
- Periodo: 1 de enero al 31 de diciembre de 2018.
- Frecuencia: cada 15 minutos.
- Licencia: CC BY 4.0.

## 4. Tecnologías utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- SciPy
- Scikit-learn

## 5. Metodología

El proyecto desarrolla las siguientes actividades:

1. Lectura y validación de los datos.
2. Análisis descriptivo de lecturas de consumo.
3. Comparación del consumo diario entre días hábiles y fines de semana.
4. Cálculo de diferencia porcentual e intervalo de confianza del 95 % mediante el método de Welch.
5. Análisis del perfil horario de consumo.
6. Evaluación de cuatro alternativas de pronóstico diario.
7. Evaluación de errores mediante MAE y RMSE.
8. Agrupamiento de perfiles diarios mediante K-Means y evaluación con silhouette.

## 6. Resultados principales

Los resultados obtenidos en la ejecución del programa fueron:

| Indicador | Resultado |
|---|---:|
| Consumo promedio en día hábil | 3.227,97 kWh/día |
| Consumo promedio en fin de semana | 1.126,30 kWh/día |
| Diferencia relativa | 186,60 % |
| MAE del mejor modelo | 676,34 kWh/día |
| Número de grupos K-Means | 2 |
| Coeficiente silhouette | 0,461 |

El modelo con menor MAE fue el promedio histórico del mismo día de la semana.

## 7. Estructura del repositorio

```text
tarea5-consumo-aceria/
├── tarea5_aceria.py
├── Steel_industry_data.csv
├── README.md
├── .gitignore
└── resultados/
    ├── figuras/
    ├── tablas/
    └── resultados.json
```

## 8. Instalación y ejecución

Instalar las dependencias:

```bash
python -m pip install pandas numpy matplotlib scipy scikit-learn
```

Ejecutar el análisis:

```bash
python tarea5_aceria.py
```

El programa genera automáticamente las figuras, tablas y el archivo `resultados.json` dentro de la carpeta `resultados/`.

## 9. Autor

**Adrián Saldaña Pacheco**  
Estudiante de la Universidad Nacional Abierta y a Distancia (UNAD).

**Tutor:** Andrés Felipe Valencia.

## 10. Repositorio

https://github.com/Saldaa491/tarea5-consumo-aceria
