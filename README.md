# Segmentación de clientes y riesgo de abandono (Churn) con PCA + K-Means

Proyecto de Machine Learning no supervisado sobre el dataset **Telco Customer Churn** (IBM / Kaggle, 7.043 clientes, 21 variables). El objetivo es segmentar a los clientes de una empresa de telecomunicaciones y encontrar los grupos con mayor riesgo de abandono para priorizar acciones de retención.

## Enfoque
- **EDA:** tasa de churn global del 26,5 %. El abandono se concentra en contratos mes a mes (42,7 %), fibra óptica (41,9 %), pago con cheque electrónico (45,3 %) y clientes sin soporte técnico ni seguridad online (~42 % frente a ~15 %).
- **Preprocesamiento:** One-Hot Encoding en 16 variables categóricas y StandardScaler en 3 numéricas (40 variables). Split estratificado 80/20 y todo dentro de un `Pipeline` de scikit-learn para evitar fuga de datos.
- **Modelo:** PCA (90 % de varianza explicada → 15 componentes) + K-Means (k = 3, elegido por silhouette y método del codo).
- **Validación externa:** la variable `Churn` **no** entra al modelo; se usa después para medir la tasa de abandono de cada segmento.

## Resultados
| Segmento | % de clientes | Tasa de churn (test) | Perfil |
|---|---|---|---|
| **Alto riesgo** | 44 % | **43,8 %** | Antigüedad baja (mediana 11 meses), 88 % mes a mes, fibra, cheque electrónico, poco soporte |
| Riesgo medio | 34 % | 13,1 % | Clientes antiguos (mediana 60 meses), mayor cargo mensual, con servicios de soporte |
| Bajo riesgo | 22 % | 8,0 % | Sin servicio de internet, cargo bajo |

- El segmento de **alto riesgo concentra el 78 % de los abandonos** en el conjunto de prueba.
- Silhouette: 0,305 (train) / 0,308 (test). Davies-Bouldin: 1,375 / 1,373. Los segmentos son estables entre train y test.

## Tecnologías
Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

## Cómo ejecutarlo
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook churn_segmentacion_kmeans_pca.ipynb
```
El notebook lee `WA_Fn-UseC_-Telco-Customer-Churn.csv` desde la misma carpeta.

## Dataset
BlastChar (2018). *Telco Customer Churn* [Dataset]. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn

---
Autor: **Juan Camilo Castro López**. Proyecto de la Especialización en Big Data y Analítica de Datos.
