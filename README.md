# 🧠 Prácticas de Aprendizaje No Supervisado: setas y tarjetas de crédito

Conjunto de **5 notebooks de prácticas** de *machine learning* no supervisado para el bootcamp de Data Analytics. Se trabajan dos datasets con características opuestas, para ver cómo cambia el enfoque según el tipo de datos y según si existe o no una etiqueta de referencia.

Cada notebook está completado y comentado: tras cada bloque de código hay una explicación paso a paso (🔎) y, en los puntos clave, un **insight de negocio** (💼).

---

## 📓 Notebooks

| Orden | Notebook | Dataset | Contenido |
|---|---|---|---|
| 1 | `Clustering-Mushrooms_notebook.ipynb` | Setas | Práctica completa: EDA, PCA, t-SNE, 4 algoritmos de clustering, validación con etiqueta y anomalías |
| 2 | `Clustering-PCA_notebook.ipynb` | Setas | Versión corta: PCA, Random Forest como línea base y K-Means |
| 3 | `Clustering-creditcard_notebook.ipynb` | Tarjetas | Segmentación de clientes sin etiqueta, perfiles de segmento y anomalías |
| 4 | `Clustering-PCA_extendido.ipynb` | Setas | Versión completa + apartado «Para ir más allá» |
| 5 | `Clustering-creditcard_extendido.ipynb` | Tarjetas | Versión completa + apartado «Para ir más allá» |

> Los notebooks 4 y 5 son versiones **extendidas** de los notebooks 1 y 3. Incluyen los mismos pasos y añaden extensiones opcionales.

---

## 📊 Datasets

| Dataset | Tipo de datos | ¿Hay etiqueta? | Objetivo |
|---|---|---|---|
| **Mushrooms** (`mushrooms.csv`, 8.124 × 23) | Categóricos | Sí (`class`: `e` comestible / `p` venenosa), usada **solo para validar** | Descubrir estructura sin ver la etiqueta |
| **Credit Card** (`credit_card.csv`, 8.950 × 18) | Numéricos | No | Segmentar clientes para una estrategia de marketing |

Fuentes: [Mushroom (Kaggle)](https://www.kaggle.com/uciml/mushroom-classification) · [Credit Card for Clustering (Kaggle)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)

---

## 🎯 Temas practicados

**Preparación de datos**
- Lectura de `.csv` y análisis exploratorio (EDA)
- Detección de nulos encubiertos (`?` en setas) y variables sin información (`veil-type`)
- Imputación (moda en categóricos, mediana en numéricos sesgados)
- One-Hot Encoding (setas) y escalado con `StandardScaler` (tarjetas)
- Separación train/test

**Reducción de dimensionalidad**
- PCA: varianza explicada, *scree plot* y número de componentes necesarias
- t-SNE para visualización no lineal
- (Opcional) UMAP

**Clustering**
- K-Means: método del codo y *silhouette*
- Clustering jerárquico (aglomerativo) y dendrograma
- Gaussian Mixture Models (GMM)
- DBSCAN y la importancia de la métrica de distancia (euclídea vs Jaccard)
- (Opcional) HDBSCAN

**Validación**
- Con etiqueta: Adjusted Rand Index (ARI) y NMI
- Sin etiqueta: *silhouette*, Davies-Bouldin y Calinski-Harabasz
- Interpretabilidad de los segmentos (heatmap de perfiles)

**Otras técnicas**
- Random Forest como línea base supervisada
- Detección de anomalías con Isolation Forest
- Reglas de asociación (setas) e ingeniería de KPIs con transformación logarítmica (tarjetas)

---

## 💡 Resultados y conclusiones principales

**🍄 Setas**
- Un Random Forest alcanza el 100 % en test, y con 4-10 componentes PCA basta para mantenerlo.
- K-Means (k=2) recupera buena parte de la estructura (ARI ≈ 0,62) sin ver la etiqueta, pero deja setas venenosas en el grupo «comestible»: **un clustering no debe usarse como filtro de seguridad**.
- t-SNE revela muchas «familias» muy homogéneas de setas.
- DBSCAN funciona mucho mejor con distancia Jaccard que con la euclídea en datos categóricos.
- El olor casi determina la clase: unas pocas reglas simples alcanzan ≈ 99 % de acierto.

**💳 Tarjetas**
- Datos muy sesgados y con escalas distintas: imputar y escalar es imprescindible.
- Los datos forman una **nube continua** (DBSCAN/HDBSCAN no encuentran grupos por densidad), pero K-Means obtiene 3 segmentos accionables:
  - **VIP / compradores activos** (~14 % de clientes, ~60 % de las compras): fidelizar.
  - **Poco activos** (~68 %): activar.
  - **Dependientes de efectivo** (~17 %, ~70 % de los adelantos): gestionar el riesgo.
- Los clientes atípicos son sobre todo clientes premium, no necesariamente fraude.

**Conclusión transversal:** no hay un algoritmo ni una métrica que gane siempre. El acierto está en elegir el preprocesado, la distancia y la forma de validar según el tipo de datos y el problema.

---

## 🚀 Cómo ejecutarlo

1. Coloca los datasets en una carpeta `data/` junto a los notebooks:
   ```
   data/mushrooms.csv
   data/credit_card.csv
   ```
2. **En Google Colab**, puedes descargarlos desde Drive (archivo compartido como «Cualquier persona con el enlace»), sustituyendo `ID_DEL_ARCHIVO` por el ID del enlace:
   ```python
   import os
   os.makedirs('data', exist_ok=True)
   !gdown ID_DEL_ARCHIVO -O data/mushrooms.csv
   ```
3. Ejecuta las celdas **en orden** (*Entorno de ejecución → Ejecutar todo*). Si reinicias el entorno, hay que volver a ejecutarlo desde el principio.
4. Para las partes opcionales: `!pip install umap-learn mlxtend`.

> Los resultados se obtuvieron con `RANDOM_STATE = 42`; pueden variar ligeramente según la versión de scikit-learn. En tarjetas, identifica cada segmento por su perfil y no por el número de cluster.

---

## 🔧 Tecnologías

Python · Pandas · NumPy · Matplotlib · Seaborn · SciPy · Scikit-learn (`PCA`, `TSNE`, `KMeans`, `AgglomerativeClustering`, `GaussianMixture`, `DBSCAN`, `IsolationForest`, `RandomForestClassifier` y métricas de clustering) · *(opcional)* `umap-learn`, `mlxtend`

---

## ⚠️ Limitaciones

- El dataset de setas procede de una guía de campo y está muy «limpio»; los resultados no son extrapolables sin validar con datos de otras regiones o especies.
- En tarjetas, los segmentos son tendencias de comportamiento, no categorías rígidas, y conviene reentrenar el modelo periódicamente.
