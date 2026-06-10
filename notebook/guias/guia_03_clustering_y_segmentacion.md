# Guía de defensa — Notebook 03: Clustering y segmentación

## Propósito del notebook

Este notebook es el tercero de los cuatro del pipeline y constituye el núcleo del TFM: aquí se construyen los segmentos de clientes. Recibe del Notebook 02 las matrices `hotel_features_scaled.csv` (63 551 clientes × 50 features escaladas con StandardScaler, la entrada del clustering) y `hotel_features.csv` (las mismas features sin escalar, para interpretar los perfiles) junto con los metadatos de features, además de `hotel_cleaned.csv` generado por el Notebook 01. Sobre una reducción PCA a 30 componentes (91,11 % de varianza retenida) realiza un barrido de K-means con k entre 3 y 8, valida los resultados con dos algoritmos alternativos (GMM y HDBSCAN), selecciona k=5 por consenso multi-métrico y estabilidad bootstrap, perfila los cinco segmentos con los scores proxy de actividad (CR, NS, GASTRO, OUT) y genera recomendaciones de actividades de Lisboa por segmento. Como salida persiste los modelos K-means de k=4 y k=5 (`.pkl`), las etiquetas de cluster por cliente (`cluster_labels_k{4,5}.csv`), metadatos JSON, tablas de perfiles y recomendaciones, y cinco figuras. El Notebook 04 consume estas etiquetas para el perfilado final.

## Explicación celda a celda

### Celda 1 (markdown) — Portada: contrato de entradas y salidas

- **Qué hace:** Es la cabecera del notebook. Declara las entradas (`hotel_features_scaled.csv` de 63 551 × 50 features escaladas y `hotel_features.csv` sin escalar, ambas del Notebook 02), las salidas (modelos `kmeans_model_k{4,5}.pkl`, metadatos `clustering_metadata_k{4,5}.json`, etiquetas `cluster_labels_k{4,5}.csv`, figuras `03_*.png` y tablas de perfiles/recomendaciones), los tres algoritmos evaluados (K-means como seleccionado, GMM y HDBSCAN como validación) y las decisiones clave: k=5 fijado según §5.2.3 del TFM, barrido k∈[3..8] como justificación, bootstrap de 50 iteraciones con métrica ARI, y semilla fija `random_seed = 42`.
- **Por qué se hace:** Documentar el "contrato" del notebook (qué entra, qué sale, con qué criterios) hace el trabajo reproducible y trazable respecto al texto del TFM: cada sección del notebook se ancla a un epígrafe de la memoria (§5.2, §5.3, §5.4…).
- **Salida e interpretación:** Es una celda de texto, no produce salida ejecutable.
- **Si te preguntan…:** *¿Por qué entrenas y guardas dos modelos, k=4 y k=5, si ya has decidido k=5?* — "Porque en la memoria comparo ambos: k=4 gana ligeramente en silueta pero k=5 gana en Davies-Bouldin y en el ranking compuesto, y quería que esa comparación fuera reproducible. Persistir los dos modelos permite a cualquiera regenerar exactamente las tablas comparativas del capítulo 5 sin reentrenar nada."

### Celda 2 (markdown) — Introducción a la configuración del entorno

- **Qué hace:** Anuncia lo que hará la siguiente celda de código: carga de dependencias (sklearn para `KMeans`, `GaussianMixture`, métricas y `PCA`; `umap-learn` y `hdbscan` para validación), constantes del notebook (rangos de k, semilla, pesos de selección) y funciones auxiliares de métricas y estabilidad bootstrap.
- **Por qué se hace:** Estructura narrativa: cada bloque de código va precedido de una celda markdown que lo contextualiza, lo que facilita la lectura del tribunal.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Por qué necesitas librerías además de scikit-learn?* — "Scikit-learn cubre K-means, GMM, PCA y todas las métricas internas, pero UMAP y HDBSCAN no están en scikit-learn: vienen en los paquetes `umap-learn` y `hdbscan`. Los uso solo para validar, no para el modelo final, que es K-means puro de sklearn."

### Celda 3 (código) — Imports, constantes, catálogo de actividades y funciones auxiliares

- **Qué hace:** (1) Importa `numpy`, `pandas`, `matplotlib`, `seaborn`, `hdbscan`, `umap`, y de sklearn: `KMeans`, `PCA`, `GaussianMixture` y las métricas `silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score`, `adjusted_rand_score`. (2) Fija constantes: `RANDOM_SEED = 42` (y `np.random.seed(42)` para que el bootstrap sea reproducible), rutas de salida (que crea con `mkdir(parents=True, exist_ok=True)`), `K_RANGE = range(3, 9)`, `K_VALUES = [4, 5]`, `SELECTED_K = 5`, `N_BOOTSTRAP_ITERATIONS = 50` y `N_PCA_COMPONENTS = 30`. (3) Define `ACTIVITY_CATALOG`: 5 actividades reales de Lisboa por cada categoría (CR, NS, GASTRO, OUT). (4) Define tres funciones: `calculate_clustering_metrics` (calcula silueta, Davies-Bouldin y Calinski-Harabasz excluyendo el ruido, etiqueta `-1`, y devuelve valores centinela si hay menos de 2 clusters), `bootstrap_stability` (reentrena el modelo clonado sobre remuestreos con reemplazo y promedia el ARI comparando la etiqueta del MISMO punto en el ajuste base y el bootstrap, usando `np.unique(indices, return_index=True)` para el emparejamiento correcto; el docstring documenta que la implementación anterior comparaba etiquetas de puntos distintos) y `normalize_for_ranking` (normalización min-max a [0,1], invirtiendo el signo cuando "más bajo es mejor").
- **Por qué se hace:** Centralizar constantes evita números mágicos repartidos por el notebook; la semilla fija garantiza reproducibilidad; las funciones auxiliares encapsulan la lógica de evaluación para aplicarla idéntica a los tres algoritmos. La corrección del bootstrap (comparar el mismo punto vía índices out-of-bag) es metodológicamente crucial: sin ella, el ARI medía ruido.
- **Salida e interpretación:** Imprime "Librerías cargadas correctamente", "Pandas version: 2.3.3" y "NumPy version: 2.0.2". Confirma el entorno; nada más.
- **Si te preguntan…:** *¿Cómo funciona exactamente tu validación bootstrap?* — "En cada una de las 50 iteraciones remuestreo los 63 551 clientes con reemplazo, reentreno un clon del K-means sobre esa muestra y comparo, con el ARI, la etiqueta que recibe cada cliente en el modelo base y en el del bootstrap, pero solo para los clientes que aparecen en ambos. Si las particiones coinciden salvo renombrado de etiquetas, el ARI se acerca a 1; eso indica que los clusters no dependen de la muestra concreta."

### Celda 4 (markdown) — Sección 1: anuncio de la carga de features

- **Qué hace:** Introduce la carga de `hotel_features_scaled.csv` (matriz de entrada del clustering), `hotel_features.csv` (sin escalar, para perfilar con valores absolutos) y `features_metadata.json` (pesos del sistema proxy). Avisa de que se separa la columna `ID` y se aíslan los cuatro `score_*`.
- **Por qué se hace:** Deja explícita una decisión clave: se hace clustering sobre datos escalados (para que ninguna feature domine la distancia euclídea) pero se interpreta sobre datos sin escalar (porque "ADR medio 117 €" es legible y "ADR 0,3 desviaciones típicas" no).
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Por qué dos versiones del mismo dataset?* — "La versión escalada con StandardScaler es la que entra al K-means, porque la distancia euclídea exige que todas las variables estén en la misma escala. La versión sin escalar la uso solo para describir los segmentos en unidades reales: euros, noches, días de antelación. Si perfilara con datos escalados, las medias serían z-scores ininterpretables para un gestor hotelero."

### Celda 5 (código) — Carga de datos y preparación de matrices

- **Qué hace:** Con `pd.read_csv` carga las features escaladas (`df_scaled`), las no escaladas (`df_raw`) y el dataset limpio del Notebook 01 (`df_cleaned`, con las columnas originales para los perfiles ricos). Carga `features_metadata.json` con `json.load`. Separa la columna `ID` (identificador de cliente, que no debe entrar al clustering) y construye `X_scaled` y `X_raw` con `.drop('ID', axis=1).values`; guarda `feature_names`. Finalmente extrae `df_scores` con `ID` y los cuatro scores proxy (`score_CR`, `score_NS`, `score_GASTRO`, `score_OUT`).
- **Por qué se hace:** El `ID` es un identificador arbitrario: si entrara como feature, el algoritmo lo trataría como una variable numérica con significado y distorsionaría las distancias. Los scores proxy se aíslan porque son la pieza que conecta los clusters con las preferencias de actividades.
- **Salida e interpretación:** "Features escaladas cargadas: (63551, 51)" y lo mismo para las no escaladas (51 = 50 features + columna ID); "Dataset limpio cargado: (63551, 34)". Tras separar el ID: 63 551 muestras y 50 features, agrupadas en 8 bloques: `RFM`, `Temporal`, `Composition`, `Special_Requests`, `Channel`, `Segment`, `Region`, `Proxy_Scores`. Los tres ficheros tienen exactamente 63 551 filas, señal de que el pipeline es consistente.
- **Si te preguntan…:** *¿Qué contienen esos 8 bloques de features?* — "Son los bloques que diseñé en el Notebook 02: métricas RFM de recencia-frecuencia-monetario, patrones temporales como el lead time, composición del grupo, las solicitudes especiales codificadas one-hot (one-hot encoding), canal de distribución, segmento de mercado, región de origen y los cuatro scores proxy de actividad. En total 50 features por cliente, todas numéricas y escaladas."

### Celda 6 (markdown) — Sección 2: anuncio del análisis exploratorio

- **Qué hace:** Introduce las proyecciones 2D con PCA y UMAP para inspeccionar visualmente la estructura del dataset antes de imponer ningún agrupamiento, y avisa de que la PCA 2D se reutilizará en la sección 9 para pintar los clusters finales.
- **Por qué se hace:** Buenas prácticas: mirar los datos antes de hacer clustering ayuda a anticipar si existe estructura agrupable o si todo es una nube continua.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Qué esperabas ver en estas proyecciones?* — "Quería comprobar si los datos muestran agrupaciones naturales o una masa continua. Con datos de comportamiento de clientes lo normal es no ver clusters nítidamente separados a simple vista, y por eso luego complemento la inspección visual con métricas internas y validación de estabilidad."

### Celda 7 (código) — PCA(30) para clustering, PCA(2) y UMAP para visualización

- **Qué hace:** Tres reducciones de dimensionalidad. (1) `PCA(n_components=30, random_state=42)` sobre `X_scaled` produce `X_pca_30d`, la matriz sobre la que se hará TODO el clustering; se imprime la varianza retenida sumando `explained_variance_ratio_`. La PCA (análisis de componentes principales) es una transformación lineal que busca las direcciones de máxima varianza y permite comprimir 50 dimensiones en 30 perdiendo poca información. (2) `PCA(n_components=2)` para visualización. (3) `umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)`: UMAP es una técnica no lineal que preserva la estructura local de vecindades (con `n_neighbors=15` se fija el tamaño del vecindario considerado y `min_dist=0.1` controla cuánto se compactan los puntos). Después pinta ambas proyecciones lado a lado con `plt.subplots(1, 2)` y guarda la figura en `03_pre_clustering_projection.png` a 300 dpi.
- **Por qué se hace:** Hacer clustering en 30 componentes en vez de 50 features mitiga la "maldición de la dimensionalidad" (en alta dimensión las distancias euclídeas pierden contraste) y elimina ruido y redundancia entre features correlacionadas, manteniendo el 91 % de la información. PCA(2) y UMAP se usan solo para los ojos: dos vistas complementarias, una lineal y otra no lineal.
- **Salida e interpretación:** "PCA(30) completado: 91.11% de varianza retenida" — la cifra que justifica la elección de 30 componentes (§3.4 del TFM). PCA(2): "PC1: 9.69%, PC2: 6.92%, total=16.61%" — es decir, el plano de visualización solo captura el 16,6 % de la varianza, por lo que la vista 2D es orientativa, no concluyente. Aparecen además `RuntimeWarning` de NumPy (divide by zero / overflow in matmul) y un aviso de UMAP de que `n_jobs` se fuerza a 1 al fijar `random_state`: son avisos del entorno, no errores, y no afectan al resultado. Genera la figura comparativa (imagen no incluida en el extracto).
- **Si te preguntan…:** *¿Por qué 30 componentes y no otro número?* — "Porque con 30 componentes retengo el 91,11 % de la varianza de las 50 features originales, según la curva de varianza explicada que analizo en el §3.4 de la memoria. Es el codo razonable entre compresión e información: menos componentes empezaban a perder señal y más apenas añadían varianza. Además reducir dimensión mejora el comportamiento de la distancia euclídea que usa K-means."

### Celda 8 (markdown) — Sección 3: anuncio del barrido de k con K-means

- **Qué hace:** Anuncia el entrenamiento de K-means para k∈[3,8] con `n_init=20` y `max_iter=500`, y el cálculo de cuatro métricas internas por cada k: Silhouette, Davies-Bouldin, Calinski-Harabasz e inertia, que alimentan la tabla de selección §5.2.2 del TFM.
- **Por qué se hace:** El número de clusters k es un hiperparámetro que K-means no aprende: hay que barrerlo y comparar con criterios objetivos.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Por qué el rango 3 a 8?* — "Por debajo de 3 la segmentación es trivial y no aporta valor de negocio, y por encima de 8 los segmentos serían demasiado pequeños para accionarlos comercialmente en un solo hotel. Es el rango habitual en segmentación de clientes y cubre de sobra las soluciones plausibles."

### Celda 9 (código) — Barrido K-means k=3..8 con cuatro métricas y figura de selección

- **Qué hace:** Para cada k de 3 a 8 entrena `KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=500)` sobre `X_pca_30d`. `n_init=20` significa que cada K-means se ejecuta 20 veces con centroides iniciales distintos y se queda con la mejor solución (menor inercia), protegiéndose de mínimos locales; `max_iter=500` da margen de convergencia. Calcula con la función auxiliar el coeficiente de silueta (silhouette: mide para cada punto si está más cerca de su cluster que del vecino; va de −1 a 1, más alto mejor), Davies-Bouldin (ratio de dispersión intra-cluster frente a separación entre clusters; más bajo mejor), Calinski-Harabasz (ratio de varianza entre-clusters frente a intra-cluster; más alto mejor) y la inercia (`kmeans.inertia_`, suma de distancias al cuadrado de cada punto a su centroide). Construye `df_kmeans` y pinta una figura 2×2 con el método del codo (elbow) y las tres métricas, guardada en `03_kmeans_selection.png`.
- **Por qué se hace:** Ninguna métrica interna es perfecta por sí sola; usar cuatro simultáneamente permite buscar consenso en lugar de optimizar una sola cifra. El codo de la inercia es el clásico, pero la inercia siempre decrece con k, así que necesita el apoyo de las otras.
- **Salida e interpretación:** Tabla resumen real: silueta — k=3: 0,165; k=4: 0,184; k=5: 0,181; k=6: 0,108; k=7: 0,133; k=8: 0,143. Davies-Bouldin — k=5: 1,822 (el segundo mejor del rango; el mínimo es k=8 con 1,715). Calinski-Harabasz — decrece de 5009,0 (k=3) a 4311,9 (k=8); k=4: 4920,8 y k=5: 4862,4. Inercia — baja monótonamente de 2 350 861,7 (k=3) a 1 845 045,3 (k=8). Lectura: k=4 y k=5 son los dos candidatos fuertes (siluetas 0,184 y 0,181, casi empatadas), k=5 destaca en Davies-Bouldin, y k=6 es claramente el peor en silueta (0,108). La salida del notebook incluye también muchos `RuntimeWarning` de matmul que no afectan a los resultados.
- **Si te preguntan…:** *Tu silueta máxima es 0,18, que es baja. ¿No significa que no hay clusters?* — "Una silueta de 0,18 es modesta, sí, pero es lo esperable en datos de comportamiento de clientes en 30 dimensiones, donde los segmentos no son islas separadas sino regiones que se tocan. Por eso no me apoyo solo en la silueta: el consenso con Davies-Bouldin y Calinski-Harabasz, y sobre todo la estabilidad bootstrap con ARI de 0,97, demuestran que la partición es real y reproducible aunque las fronteras sean suaves."

### Celda 10 (markdown) — Sección 4: anuncio de la validación con GMM

- **Qué hace:** Introduce la validación cruzada con Gaussian Mixture Models (covarianza completa, `n_init=10`) sobre el mismo rango de k, explicando que las asignaciones probabilísticas y los criterios BIC/AIC sirven para detectar solapamiento (clientes híbridos) y comprobar si la estructura encontrada por K-means es nítida.
- **Por qué se hace:** GMM es la generalización probabilística de K-means: cada cluster es una gaussiana con su propia forma. Si GMM superara claramente a K-means, indicaría clusters elípticos o solapados que K-means no captura bien.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Qué diferencia hay entre K-means y GMM?* — "K-means hace asignación dura: cada cliente pertenece a un único cluster y asume clusters esféricos del mismo tamaño. GMM ajusta una mezcla de gaussianas con covarianza completa y da probabilidades de pertenencia, así que tolera clusters elípticos y solapados. Lo uso como contraste: si la estructura fuera muy solapada, GMM debería ganar con claridad, y no fue el caso."

### Celda 11 (código) — Barrido GMM k=3..8 con BIC/AIC

- **Qué hace:** Para cada k entrena `GaussianMixture(n_components=k, random_state=42, covariance_type='full', n_init=10, max_iter=200)` sobre `X_pca_30d`. `covariance_type='full'` permite a cada gaussiana su propia matriz de covarianza completa (clusters elípticos con cualquier orientación); `n_init=10` reinicia el algoritmo EM 10 veces. Además de las mismas métricas internas, calcula `gmm.bic()` y `gmm.aic()`: BIC y AIC son criterios de información que premian la verosimilitud del modelo y penalizan su complejidad (BIC penaliza más); más bajo es mejor.
- **Por qué se hace:** Triangulación de algoritmos (§5.3.2 del TFM): comprobar con un modelo probabilístico si la elección de k y la calidad de la partición de K-means se sostienen.
- **Salida e interpretación:** Siluetas GMM reales: k=3: 0,201; k=4: 0,129; k=5: 0,146; k=6: 0,104; k=7: 0,086; k=8: 0,089 — todas (salvo k=3) por debajo de las de K-means, y con Davies-Bouldin peores (k=5: 3,325 frente a 1,822 de K-means). El BIC decrece monótonamente desde −1 249 661,4 (k=3) hasta −5 256 929,1 (k=8) sin formar codo, igual que el AIC: el criterio de información no señala un k claro, solo premia añadir componentes. Conclusión: GMM no mejora la partición; K-means con su asignación dura es preferible y más interpretable.
- **Si te preguntan…:** *¿Qué te dijo el BIC sobre el número de clusters?* — "El BIC bajó de forma monótona de k=3 a k=8 sin formar codo, o sea que siempre prefería añadir más gaussianas; eso pasa cuando los datos no son realmente una mezcla de gaussianas separadas. Como además las siluetas de GMM fueron peores que las de K-means en casi todo el rango, concluí que el modelo probabilístico no aportaba estructura adicional y mantuve K-means."

### Celda 12 (markdown) — Sección 5: anuncio de la validación con HDBSCAN

- **Qué hace:** Introduce HDBSCAN como segunda validación: no requiere fijar k a priori y es robusto a valores atípicos (outliers), que marca como ruido con la etiqueta `-1`. Se usa como triangulación: si sugiriera un número de clusters próximo al elegido, reforzaría la decisión.
- **Por qué se hace:** HDBSCAN es un algoritmo de clustering por densidad jerárquico: encuentra regiones densas separadas por zonas vacías. Es el contrapunto perfecto a K-means porque no impone ni el número ni la forma de los clusters.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Por qué incluir un tercer algoritmo?* — "Quería contrastar K-means con un paradigma completamente distinto: densidad en vez de centroides, sin fijar k y con detección de ruido. Si un algoritmo libre de supuestos hubiera encontrado, por ejemplo, dos clusters gigantes, me habría hecho replantear la solución de cinco."

### Celda 13 (código) — HDBSCAN: clustering por densidad

- **Qué hace:** Ajusta `hdbscan.HDBSCAN(min_cluster_size=500, min_samples=50, cluster_selection_epsilon=0.5)` sobre `X_pca_30d`. `min_cluster_size=500` exige que un cluster tenga al menos 500 puntos (≈0,8 % del dataset) para considerarse segmento de negocio; `min_samples=50` controla cuán conservadora es la estimación de densidad (más alto = más puntos declarados ruido); `cluster_selection_epsilon=0.5` fusiona clusters separados por menos de esa distancia. Calcula las métricas excluyendo el ruido.
- **Por qué se hace:** Validar si existe una estructura de densidad "natural" y cuántos grupos sugiere sin que nadie le imponga k.
- **Salida e interpretación:** "Clusters encontrados: 46", "Ruido: 10578 (16.6%)", "Silhouette: 0.254". Interpretación: HDBSCAN fragmenta el dataset en 46 micro-clusters y descarta el 16,6 % de los clientes como ruido; su silueta (0,254, calculada solo sobre los puntos no-ruido) es mayor, pero 46 segmentos son inservibles para gestión hotelera y dejar fuera a uno de cada seis clientes es inaceptable operativamente. Refuerza que los datos tienen estructura granular de densidad, pero que para el objetivo de negocio la partición compacta de K-means es la adecuada.
- **Si te preguntan…:** *HDBSCAN da mejor silueta que tu K-means, ¿por qué no lo usaste?* — "Porque esa silueta de 0,254 está calculada después de expulsar como ruido al 16,6 % de los clientes y repartiendo el resto en 46 micro-clusters. Para un hotel, 46 segmentos no son accionables y no puedo dejar sin segmentar a 10 578 clientes. HDBSCAN me sirvió como verificación de que no había una estructura de densidad simple que K-means estuviera ignorando."

### Celda 14 (markdown) — Sección 6: anuncio de la selección del modelo final

- **Qué hace:** Explica que el TFM fija k=5 por consenso multi-objetivo (Silhouette / Davies-Bouldin / Calinski-Harabasz) y por la mejor estabilidad bootstrap, citando las cifras del texto de la memoria (ARI ≈ 0,934 frente a ARI ≈ 0,0002 con k=4, §5.2.3), y que el notebook entrena los modelos definitivos para los dos k del TFM (k∈{4,5}) para que la comparación sea reproducible.
- **Por qué se hace:** Conecta el notebook con la decisión documentada en la memoria y justifica por qué se persisten dos modelos.
- **Salida e interpretación:** Sin salida (markdown). Ojo para la defensa: las cifras ARI citadas aquí (0,934 y 0,0002) provienen del texto del TFM con la implementación anterior del bootstrap; la ejecución actual del notebook, con la función corregida (ver docstring de la Celda 3), da ARI = 0,972 (k=5) y 0,999 (k=4) en la Celda 17. Conviene llevar esta explicación preparada.
- **Si te preguntan…:** *El markdown dice ARI 0,934 contra 0,0002, pero tu salida dice 0,972 y 0,999. ¿Cuál es la buena?* — "Las cifras del texto venían de la implementación original del bootstrap, que tenía un error de indexación: comparaba etiquetas de puntos distintos. Al corregirla con emparejamiento out-of-bag, ambas soluciones resultan muy estables: 0,999 para k=4 y 0,972 para k=5. La elección de k=5 se sostiene igualmente por el consenso de métricas, donde gana el ranking compuesto, y por su mayor riqueza interpretativa."

### Celda 15 (código) — Ranking compuesto y entrenamiento de los modelos finales (k=4 y k=5)

- **Qué hace:** Imprime los cinco criterios de selección. Después normaliza las tres métricas del barrido K-means a [0,1] con `normalize_for_ranking` (a Davies-Bouldin se le pasa `higher_is_better=False` para invertirlo) y calcula `composite_score` como la media de las tres normalizadas — un ranking compuesto que pondera igual compacidad, separación y ratio de varianzas. Ordena la tabla por ese score. Finalmente reentrena los modelos definitivos `KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=500)` para k=4 y k=5, guardando modelos, etiquetas y métricas en los diccionarios `final_models`, `final_labels`, `final_metrics`.
- **Por qué se hace:** Las tres métricas tienen escalas incomparables (la silueta va de −1 a 1, Calinski-Harabasz vale miles); normalizarlas a [0,1] permite combinarlas en un solo número y formalizar el "consenso multi-métrico" en vez de elegir a ojo.
- **Salida e interpretación:** Ranking real por composite score: k=5: 0,867 (1.º); k=4: 0,755; k=3: 0,583; k=8: 0,487; k=7: 0,460; k=6: 0,231. Es decir, k=5 gana el consenso aunque no sea el mejor en ninguna métrica individual aislada: es el más equilibrado. Los modelos finales reproducen las métricas del barrido (k=4: silueta 0,184, DB 2,139, CH 4920,8; k=5: silueta 0,181, DB 1,822, CH 4862,4) y se anuncia "MODELO PRINCIPAL: K-means con k=5".
- **Si te preguntan…:** *k=4 tiene mejor silueta y mejor Calinski-Harabasz que k=5. ¿Por qué eliges k=5?* — "Porque las diferencias a favor de k=4 son mínimas, 0,184 frente a 0,181 en silueta, mientras que k=5 mejora claramente el Davies-Bouldin, 1,82 frente a 2,14, y por eso gana el score compuesto con 0,867 frente a 0,755. Además, k=5 separa un quinto segmento con sentido de negocio, el de grupos con alto gasto, que con k=4 quedaba diluido."

### Celda 16 (markdown) — Sección 7: anuncio de la validación de estabilidad

- **Qué hace:** Anuncia que para cada k seleccionado se calcula la estabilidad por bootstrap: 50 remuestreos con reemplazo y ARI medio entre las asignaciones del modelo base y las del bootstrap, presentándolo como el indicador clave que justifica la elección de k=5.
- **Por qué se hace:** Las métricas internas miden la geometría de UNA partición; la estabilidad mide algo distinto y complementario: si esa partición se reproduce cuando los datos cambian ligeramente. Un clustering bonito pero inestable no sirve para producción.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Qué es el ARI?* — "El Adjusted Rand Index mide el acuerdo entre dos particiones contando pares de puntos que ambas agrupan igual, corregido por el azar: vale 1 si son idénticas salvo renombrado de etiquetas y 0 si el acuerdo es el esperable por casualidad. Es la métrica estándar para comparar clusterings porque es invariante a permutar los números de cluster."

### Celda 17 (código) — Bootstrap de estabilidad (50 iteraciones, ARI)

- **Qué hace:** Para k=4 y k=5 llama a `bootstrap_stability(X_pca_30d, final_models[k], n_iterations=50)` y clasifica el resultado en niveles cualitativos: EXCELENTE (ARI > 0,8), BUENA (> 0,6), MODERADA (> 0,4) o BAJA (< 0,4).
- **Por qué se hace:** Cuantificar la robustez de cada solución ante perturbaciones del muestreo, que es el criterio nº 4 de la selección multi-objetivo.
- **Salida e interpretación:** Resultados reales: "k=4: ARI medio = 0.999, estabilidad EXCELENTE (ARI > 0.8)" y "k=5: ARI medio = 0.972, estabilidad EXCELENTE (ARI > 0.8)". Ambas soluciones son extremadamente estables: las particiones apenas cambian al remuestrear. Nota de coherencia: estos valores corresponden al bootstrap corregido; el texto del TFM (§5.2.3, citado en las celdas 1 y 14) menciona 0,934 vs 0,0002 de la implementación previa.
- **Si te preguntan…:** *¿Por qué 50 iteraciones y no más?* — "Cincuenta remuestreos sobre 63 551 puntos ya dan una media de ARI muy estable, con ambos valores por encima de 0,97, y cada iteración implica reentrenar un K-means completo con n_init=20, así que el coste computacional crece rápido. Con resultados tan próximos a 1, añadir iteraciones no iba a cambiar la conclusión de estabilidad excelente."

### Celda 18 (markdown) — Sección 8: anuncio de los perfiles de segmentos

- **Qué hace:** Introduce la caracterización de cada cluster: tamaño, scores proxy promedio (CR, NS, GASTRO, OUT) con la categoría dominante, métricas RFM, composición del grupo, patrones temporales y top de solicitudes especiales. Anuncia la tabla `segment_profiles_k{4,5}.csv`.
- **Por qué se hace:** El clustering produce etiquetas anónimas (0,1,2,3,4); el perfilado las convierte en segmentos con significado de negocio, que es el objetivo último del TFM.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Qué es RFM?* — "Es el marco clásico de segmentación de clientes: Recency, cuán reciente fue la última estancia; Frequency, cuántas veces ha venido; y Monetary, cuánto ha gastado. En los perfiles uso la mediana de días desde la última estancia, la media de check-ins y el revenue de alojamiento medio por segmento."

### Celda 19 (código) — Cálculo e impresión de los perfiles por segmento

- **Qué hace:** Para cada k de `K_VALUES` copia `df_raw`, le añade la columna `cluster` con `final_labels[k]` (asignación posicional, segura porque `df_raw` mantiene el orden del Notebook 02) y, para cada cluster, calcula: tamaño y porcentaje, media de los cuatro scores proxy y categoría dominante con `idxmax()`, y —cruzando con `df_cleaned` por `ID` mediante `isin`— métricas RFM (`DaysSinceLastStay` mediana, `BookingsCheckedIn` media, `LodgingRevenue` y `adr` medios), composición por `avg_persons_per_room` (solo ≤1,2; pareja 1,2–2,5; grupo >2,5; % con cuna `SRCrib`), patrones temporales (`AverageLeadTime`, `RoomNights`, tasa de cancelación calculada como canceladas/(check-ins+canceladas) con `fillna(0)`) y el top-3 de solicitudes especiales (media de las columnas `SR*` ordenada descendente). Los prints detallados solo se emiten para k=5 (el seleccionado); para ambos k se construye `segment_profiles_by_k[k]` como DataFrame.
- **Por qué se hace:** Es la traducción de geometría a negocio. Usar los datos sin escalar y los originales limpios permite expresar cada segmento en unidades interpretables.
- **Salida e interpretación:** Perfiles reales (k=5): **Segmento 0** — 8 149 clientes (12,8 %), dominante NS (NS 0,392, GASTRO 0,370), ADR 142,60 €, 62,4 % parejas, lead time 59 días, 2,7 noches. **Segmento 1** — 35 038 (55,1 %), dominante GASTRO (0,531), 99,2 % parejas, ADR 116,97 €, lead time 101 días, 3,2 noches; top SR: KingSizeBed 41,4 %. **Segmento 2** — 12 445 (19,6 %), dominante NS (0,383), 95,3 % viajeros solos, ADR 123,08 €, lead time 58 días, 2,6 noches. **Segmento 3** — 598 (0,9 %), dominante OUT (0,519), 100 % con cuna (SRCrib), 36,8 % grupos, revenue 427,59 €: las familias. **Segmento 4** — 7 321 (11,5 %), dominante NS (0,428) con OUT 0,333, 100 % grupos (>2,5 pers/hab), el de mayor gasto: revenue 540,40 € y ADR 164,47 €, 3,4 noches. La cancellation rate es 0,0 % en todos porque el Notebook 01 excluyó las reservas canceladas.
- **Si te preguntan…:** *Descríbeme los cinco segmentos en una frase cada uno.* — "El segmento 1 es el mayoritario, 55 %, parejas gastronómicas que reservan con 101 días de antelación; el 2 son viajeros solos de escapada corta con perfil de ocio nocturno; el 0 son parejas urbanas de estancia corta y perfil social; el 4 son grupos de alto gasto, con ADR de 164 euros, orientados a vida nocturna y outdoor; y el 3 es un nicho del 0,9 %, familias con cuna y perfil outdoor."

### Celda 20 (markdown) — Sección 9: anuncio de las visualizaciones de segmentos

- **Qué hace:** Anuncia tres visualizaciones: proyección 2D de los clusters (PCA + UMAP), gráficos radar de los scores proxy por segmento y distribución de tamaños; alimentan §5.6 y §6 del TFM.
- **Por qué se hace:** Las visualizaciones comunican la solución al tribunal y al hotelero mejor que cualquier tabla.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Qué aporta el radar frente a una tabla?* — "El radar muestra de un vistazo la 'forma' de preferencias de cada segmento sobre los cuatro ejes CR, NS, GASTRO y OUT, en la misma escala 0–1. Comparando las cinco siluetas se ve inmediatamente, por ejemplo, que el segmento 3 es el único que se estira hacia OUT."

### Celda 21 (código) — Figuras: proyecciones coloreadas, radar y barras de tamaños

- **Qué hace:** Con `labels = final_labels[5]`: (9.1) repinta las proyecciones PCA(2) y UMAP de la Celda 7 coloreando cada punto por su cluster (un `scatter` por cluster con leyenda) y guarda `03_clusters_k5_projection.png`. (9.2) Crea una rejilla 2×3 de ejes polares (`subplot_kw=dict(projection='polar')`) y dibuja un gráfico radar por segmento con sus cuatro scores medios (cerrando el polígono al repetir el primer valor), con `ax.set_ylim(0, 1)` para que los cinco radares sean comparables; apaga el sexto eje sobrante y guarda `03_profiles_radar_k5.png`. (9.3) Gráfico de barras de tamaños con `pd.Series(labels).value_counts().sort_index()`, anotando encima de cada barra el número y porcentaje; guarda `03_distribution_k5.png`.
- **Por qué se hace:** Reutilizar exactamente las mismas proyecciones de la sección 2 permite comparar "antes/después" del clustering; fijar la escala de los radares evita comparaciones engañosas; las barras hacen visible el desbalanceo de tamaños (un segmento del 55 % frente a uno del 0,9 %).
- **Salida e interpretación:** Tres líneas "Figura guardada" con las rutas `../reports/figs/03_clusters_k5_projection.png`, `03_profiles_radar_k5.png` y `03_distribution_k5.png`, y las tres figuras generadas (imágenes no incluidas en el extracto; sobre su contenido solo cabe afirmar lo que el código pinta: proyecciones coloreadas por cluster, cinco radares con tamaño y porcentaje en el título, y barras con recuentos anotados).
- **Si te preguntan…:** *¿Los clusters se ven separados en la proyección 2D?* — "Hay que recordar que PC1 y PC2 solo capturan el 16,6 % de la varianza, así que en ese plano los clusters pueden aparecer parcialmente solapados aunque en las 30 dimensiones reales estén bien definidos. Por eso acompaño la vista PCA con la UMAP, que preserva estructura local no lineal, y sobre todo con las métricas y la estabilidad, que se calculan en el espacio completo."

### Celda 22 (markdown) — Sección 10: anuncio de las recomendaciones por segmento

- **Qué hace:** Anuncia el mapeo de la categoría dominante de cada cluster a un catálogo curado de actividades de Lisboa (cultura, ocio nocturno, gastronomía, outdoor) y la tabla resultante `segment_recommendations_k{4,5}.csv` para uso operativo.
- **Por qué se hace:** Cierra el círculo del TFM: de comportamiento de reserva → segmento → preferencia inferida → actividad concreta recomendable.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿De dónde sale el catálogo de actividades?* — "Es un catálogo curado manualmente de cinco actividades reales de Lisboa por categoría, definido como constante al inicio del notebook: por ejemplo el Monasterio de los Jerónimos para cultura o el fado en Alfama para ocio nocturno. Es ilustrativo del uso operativo: un hotel lo sustituiría por su propio inventario de partners."

### Celda 23 (código) — Generación de recomendaciones top-3 por segmento

- **Qué hace:** Para cada k y cada segmento toma los cuatro scores medios del perfil, los ordena descendentemente con `sorted(..., reverse=True)[:3]` y construye el top-3 de categorías; para k=5 imprime cada categoría con su score y las 2 primeras actividades del `ACTIVITY_CATALOG` correspondiente. Guarda todo en `recommendations_by_k[k]` con columnas `top{1,2,3}_category` y `top{1,2,3}_score`.
- **Por qué se hace:** Recomendar solo la categoría dominante sería pobre: el top-3 con scores conserva el matiz de los segmentos híbridos (p. ej. un segmento NS con GASTRO casi empatado) y deja la decisión final graduada para el negocio.
- **Salida e interpretación:** Top-3 reales (k=5): Segmento 0 → NS (0,392), GASTRO (0,370), CR (0,198). Segmento 1 → GASTRO (0,531), NS (0,317), CR (0,316). Segmento 2 → NS (0,383), GASTRO (0,228), CR (0,107). Segmento 3 → OUT (0,519), GASTRO (0,436), NS (0,237). Segmento 4 → NS (0,428), OUT (0,333), GASTRO (0,311). Cada categoría se ilustra con 2 actividades (p. ej. "Pub crawl en Bairro Alto" y "Fado live en Alfama" para NS; "Playa de Cascais" y "Hiking en Sintra-Cascais" para OUT).
- **Si te preguntan…:** *En el segmento 1, NS y CR están casi empatados (0,317 vs 0,316). ¿Tiene sentido distinguirlos?* — "Esa diferencia es despreciable y lo reconozco: para ese segmento lo robusto es la primera posición, GASTRO con 0,531, que destaca claramente. Por eso guardo los scores junto a las categorías en la tabla, para que el negocio vea cuándo un ranking es nítido y cuándo hay empate práctico entre la segunda y la tercera opción."

### Celda 24 (markdown) — Sección 11: anuncio de la persistencia de resultados

- **Qué hace:** Anuncia el guardado de los modelos entrenados (`kmeans_model_k{4,5}.pkl`), las asignaciones (`cluster_labels_k{4,5}.csv`), los perfiles, las recomendaciones y los metadatos por cada k en `models/clustering_metadata_k{4,5}.json`.
- **Por qué se hace:** Sin persistencia el trabajo no es un pipeline: el Notebook 04 y la propia memoria dependen de estos artefactos.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Por qué guardas el modelo y no solo las etiquetas?* — "Las etiquetas cubren el análisis histórico, pero el modelo serializado permite asignar segmento a un cliente nuevo en producción aplicándole el mismo pipeline y el `predict` del K-means guardado. Además, junto al pickle guardo un JSON de metadatos con la semilla, las métricas y los tamaños, para que el modelo sea auditable."

### Celda 25 (código) — Persistencia: CSVs, JSON de metadatos y modelos pickle

- **Qué hace:** Para cada k∈{4,5}: (1) guarda `cluster_labels_k{k}.csv` con dos columnas, `ID` y `cluster`, vía `pd.DataFrame(...).to_csv(index=False)`; (2) guarda los perfiles en `segment_profiles_k{k}.csv` y las recomendaciones en `segment_recommendations_k{k}.csv` en `reports/tables/`; (3) construye un diccionario de metadatos con `timestamp` (vía `datetime.now().isoformat()`), algoritmo, k, semilla, componentes PCA y varianza retenida, nº de muestras y features, las cuatro métricas (incluida `stability_ari`), los tamaños de segmento y los perfiles/recomendaciones como registros, y lo vuelca con `json.dump(..., indent=2, ensure_ascii=False)`; (4) serializa el modelo con `pickle.dump` en `kmeans_model_k{k}.pkl`.
- **Por qué se hace:** Trazabilidad completa por cada k: cualquier resultado de la memoria puede rastrearse hasta un fichero con timestamp, semilla y métricas; `ensure_ascii=False` conserva los acentos del texto en el JSON.
- **Salida e interpretación:** Imprime, para k=4 y k=5, los cinco ficheros generados: `cluster_labels_k{k}.csv`, `segment_profiles_k{k}.csv`, `segment_recommendations_k{k}.csv`, `clustering_metadata_k{k}.json` y `kmeans_model_k{k}.pkl`. Diez artefactos en total.
- **Si te preguntan…:** *¿Qué contiene el JSON de metadatos?* — "Es la ficha técnica del modelo: timestamp de entrenamiento, algoritmo y k, semilla 42, los 30 componentes PCA con su 91 % de varianza, las métricas finales incluida la estabilidad ARI, el tamaño de cada segmento y los perfiles y recomendaciones completos. Con ese fichero cualquier persona puede verificar los números de la memoria sin ejecutar el notebook."

### Celda 26 (markdown) — Sección 12: anuncio del resumen ejecutivo

- **Qué hace:** Introduce la recapitulación final: modelo seleccionado, métricas, segmentos identificados con su perfil dominante y referencia a los outputs que sirven de entrada al Notebook 04 (cluster profiling).
- **Por qué se hace:** Cerrar cada notebook con un resumen autocontenido permite leer el pipeline "en diagonal" y verificar el estado antes de pasar al siguiente paso.
- **Salida e interpretación:** Sin salida (markdown).
- **Si te preguntan…:** *¿Qué hace exactamente el Notebook 04 con estas salidas?* — "Toma las etiquetas de cluster y el dataset limpio y hace el perfilado exhaustivo: análisis RFM ampliado, distribución geográfica y de canales por segmento, un t-SNE 2D y los heatmaps de perfiles y solicitudes especiales que van al capítulo de resultados."

### Celda 27 (código) — Resumen ejecutivo impreso

- **Qué hace:** Imprime un bloque formateado con: el modelo principal (K-means, k=5) y sus métricas tomadas de `final_metrics` y `stability_ari_by_k`; la comparación con el otro k entrenado (k=4); la lista de segmentos con tamaño, porcentaje y perfil dominante iterando `segment_profiles_by_k[5]`; los outputs generados; las cinco figuras; y el siguiente paso (ejecutar el Notebook 04).
- **Por qué se hace:** Verificación final de un vistazo: si alguna cifra no cuadrara con lo esperado, se detectaría aquí antes de continuar el pipeline.
- **Salida e interpretación:** Cifras reales del modelo principal (k=5): Silhouette 0,181; Davies-Bouldin 1,822; Calinski-Harabasz 4862,4; Estabilidad (ARI) 0,972. Comparación k=4: Silhouette 0,184; Davies-Bouldin 2,139; Calinski-Harabasz 4920,8; ARI 0,999. Segmentos: Cluster 0: 8 149 (12,8 %) NS; Cluster 1: 35 038 (55,1 %) GASTRO; Cluster 2: 12 445 (19,6 %) NS; Cluster 3: 598 (0,9 %) OUT; Cluster 4: 7 321 (11,5 %) NS. Termina con "NOTEBOOK 03 - CLUSTERING COMPLETADO".
- **Si te preguntan…:** *Tres de tus cinco segmentos tienen el mismo perfil dominante, NS. ¿No es una segmentación pobre?* — "La categoría dominante es solo un resumen de una etiqueta: los tres segmentos NS son muy distintos en composición y valor — el 0 son parejas de estancia corta, el 2 son viajeros solos y el 4 son grupos con el ADR más alto del hotel, 164 euros. Precisamente por eso el perfilado completo del Notebook 04 usa todas las dimensiones, no solo la actividad dominante."

## Cifras clave para memorizar

| Cifra | Qué significa | Dónde sale |
|---|---|---|
| 63 551 × 50 | Clientes × features escaladas que entran al clustering | Celda 5 |
| 8 | Bloques de features (RFM, Temporal, Composition, Special_Requests, Channel, Segment, Region, Proxy_Scores) | Celda 5 |
| 30 / 91,11 % | Componentes PCA para clustering / varianza retenida | Celda 7 |
| 16,61 % | Varianza que captura el plano PCA 2D (PC1 9,69 % + PC2 6,92 %): la vista 2D es orientativa | Celda 7 |
| k∈[3,8], n_init=20, max_iter=500 | Barrido de K-means y sus hiperparámetros | Celdas 9 y 15 |
| 0,181 / 1,822 / 4862,4 | Silhouette / Davies-Bouldin / Calinski-Harabasz del modelo final k=5 | Celdas 9, 15 y 27 |
| 0,184 / 2,139 / 4920,8 | Las mismas métricas para k=4 (silueta ligeramente mejor, DB peor) | Celdas 9, 15 y 27 |
| 0,867 vs 0,755 | Composite score (media de las 3 métricas normalizadas): k=5 gana a k=4 | Celda 15 |
| 0,201 (k=3) | Mejor silueta del GMM; con k=5 cae a 0,146 con DB 3,325 — GMM no mejora a K-means | Celda 11 |
| BIC −1 249 661 → −5 256 929 | El BIC del GMM decrece monótonamente de k=3 a k=8: sin codo, no señala k | Celda 11 |
| 46 / 16,6 % / 0,254 | HDBSCAN: clusters encontrados / ruido (10 578 clientes) / silueta sin ruido — no accionable | Celda 13 |
| 50 iteraciones | Remuestreos bootstrap para la estabilidad | Celdas 3 y 17 |
| ARI 0,972 (k=5) y 0,999 (k=4) | Estabilidad bootstrap EXCELENTE (>0,8) con la implementación corregida | Celda 17 |
| 0,934 vs 0,0002 | Valores ARI citados en el texto del TFM (§5.2.3, implementación previa del bootstrap) | Celda 14 (markdown); la Celda 1 solo cita el 0,934 |
| 55,1 % (35 038) | Segmento 1, el mayoritario: parejas (99,2 %) GASTRO (score 0,531), lead time 101 días | Celdas 19 y 27 |
| 19,6 % (12 445) | Segmento 2: viajeros solos (95,3 %), perfil NS | Celdas 19 y 27 |
| 12,8 % (8 149) | Segmento 0: parejas de estancia corta (2,7 noches), perfil NS/GASTRO | Celdas 19 y 27 |
| 11,5 % (7 321) | Segmento 4: 100 % grupos, mayor gasto (ADR 164,47 €, revenue 540,40 €), perfil NS/OUT | Celdas 19 y 27 |
| 0,9 % (598) | Segmento 3: familias, 100 % con cuna (SRCrib), perfil OUT (score 0,519) | Celdas 19 y 27 |
| 42 | Semilla aleatoria fija de todo el pipeline | Celda 3 |

## Resumen en 60 segundos

"Este notebook construye la segmentación. Parto de 63 551 clientes con 50 features escaladas del Notebook 02 y las reduzco con PCA a 30 componentes, reteniendo el 91 % de la varianza. Sobre ese espacio hago un barrido de K-means de k igual 3 a 8 con cuatro métricas internas: k=4 y k=5 quedan casi empatados en silueta, en torno a 0,18, pero k=5 gana en Davies-Bouldin y encabeza el ranking compuesto con 0,867. Valido con dos algoritmos alternativos: GMM no mejora —su BIC decrece sin codo y sus siluetas son peores— y HDBSCAN fragmenta en 46 micro-clusters con un 16,6 % de ruido, inservible para negocio. La estabilidad bootstrap con 50 remuestreos confirma ARI por encima de 0,97: excelente. Los cinco segmentos resultantes van desde las parejas gastronómicas, que son el 55 %, hasta un nicho familiar del 0,9 % con perfil outdoor, y cada uno recibe un top-3 de actividades de Lisboa. Todo se persiste para el Notebook 04."
