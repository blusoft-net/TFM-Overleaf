# Guía de defensa — Notebook 04: Perfilado final de los clusters

## Propósito del notebook

Este notebook es el último de los cuatro del pipeline y se dedica al **perfilado** (profiling) de los 5 segmentos de clientes obtenidos en el notebook 03: es decir, ya no agrupa nada nuevo, sino que **describe y caracteriza** los grupos ya encontrados. Recibe como entrada `hotel_features.csv` (las 50 variables construidas en el notebook 02), `cluster_labels_k5.csv` (la etiqueta de cluster de cada cliente, salida del notebook 03) y `segment_profiles_k5.csv` (perfil sintético del 03). Como salida produce tres tablas CSV (peticiones especiales, geografía y canales por cluster) y tres figuras PNG (heatmap de peticiones especiales, heatmap normalizado de perfiles y proyección t-SNE 2D), todas en `reports/`, que alimentan directamente el capítulo 5 (Resultados) del TFM. Su papel en el pipeline es traducir las etiquetas numéricas del clustering en **perfiles de negocio interpretables**: quién es cada segmento, de dónde viene, por qué canal reserva, qué pide y qué actividades (cultura, vida nocturna, gastronomía, aire libre) prefiere según los proxy scores.

## Explicación celda a celda

### Celda 1 (markdown) — Portada y contrato de entradas/salidas

- **Qué hace:** Es la celda de cabecera del notebook. Declara el objetivo ("caracterización exhaustiva de los 5 segmentos identificados en el notebook 03"), enumera las tres **entradas** (`hotel_features.csv` con 50 features, `cluster_labels_k5.csv` y `segment_profiles_k5.csv`), las seis **salidas canónicas** (3 tablas CSV y 3 figuras PNG en `reports/`), y resume el pipeline interno en 5 pasos, mapeados a las secciones §5.5, §5.6 y §5.7 de la memoria. También avisa de que la semilla aleatoria está fijada en `42`.
- **Por qué se hace:** Documentar el "contrato" del notebook (qué entra, qué sale, qué sección del TFM cubre) hace el trabajo reproducible y trazable: cualquier revisor sabe qué archivos debe encontrar antes y después de ejecutarlo.
- **Salida e interpretación:** Es markdown, no produce salida ejecutable.
- **Si te preguntan…** *"¿Por qué separas el perfilado del clustering en otro notebook?"* — "Porque son responsabilidades distintas: el notebook 03 decide cuántos grupos hay y asigna etiquetas, y el 04 solo interpreta esos grupos. Así, si cambiara el algoritmo de clustering, el perfilado se reutilizaría sin tocar nada, y cada notebook alimenta una sección concreta de la memoria."

### Celda 2 (markdown) — Título de sección: Setup

- **Qué hace:** Encabezado "## 1. Setup" que abre la sección de configuración.
- **Por qué se hace:** Organiza el notebook en secciones numeradas, igual que los otros tres notebooks del proyecto, para facilitar la navegación.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…** *"¿Qué estructura siguen tus notebooks?"* — "Todos siguen el mismo patrón: setup, carga de datos, análisis por bloques y resumen final. Esa homogeneidad hace que el tribunal o cualquier lector pueda orientarse rápido en los cuatro notebooks."

### Celda 3 (código) — Imports, semilla y rutas de trabajo

- **Qué hace:** Importa las librerías (`numpy`, `pandas`, `matplotlib`, `seaborn`, y `TSNE` de `sklearn.manifold`). Fija `RANDOM_SEED = 42` y lo aplica con `np.random.seed(42)` para que cualquier operación aleatoria sea reproducible. Configura el estilo gráfico (`seaborn-v0_8-whitegrid`, paleta `husl`). Resuelve `BASE_DIR` con `Path.cwd()` y, si el directorio actual empieza por "notebook", sube un nivel al raíz del proyecto — así el notebook funciona se ejecute desde donde se ejecute. Crea (si no existen) las carpetas de salida con `mkdir(parents=True, exist_ok=True)` y define las rutas a los tres ficheros de entrada. Por último fija tres constantes para el t-SNE: `TSNE_SAMPLE_SIZE = 10_000` (submuestra), `TSNE_PERPLEXITY = 30` y `TSNE_MAX_ITER = 1000`.
- **Por qué se hace:** Centralizar configuración y rutas en una sola celda evita "números mágicos" repartidos por el código; la semilla fija garantiza que la submuestra del t-SNE y su resultado sean idénticos en cada ejecución; y declarar los hiperparámetros del t-SNE arriba los hace explícitos y defendibles.
- **Salida e interpretación:** Imprime `Configuración lista`, confirmando que rutas y constantes se han definido sin errores.
- **Si te preguntan…** *"¿Por qué fijas la semilla en 42 y qué afecta aquí?"* — "La semilla garantiza reproducibilidad: en este notebook afecta a la submuestra aleatoria de 10.000 clientes para el t-SNE y al propio t-SNE, que es estocástico. Con la misma semilla, la figura que aparece en la memoria es exactamente la misma que genera cualquiera que ejecute el notebook. El 42 es una convención, no tiene significado estadístico."

### Celda 4 (markdown) — Título de sección: Carga de datos

- **Qué hace:** Encabezado "## 2. Carga de datos".
- **Por qué se hace:** Marca el inicio del bloque de lectura y verificación de las entradas.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…** *"¿Qué datos carga este notebook?"* — "Tres ficheros: la matriz de 50 features por cliente del notebook 02, las etiquetas de cluster con k=5 del notebook 03, y la tabla de perfiles sintéticos. Es decir, este notebook no toca el dataset crudo: trabaja solo sobre salidas ya validadas del pipeline."

### Celda 5 (código) — Carga y cruce de features con etiquetas

- **Qué hace:** Lee los tres CSV con `pd.read_csv` (función que carga un fichero de texto separado por comas en un DataFrame de pandas). La línea clave es `df = df_features.merge(df_labels, on='ID', how='inner')`: un **join interno** (inner join) por la columna `ID`, que añade a cada cliente su etiqueta de cluster y descarta cualquier fila que no exista en ambos ficheros. Luego cuenta los clusters distintos con `nunique()` e imprime tamaños de verificación.
- **Por qué se hace:** El `merge` con `how='inner'` es una verificación implícita de integridad: si features y etiquetas no casaran (por ejemplo, si los notebooks se hubieran ejecutado sobre versiones distintas de los datos), el número de filas bajaría y se detectaría al instante.
- **Salida e interpretación:** `Clientes: 63,551`, `Features: 50`, `Clusters: 5`. Los 63.551 clientes coinciden exactamente con la salida de la limpieza del notebook 01 (de 83.590 filas originales), lo que confirma que no se ha perdido ningún registro en el cruce; las 50 features son las del notebook 02 (el `- 1` en `df_features.shape[1] - 1` descuenta la columna `ID`); y los 5 clusters confirman que se cargaron las etiquetas de k=5.
- **Si te preguntan…** *"¿Cómo sabes que las etiquetas corresponden a estos clientes y no a otra versión de los datos?"* — "Porque hago un inner join por ID y compruebo el recuento: salen 63.551 clientes, exactamente los mismos que produjo la limpieza del notebook 01. Si hubiera el más mínimo desajuste entre versiones, el inner join descartaría filas y ese número cambiaría, así que actúa como control de integridad."

### Celda 6 (markdown) — Título de sección: Special Requests por cluster

- **Qué hace:** Encabezado "## 3. Special Requests por cluster". Anticipa que se construirá un heatmap de **prevalencia** (porcentaje de clientes del cluster que hace cada petición especial), filtrando las peticiones cuya prevalencia máxima supere el 1% en algún cluster. Corresponde a la sección §5.5 del TFM.
- **Por qué se hace:** Las peticiones especiales (special requests, SR) son señales directas de las necesidades del huésped (cama king, habitación tranquila, cuna…), y por eso son una de las fuentes principales para inferir preferencias.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…** *"¿Qué entiendes por prevalencia aquí?"* — "Es la proporción de clientes de un cluster que tiene activada esa petición especial. Como las SR son variables binarias 0/1, la media por grupo es directamente esa proporción, y multiplicada por 100 se lee como porcentaje."

### Celda 7 (código) — Tabla de prevalencia de SR y top 5 por cluster

- **Qué hace:** Selecciona por prefijo las columnas que empiezan por `SR` (las peticiones especiales codificadas como variables binarias, tipo one-hot). Calcula `df.groupby('cluster')[sr_columns].mean()`: agrupa por cluster y promedia cada SR — como son binarias, la media es la **prevalencia** (proporción de clientes con esa petición). Redondea a 3 decimales, imprime el top 5 de cada cluster con `sort_values(ascending=False).head(5)` y guarda la tabla completa en `reports/tables/04_special_requests_by_cluster.csv`.
- **Por qué se hace:** En lugar de mirar 13 columnas a la vez, el "top 5" resume qué pide cada segmento y permite contrastar perfiles. Guardar el CSV deja la tabla canónica disponible para la memoria.
- **Salida e interpretación:** Detecta **13 special requests**. Lecturas clave: en el **Cluster 3**, `SRCrib` (cuna) aparece en el **100,0%** de los clientes — es la firma inequívoca del segmento de familias con niños; en el **Cluster 1**, `SRKingSizeBed` llega al **41,4%** y `SRQuietRoom` al 10,8% (perfil de parejas); el **Cluster 0** tiene prevalencias bajas en general (su máximo es SRKingSizeBed con 17,9%); el **Cluster 2** destaca SRKingSizeBed 24,9% con muy poco SRTwinBed (3,3%), coherente con viajeros en solitario; y el **Cluster 4** combina SRKingSizeBed 37,8% y SRTwinBed 15,7%.
- **Si te preguntan…** *"¿Por qué la media de una columna SR te da un porcentaje?"* — "Porque cada SR es una variable binaria: vale 1 si el cliente hizo esa petición y 0 si no. La media aritmética de unos y ceros es exactamente la fracción de unos, o sea la proporción de clientes del cluster con esa petición. Por ejemplo, el 0.414 de SRKingSizeBed en el cluster 1 significa que el 41,4% de esas parejas pidió cama king."

### Celda 8 (código) — Heatmap de Special Requests (figura)

- **Qué hace:** Transpone la tabla de prevalencias y la pasa a porcentaje (`sr_by_cluster.T * 100`). Después aplica un filtro: `sr_mask = sr_heatmap_data.max(axis=1) > 1` se queda solo con las SR cuya prevalencia máxima en algún cluster supera el 1%, eliminando del gráfico las peticiones residuales que solo añadirían ruido visual. Dibuja el mapa de calor con `sns.heatmap` (`annot=True` escribe el valor en cada celda, `fmt='.1f'` con un decimal, paleta `YlOrRd` de amarillo a rojo) y guarda la figura a 300 dpi (calidad de imprenta) como `04_special_requests_heatmap.png`, cerrándola con `plt.close(fig)` para no acumular figuras en memoria.
- **Por qué se hace:** El heatmap permite ver de un vistazo la "firma" de peticiones de cada segmento; el umbral del 1% es una decisión de legibilidad (no se descartan datos del CSV, solo del gráfico).
- **Salida e interpretación:** Imprime `Figura guardada: 04_special_requests_heatmap.png`. La figura en sí no se muestra en el notebook (se guarda a disco); lo que se puede afirmar es que contiene las SR filtradas por el umbral del 1% con sus prevalencias anotadas en porcentaje por cluster.
- **Si te preguntan…** *"¿Por qué filtras las special requests con prevalencia máxima inferior al 1%?"* — "Es un filtro puramente de visualización: con 13 peticiones, las que nunca superan el 1% en ningún cluster no discriminan nada y solo añaden filas casi vacías al gráfico. La tabla completa con las 13 se guarda igualmente en el CSV, así que no se pierde información, solo se gana legibilidad."

### Celda 9 (markdown) — Título de sección: Geografía y canal

- **Qué hace:** Encabezado "## 4. Distribución geográfica y de canal". Anuncia que se calculará la composición de cada cluster por región de origen y por canal de distribución (TFM §5.6), y aclara que las tablas se guardan como proporciones en `[0, 1]` aunque se impriman como porcentajes.
- **Por qué se hace:** El origen geográfico y el canal de reserva son dimensiones accionables para marketing: permiten decidir en qué mercados y por qué vía dirigirse a cada segmento.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…** *"¿Por qué guardas proporciones y no porcentajes en los CSV?"* — "Por convención y para evitar ambigüedad: la proporción en cero-uno es la representación cruda; el porcentaje es solo formato de presentación. Quien consuma el CSV puede multiplicar por cien sin dudar de si ya estaba multiplicado."

### Celda 10 (código) — Distribución geográfica por cluster

- **Qué hace:** Selecciona las columnas con prefijo `region_` (variables one-hot de región de origen, creadas en el notebook 02) y calcula su media por cluster con `groupby('cluster').mean()` — de nuevo, media de binarias = proporción. Imprime la tabla en porcentaje, la guarda como `04_geography_by_cluster.csv` y lista el top 3 de regiones de cada cluster, limpiando el prefijo con `region.replace('region_', '')` para una lectura más cómoda.
- **Por qué se hace:** Conocer la mezcla de nacionalidades de cada segmento permite a la dirección del hotel adaptar idioma, mercados emisores y campañas por cluster.
- **Salida e interpretación:** Hay 9 regiones. **Southern_Europe es la región líder en los clusters 0 (34,6%), 2 (35,0%), 3 (32,3%) y 4 (24,6%)**, mientras que el **Cluster 1 es el único liderado por Western_Europe (24,5%)**, seguido de Southern_Europe (19,4%) y Central_Europe (18,9%). En general la geografía discrimina menos que el canal o la composición: todos los clusters son mayoritariamente europeos, con `region_Other` entre el 10,0% y el 14,6%.
- **Si te preguntan…** *"¿La geografía separa bien tus clusters?"* — "No es la variable más discriminante: el sur y el oeste de Europa dominan en todos los segmentos, como cabe esperar en un hotel de Lisboa. Aun así hay matices útiles: el cluster 1, el de parejas, es el único donde Europa Occidental supera a la del Sur, con un 24,5% frente a un 19,4%. La separación fuerte la dan el canal y la composición del grupo, no el origen."

### Celda 11 (código) — Distribución de canales por cluster

- **Qué hace:** Mismo patrón que la celda anterior pero con las columnas `channel_` (canal de distribución de la reserva, one-hot): media por cluster, impresión en porcentaje y guardado en `04_channels_by_cluster.csv`. Los cuatro canales son `Corporate`, `Direct`, `Electronic Distribution` y `Travel Agent/Operator`.
- **Por qué se hace:** El canal de reserva resulta ser uno de los ejes que más separa los segmentos, así que es clave para el perfilado y para la estrategia comercial (a quién se llega por agencia, a quién directamente).
- **Salida e interpretación:** Los resultados son extremadamente nítidos: el **Cluster 0 reserva casi todo en directo (Direct 99,8%)**; el **Cluster 1 casi todo por agencia/turoperador (Travel Agent/Operator 99,7%)**; el **Cluster 4 también por agencia (97,8%)**; el **Cluster 2 mezcla agencia (78,2%) con corporativo (17,4%)** — coherente con viajeros de negocio en solitario; y el **Cluster 3 combina agencia (68,6%) con directo (30,4%)**. Esta casi-pureza de canal indica que el k-means ha usado el canal como variable muy discriminante.
- **Si te preguntan…** *"¿No te preocupa que los clusters estén casi definidos por el canal (99,8% directo, 99,7% agencia)?"* — "Es cierto que el canal es de las variables que más separan, pero no es lo único: los clusters 1 y 4 comparten canal de agencia al 99,7% y 97,8% y aun así son segmentos opuestos, uno de parejas al 99,2% y otro de grupos al 100%. Es decir, el clustering combina canal con composición del viaje y comportamiento; el canal solo no explicaría la partición."

### Celda 12 (markdown) — Título de sección: Visualizaciones avanzadas

- **Qué hace:** Encabezado "## 5. Visualizaciones avanzadas". Anuncia las dos vistas complementarias del espacio de clusters (TFM §5.7): un **t-SNE 2D** sobre todas las features numéricas (con submuestra de 10.000 clientes por coste computacional) y un **heatmap normalizado** de un subconjunto de features discriminantes (proxy scores, composición y SR clave) en escala z-score por columna.
- **Por qué se hace:** Son dos perspectivas que se complementan: el t-SNE muestra si los grupos están separados en el espacio de features, y el heatmap z-score muestra *en qué* se diferencian.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…** *"¿Qué aporta cada visualización?"* — "El t-SNE responde a '¿se ven los clusters como grupos separados?' proyectando las 50 dimensiones a 2. El heatmap normalizado responde a '¿qué variable hace distinto a cada cluster?', porque expresa cada feature en desviaciones estándar respecto a la media de los cinco clusters. Una valida la separación, la otra la explica."

### Celda 13 (código) — Proyección t-SNE 2D de los clusters

- **Qué hace:** Primero construye la lista de features numéricas excluyendo `ID` y `cluster` (que no son atributos del cliente). Como hay 63.551 filas y t-SNE escala mal (su coste crece de forma aproximadamente cuadrática con el número de puntos), toma una **submuestra aleatoria de 10.000 clientes** con `df.sample(n=10000, random_state=42)`. Rellena posibles nulos con `fillna(0)` y ajusta `TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)`. El **t-SNE** (t-distributed Stochastic Neighbor Embedding) es una técnica no lineal de reducción de dimensionalidad que proyecta datos de alta dimensión a 2D preservando las vecindades locales: puntos parecidos quedan cerca. La `perplexity=30` controla, intuitivamente, cuántos vecinos "efectivos" considera cada punto (30 es el valor estándar recomendado). Finalmente pinta un scatter coloreado por etiqueta de cluster (`cmap='tab10'`, `alpha=0.6` para ver densidades superpuestas) y guarda `04_tsne_2d_clusters.png` a 300 dpi.
- **Por qué se hace:** Es la comprobación visual de que los 5 clusters obtenidos en un espacio de 50 dimensiones forman regiones reconocibles; la submuestra de 10.000 mantiene la representatividad (≈16% de los datos) con un tiempo de cómputo razonable, y la semilla fija hace la figura reproducible.
- **Salida e interpretación:** Imprime `Submuestra de 10,000 para t-SNE (de 63,551)` y, tras el cómputo, `Figura guardada: 04_tsne_2d_clusters.png`. Entre medias aparecen varios `RuntimeWarning` de `sklearn/utils/extmath.py` ("divide by zero / overflow / invalid value encountered in matmul"): son avisos numéricos internos de las rutinas de álgebra lineal aleatorizada que usa scikit-learn en la fase inicial del t-SNE; **no detienen la ejecución** y la figura se genera y guarda correctamente. La figura en sí no se muestra en el notebook (es una imagen guardada a disco), así que lo afirmable es que se generó con esos parámetros.
- **Si te preguntan…** *"¿Esos RuntimeWarning invalidan el resultado? ¿Y por qué solo 10.000 puntos?"* — "Los warnings vienen de operaciones matriciales internas de scikit-learn en la inicialización del t-SNE; son avisos de precisión numérica, no errores: la ejecución termina y la proyección se genera. En cuanto a la submuestra, t-SNE tiene un coste que crece muy rápido con el número de puntos, así que proyectar los 63.551 clientes sería carísimo; 10.000 puntos muestreados al azar con semilla fija bastan para ver la estructura de los clusters y la figura es reproducible."

### Celda 14 (código) — Heatmap normalizado de perfiles de cluster

- **Qué hace:** Selecciona tres bloques de features especialmente interpretables: los `score_` (los 4 proxy scores de actividad), las de composición del viaje (`is_solo`, `is_couple`, `is_group`, `has_children` — comprobando con `if c in df.columns` que existen, para robustez) y 5 SR clave (`SRQuietRoom`, `SRKingSizeBed`, `SRTwinBed`, `SRCrib`, `SRHighFloor`). Calcula la media de cada feature por cluster y luego la **normaliza en z-score por columna**: `(x - x.mean()) / x.std()` con `apply(..., axis=0)`, es decir, a cada feature se le resta su media entre los 5 clusters y se divide por su desviación estándar. Así, cada celda del heatmap dice "cuántas desviaciones estándar está este cluster por encima o por debajo de la media de los clusters en esta feature". Dibuja el heatmap transpuesto con paleta divergente `RdBu_r` centrada en 0 (`center=0`: rojo = por encima de la media, azul = por debajo) y lo guarda como `04_cluster_profiles_heatmap.png`.
- **Por qué se hace:** Sin normalizar, las features con valores grandes dominarían el color y las binarias serían invisibles. El z-score pone todas las features en la misma escala relativa y convierte el heatmap en una "huella dactilar" comparativa de cada cluster: se ve al instante en qué destaca cada segmento.
- **Salida e interpretación:** Imprime `Figura guardada: 04_cluster_profiles_heatmap.png`. La figura no se muestra inline; lo afirmable es que contiene los perfiles medios de los 5 clusters sobre proxy scores, composición y SR clave, en desviaciones estándar respecto a la media entre clusters.
- **Si te preguntan…** *"¿Por qué normalizas en z-score por columna antes del heatmap?"* — "Porque las features están en escalas distintas: un proxy score se mueve entre 0 y 1 con valores en torno a 0,3, y una SR rara puede tener prevalencias del 1%. Si pintara las medias crudas, el color lo dominarían las variables de valores grandes. Con el z-score por columna cada celda se lee igual: cuántas desviaciones estándar se aleja ese cluster de la media de los cinco en esa variable, y eso es justo lo que define su perfil."

### Celda 15 (markdown) — Título de sección: Resumen ejecutivo

- **Qué hace:** Encabezado "## 6. Resumen ejecutivo por cluster". Anuncia la síntesis numérica final (tamaño, composición, SR principales y proxy scores por segmento) y aclara que las descripciones textuales de los segmentos (turismo cultural, social, gastronómico, etc.) viven en `reports/tables/segment_profiles_k5.csv` y `segment_recommendations_k5.csv`, no en este notebook.
- **Por qué se hace:** Separa lo cuantitativo (este notebook) de lo narrativo (las tablas de recomendaciones del notebook 03), evitando duplicar la "historia" de cada segmento en dos sitios que podrían divergir.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…** *"¿Dónde están las recomendaciones de actividades por segmento?"* — "En las tablas `segment_profiles_k5.csv` y `segment_recommendations_k5.csv` de reports/tables, generadas en el notebook 03. Este notebook aporta la evidencia numérica que las respalda: composición, peticiones, canal, geografía y proxy scores por cluster."

### Celda 16 (código) — Resumen ejecutivo numérico de los 5 segmentos

- **Qué hace:** Recorre los 5 clusters en orden y, para cada uno, imprime: tamaño absoluto y relativo (`len(cluster_data)` y porcentaje sobre 63.551); composición del viaje (porcentaje de parejas, viajeros solos, grupos y reservas con menores, de nuevo como medias de variables binarias); el top 3 de special requests con prevalencia superior al 1% (`if val > 0.01`); y la media de los cuatro **proxy scores** (`score_CR` Cultura/Relax, `score_NS` Nightlife/Social, `score_GASTRO` Gastronomía, `score_OUT` Outdoor/Aventura — los índices compuestos entre 0 y 1 construidos en el notebook 02 que infieren la preferencia de actividad a partir de señales de la reserva). Cierra con `Notebook 04 completado`.
- **Por qué se hace:** Es la "ficha de identidad" de cada segmento en una sola pasada: condensa todo el perfilado del notebook en un formato que se traslada casi literalmente al capítulo de resultados y a la defensa.
- **Salida e interpretación:** Los cinco perfiles, con cifras reales:
  - **Cluster 0 — 8.149 clientes (12,8%)**: mixto (62,4% parejas, 21,0% solos, 16,6% grupos, 0% menores), pocas SR (máx. SRKingSizeBed 17,9%); scores: NS 0,392 y GASTRO 0,370 dominan; canal directo (99,8%, celda 11). Reservador directo de perfil social-gastronómico.
  - **Cluster 1 — 35.038 clientes (55,1%)**: el segmento mayoritario; **99,2% parejas**, SRKingSizeBed 41,4%; **GASTRO 0,531**, el score más alto del cluster (CR 0,316, NS 0,317). Parejas vía agencia con perfil gastronómico: el corazón del negocio.
  - **Cluster 2 — 12.445 clientes (19,6%)**: **95,3% viajeros en solitario**, scores bajos en general (NS 0,383 es el mayor; CR 0,107, OUT 0,023); con el 17,4% de canal corporativo de la celda 11, encaja con viajero individual/de negocio.
  - **Cluster 3 — 598 clientes (0,9%)**: nicho de **familias: 100% con menores, SRCrib 100%**, 59,9% parejas y 36,8% grupos; es el único cluster donde destaca **OUT 0,519** (aire libre), con GASTRO 0,436.
  - **Cluster 4 — 7.321 clientes (11,5%)**: **100% grupos** (0% parejas, 0% solos); NS 0,428 es su score dominante, con OUT 0,333. Grupos vía agencia (97,8%) de perfil social.
- **Si te preguntan…** *"Resúmeme los cinco segmentos y qué harías con cada uno."* — "El cluster 1 son las parejas, el 55,1% de los clientes, con el score gastronómico más alto (0,531): les ofrecería experiencias gastronómicas. El 2 son viajeros solos (95,3%), un 19,6%, con componente corporativo. El 0, un 12,8%, es el único que reserva en directo (99,8%) con perfil social-gastronómico. El 4 son grupos puros (100%), un 11,5%, orientados a vida nocturna y social. Y el 3 es un nicho del 0,9%, familias con niños —cuna en el 100% de los casos— y el único con score outdoor alto (0,519): actividades al aire libre y servicios familiares."

## Cifras clave para memorizar

| Cifra | Qué significa | Dónde sale |
|---|---|---|
| 63.551 | Clientes tras limpieza, conservados al 100% en el merge por ID | Celda 5 |
| 50 | Features de entrada (notebook 02), sin contar `ID` | Celda 5 |
| 5 | Clusters perfilados (k=5 elegido en notebook 03) | Celda 5 |
| 13 | Special requests detectadas (columnas `SR*`) | Celda 7 |
| 42 | Semilla aleatoria fija (reproducibilidad) | Celdas 1 y 3 |
| 10.000 / perplexity 30 / 1000 iter. | Submuestra e hiperparámetros del t-SNE | Celdas 3 y 13 |
| >1% | Umbral de prevalencia para filtrar SR en el heatmap | Celda 8 |
| 35.038 (55,1%) | Cluster 1: parejas (99,2%), GASTRO 0,531 — segmento mayoritario | Celda 16 |
| 12.445 (19,6%) | Cluster 2: solos (95,3%), 17,4% canal corporativo | Celdas 11 y 16 |
| 8.149 (12,8%) | Cluster 0: mixto, canal directo 99,8% | Celdas 11 y 16 |
| 7.321 (11,5%) | Cluster 4: grupos 100%, NS 0,428, agencia 97,8% | Celdas 11 y 16 |
| 598 (0,9%) | Cluster 3: familias, 100% con menores, SRCrib 100%, OUT 0,519 | Celdas 7 y 16 |
| 99,8% / 99,7% | Canal Direct en cluster 0 / Travel Agent en cluster 1 | Celda 11 |
| 41,4% | SRKingSizeBed en cluster 1 (top SR del segmento de parejas) | Celda 7 |
| 34,6%–35,0% | Southern_Europe, región líder en clusters 0 y 2 | Celda 10 |

## Resumen en 60 segundos

"El notebook 04 cierra el pipeline: toma los 63.551 clientes con sus 50 features del notebook 02 y las etiquetas de los 5 clusters del notebook 03, y los convierte en perfiles de negocio. Primero cruzo features y etiquetas con un inner join por ID, que además valida la integridad. Luego caracterizo cada segmento en tres ejes: las 13 special requests —donde destaca que el cluster 3 tiene cuna en el 100% de los casos—, la geografía —dominada por el sur y el oeste de Europa— y el canal, que es muy discriminante: el cluster 0 reserva en directo al 99,8% y el 1 por agencia al 99,7%. Valido visualmente con un t-SNE 2D sobre 10.000 clientes muestreados y un heatmap en z-score. El resultado: parejas gastronómicas (55,1%), viajeros solos (19,6%), reservadores directos (12,8%), grupos sociales (11,5%) y familias outdoor (0,9%). Todo se guarda en reports/ y alimenta el capítulo 5 del TFM."
