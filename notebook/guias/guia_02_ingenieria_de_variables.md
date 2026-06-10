# Guía de defensa — Notebook 02: Ingeniería de variables (feature engineering)

## Propósito del notebook

Este notebook transforma el dataset limpio del Notebook 01 (`data/processed/hotel_cleaned.csv`, 63 551 clientes y 34 columnas) en una matriz de **50 variables (features)** lista para el clustering del Notebook 03. La "ingeniería de variables" (feature engineering) consiste en construir, a partir de columnas brutas, variables con significado de negocio organizadas en 8 bloques: RFM (4), temporal (4), composición de grupo (5), solicitudes especiales (13), canal (4), segmento de mercado (7), región (9) y los cuatro **scores proxy de actividad** (4): Cultura y Relax (CR), Nightlife y Social (NS), Gastronomía (GASTRO) y Outdoor y Aventura (OUT). Como salida produce tres ficheros: `hotel_features.csv` (features sin escalar, 20.04 MB), `hotel_features_scaled.csv` (estandarizadas con z-score, 59.02 MB) y `features_metadata.json` (pesos y estadísticas). Es el segundo eslabón del pipeline de 4 notebooks: 01 limpia, **02 construye las variables**, 03 reduce dimensionalidad (PCA) y compara algoritmos de clustering (K-means, GMM, HDBSCAN) para elegir la segmentación final, 04 perfila los segmentos.

---

## Explicación celda a celda

### Celda 1 (markdown) — Portada y contrato de entrada/salida

- **Qué hace:** es la cabecera del notebook. Declara la entrada (`hotel_cleaned.csv`, 63 551 clientes, 34 columnas, generado por el Notebook 01), las dos salidas (`hotel_features.csv` y `hotel_features_scaled.csv`), los bloques de features que se construyen (mapeados a las secciones §3.3.1–§3.3.7 del TFM), el sistema proxy-actividad (cuatro scores en [0, 1]) y la semilla de reproducibilidad `random_seed = 42`. Aclara que la reducción con PCA se hace en el Notebook 03, no aquí.
- **Por qué se hace:** documentar el "contrato" del notebook (qué recibe, qué produce, a qué sección de la memoria corresponde cada bloque) permite que cualquier lector —o tribunal— pueda trazar el pipeline sin ejecutar nada.
- **Salida e interpretación:** es una celda de texto; no produce salida ejecutable.
- **Si te preguntan…** *"¿Por qué separa el escalado del PCA en notebooks distintos?"* — "Porque son responsabilidades diferentes: este notebook construye y estandariza las variables, que es una decisión de representación de los datos, y el Notebook 03 toma esa matriz escalada y decide cuánta dimensionalidad conservar con PCA. Así, si cambio la estrategia de reducción, no tengo que tocar la ingeniería de variables."

### Celda 2 (markdown) — Encabezado de la configuración del entorno

- **Qué hace:** anuncia la sección de configuración: carga de dependencias, constantes, funciones auxiliares (helpers) y rutas hacia `data/processed/`. Indica que los paquetes se instalan vía `requirements.txt` en la raíz del proyecto, no con `pip install` dentro del notebook.
- **Por qué se hace:** estructura el notebook en secciones legibles y deja claro que la gestión de dependencias está centralizada, lo que mejora la reproducibilidad.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Cómo garantizas que el notebook es reproducible en otra máquina?"* — "Las versiones de las librerías están fijadas en el requirements.txt de la raíz, la semilla aleatoria está fijada en 42 y todas las rutas son relativas al proyecto. Con eso, cualquier persona que clone el repositorio y ejecute los notebooks en orden obtiene los mismos ficheros."

### Celda 3 (código) — Imports, constantes, pesos del sistema proxy y funciones auxiliares

- **Qué hace:** es la celda de configuración (setup) y la más importante conceptualmente. (1) Importa `numpy`, `pandas`, `matplotlib`, `seaborn` y `StandardScaler` de scikit-learn, y configura el estilo de gráficos. (2) Fija `RANDOM_SEED = 42` con `np.random.seed`. (3) Define rutas con `pathlib.Path` y crea los directorios con `mkdir(parents=True, exist_ok=True)` (no falla si ya existen). (4) Define los **cuatro diccionarios de pesos** del sistema proxy-actividad: `WEIGHTS_CR` (p. ej. `SRQuietRoom: 1.0`, `SRHighFloor: 0.6`), `WEIGHTS_NS` (`los_short: 1.0`, `lead_lastminute: 0.8`, `SRTwinBed: 0.7`), `WEIGHTS_GASTRO` (`adr_score: 1.0`, `is_couple: 0.8`, `SRKingSizeBed: 0.7`) y `WEIGHTS_OUT` (`has_children: 1.0`, `los_long: 0.8`, `is_group: 0.7`). Los comentarios atribuyen cada heurística a la literatura (Cohen 1972/1979/2014, Plog 1974, Kastenholz 1999, Frochot 2000) y avisan explícitamente de que el peso `has_children = 1.0` en OUT (derivado de `SRCrib`) "es la decisión más débil del sistema, pendiente de validación en el Notebook 04". (5) Define tres helpers: `safe_divide` (división que devuelve 0 si el denominador es 0, usando `np.where`), `normalize_minmax` (reescala una serie al rango [0, 1] restando el mínimo y dividiendo por el rango; si la serie es constante devuelve 0.5) y `calculate_weighted_score` (suma ponderada de columnas según un diccionario {feature: peso}; normaliza a [0, 1] cualquier columna con max > 1 o min < 0 antes de ponderar, y al final vuelve a aplicar min-max al score total).
- **Por qué se hace:** centralizar los pesos al inicio hace el sistema proxy transparente y auditable: el tribunal puede ver exactamente qué señal observable contribuye a cada categoría de actividad y con qué fuerza. Los helpers evitan errores típicos (división por cero, escalas dispares) y la atribución honesta en los comentarios reconoce qué pesos vienen de la literatura y cuáles son inferencia heurística del autor.
- **Salida e interpretación:** imprime "Librerías cargadas correctamente", "Pandas version: 2.3.3" y "NumPy version: 2.0.2". Confirma el entorno; las versiones exactas refuerzan la reproducibilidad.
- **Si te preguntan…** *"¿De dónde salen los pesos de los scores y cómo los defiendes?"* — "Son una heurística experta encuadrada en la literatura de tipologías turísticas: Cohen para los modos recreativo y experiencial, Plog para el polo alocéntrico, Kastenholz para los segmentos en contexto portugués. No afirmo que los pesos estén medidos empíricamente: el propio código documenta cuáles son inferencia mía, como el peso de la cuna en el score Outdoor, y esa debilidad se valida después en el perfilado del Notebook 04."

### Celda 4 (markdown) — Encabezado: carga de datos limpios

- **Qué hace:** anuncia la sección 1: lectura de `hotel_cleaned.csv` (63 551 clientes, 34 columnas) con inspección de dimensiones, tipos y vista previa.
- **Por qué se hace:** marca el inicio del flujo de datos y recuerda las dimensiones esperadas, que sirven de comprobación de coherencia con el Notebook 01.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Qué dataset usa este notebook?"* — "El fichero limpio que genera el Notebook 01 a partir del dataset Hotel Lisboa de Antonio et al. 2020: 63 551 clientes y 34 columnas, ya sin cancelaciones, sin estancias de cero noches y con los outliers de ingresos y lead time recortados al percentil 99."

### Celda 5 (código) — Carga y validación del dataset limpio

- **Qué hace:** primero comprueba con `INPUT_FILE.exists()` que el CSV existe y, si no, lanza un `FileNotFoundError` con un mensaje que indica ejecutar antes el Notebook 01 (validación de prerrequisito o *fail fast*). Luego carga con `pd.read_csv`, e imprime número de filas con separador de miles, número de columnas, memoria ocupada (`df.memory_usage(deep=True)`, que con `deep=True` cuenta también el contenido real de las cadenas de texto), la lista de columnas y `df.head(3)`.
- **Por qué se hace:** fallar pronto con un mensaje claro es mejor que un error críptico más adelante; la inspección inicial confirma que el contrato con el Notebook 01 se cumple antes de construir nada encima.
- **Salida e interpretación:** "Filas: 63,551; Columnas: 34; Memoria: 41.11 MB". La lista de columnas muestra identificadores (`ID`, `NameHash`, `DocIDHash`), demográficas (`Nationality`, `Age`), comportamiento (`AverageLeadTime`, `LodgingRevenue`, `OtherRevenue`, `BookingsCheckedIn`, `PersonsNights`, `RoomNights`…), las 13 columnas `SR*` de solicitudes especiales y las derivadas del Notebook 01 (`TotalRevenue`, `avg_persons_per_room`, `adr`). En la vista previa se ven 3 clientes (PRT, FRA, JPN) con sus hashes y valores; el primero tiene `Age` NaN, lo cual es esperado porque la edad no se usa como feature de clustering.
- **Si te preguntan…** *"¿Las dimensiones coinciden con lo que dice la memoria?"* — "Sí: 63 551 filas y 34 columnas, exactamente lo que produce el Notebook 01 tras la limpieza descrita en §3.2. Si no coincidiera, la celda de validación me avisaría de que estoy trabajando con una versión desactualizada del fichero."

### Celda 6 (markdown) — Encabezado: bloque RFM

- **Qué hace:** presenta la sección 2 (§3.3.1 del TFM): construcción de los tres ejes clásicos del análisis RFM adaptados al hotel — Recency con `DaysSinceLastStay` invertido en sentido, Frequency con `BookingsCheckedIn` y Monetary con `LodgingRevenue` y `adr` normalizados — más un score de antigüedad del cliente (*customer lifetime*).
- **Por qué se hace:** RFM (Recency, Frequency, Monetary: cuán reciente compró el cliente, con qué frecuencia y cuánto gasta) es el marco clásico de segmentación de clientes en marketing; usarlo como primer bloque ancla el trabajo en una metodología reconocida.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Qué es RFM y por qué lo adaptas?"* — "RFM mide lo reciente de la última compra, la frecuencia y el valor monetario. En hotelería lo adapto: la recencia son los días desde la última estancia, la frecuencia los check-ins registrados y el monetario combino el ingreso de alojamiento con el ADR, que es la tarifa media diaria."

### Celda 7 (código) — Construcción de las features RFM

- **Qué hace:** (1) **Recency:** crea `recency_days` reemplazando con `.replace(-1, 9999)` el valor centinela −1 (clientes sin estancia previa registrada) por 9999, para que los "nuevos" queden como máxima lejanía; lo normaliza a [0, 1] con `normalize_minmax` y crea el indicador `is_new_customer`. (2) **Frequency:** copia `BookingsCheckedIn` a `frequency` y la normaliza en `frequency_score`. (3) **Monetary:** usa `LodgingRevenue` como `monetary` y crea `monetary_score` y `adr_score` con min-max. (4) **Customer lifetime:** `DaysSinceFirstStay` con −1 reemplazado por 0 y normalizado.
- **Por qué se hace:** los centinelas −1 romperían la normalización min-max (un mínimo artificial); convertirlos en un valor extremo coherente preserva el significado "hace muchísimo / nunca". La normalización min-max ("reescalar para que el mínimo valga 0 y el máximo 1") deja todos los scores comparables entre sí, requisito de los scores proxy posteriores.
- **Salida e interpretación:** Recency: **0 nuevos clientes (0.0 %)** —tras la limpieza del Notebook 01 no queda ningún −1 en `DaysSinceLastStay`— y mediana de **528 días** desde la última estancia. Frequency: media de **1.03** check-ins; **62 178 clientes (97.8 %)** tienen una sola estancia y solo **65 (0.1 %)** tienen 5 o más: la base es abrumadoramente de clientes de visita única. Monetary: revenue medio **381.97 €**, mediano **302.00 €** (asimetría a la derecha: unos pocos clientes gastan mucho); ADR medio **127.15 €**, mediano **108.00 €**. Lifetime: antigüedad media de **530 días** entre quienes tienen historial. Lista final de 8 columnas RFM creadas (`recency_days`, `recency_score`, `frequency`, `frequency_score`, `monetary`, `monetary_score`, `customer_lifetime_days`, `customer_lifetime_score`).
- **Si te preguntan…** *"Si el 97.8 % de los clientes tiene una sola estancia, ¿aporta algo la frecuencia?"* — "Aporta poco poder discriminante, y soy consciente: con un 97.8 % de visitantes únicos la frecuencia es casi constante. La mantengo por completitud del marco RFM y porque ese 2.2 % de repetidores es justamente un perfil de fidelidad interesante, pero el peso real de la segmentación recae en las variables de comportamiento y en los scores proxy."

### Celda 8 (markdown) — Encabezado: bloque temporal y composición

- **Qué hace:** presenta la sección 3 (§3.3.2): lead time categorizado en LastMinute / ShortTerm / MediumTerm / LongTerm, duración de estancia (Length of Stay) en Short / Medium / Long / Extended, `persons_per_room` y la tasa de cancelación derivada de `BookingsCanceled` y `BookingsCheckedIn`.
- **Por qué se hace:** los patrones temporales de reserva (con cuánta antelación se reserva, cuántas noches se queda el cliente) son señales conductuales clave para inferir el tipo de viaje.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Qué es el lead time?"* — "Es la antelación de la reserva: cuántos días pasan entre que el cliente reserva y la fecha de llegada. Reservar con meses de antelación o a última hora son comportamientos muy distintos y por eso lo categorizo."

### Celda 9 (código) — Lead time, duración de estancia, ocupación y tasa de cancelación

- **Qué hace:** (1) Copia `AverageLeadTime` a `lead_time`, crea `lead_time_score` (min-max) y lo discretiza con `pd.cut(bins=[0, 7, 30, 90, 365], labels=[...], include_lowest=True)`: `pd.cut` trocea una variable continua en intervalos; `include_lowest=True` hace que el 0 entre en el primer intervalo. (2) Hace lo mismo con `RoomNights` → `los_nights`, `los_score` y `los_cat` con cortes [0, 2, 5, 10, 100]. (3) Crea `persons_per_room` y su score. (4) Calcula `cancellation_rate = BookingsCanceled / (BookingsCheckedIn + BookingsCanceled)` usando `safe_divide` para evitar división por cero.
- **Por qué se hace:** la categorización facilita interpretar perfiles ("reservador de última hora" frente a "planificador") y las versiones score [0, 1] alimentan los scores proxy. La tasa de cancelación se deriva en lugar de usar el conteo bruto para que sea comparable entre clientes con distinto número de reservas.
- **Salida e interpretación:** lead time: **LongTerm 23 598, MediumTerm 17 675, ShortTerm 11 749, LastMinute 10 519**; el **15.1 %** reserva con menos de 7 días y el **37.1 %** con más de 90: predomina la planificación con antelación. (Detalle fino: la suma de las cuatro categorías es 63 541, 10 menos que el total, es decir, 10 valores de lead time caen fuera de los cortes definidos y quedan sin categoría; no afecta al clustering porque ahí entra `lead_time_score`, no la categoría.) LOS: **Medium 33 329, Short 25 462, Long 4 760, Extended 0** — nadie supera las 10 noches tras la limpieza. Personas por habitación: media **1.95**, coherente con un perfil dominante de pareja. Cancelación: media **0.00 %** y **63 551 clientes (100.0 %) sin cancelaciones**, porque el Notebook 01 excluyó a los clientes con cancelaciones; la variable queda constante.
- **Si te preguntan…** *"¿Por qué mantienes la tasa de cancelación si es 0 para todo el mundo?"* — "Es cierto que tras la limpieza es constante e igual a cero, porque excluimos las cancelaciones en el Notebook 01, así que en la práctica no aporta varianza al clustering: el StandardScaler la deja en cero. La mantengo por trazabilidad con el diseño de features de la memoria, pero reconozco que es una variable degenerada en este dataset."

### Celda 10 (markdown) — Encabezado: composición de grupo

- **Qué hace:** presenta la sección 4 (§3.3.3): variables binarias derivadas de `avg_persons_per_room` para tipificar la reserva (`is_solo`, `is_couple`, `is_group`) y `has_children` derivada de la solicitud de cuna (`SRCrib`).
- **Por qué se hace:** el dataset no dice explícitamente si el cliente viaja solo, en pareja o en grupo; hay que inferirlo de la ocupación media por habitación, y la presencia de niños solo es observable a través de la petición de cuna.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Es fiable inferir 'con niños' desde la cuna?"* — "Es un proxy conservador: detecta familias con bebés, pero se le escapan familias con niños mayores que no piden cuna. Por eso lo trato como una cota inferior y lo señalo como la inferencia más débil del sistema, pendiente de contrastar en el perfilado."

### Celda 11 (código) — Flags solo / pareja / grupo / niños

- **Qué hace:** crea tres indicadores binarios mutuamente excluyentes a partir de `persons_per_room` con umbrales: `is_solo` si ≤ 1.2, `is_couple` si está en (1.2, 2.5], `is_group` si > 2.5; `.astype(int)` convierte el booleano en 0/1. `has_children` se copia directamente de `SRCrib`.
- **Por qué se hace:** los umbrales con holgura (1.2 en vez de 1.0; 2.5 en vez de 2.0) absorben el hecho de que `avg_persons_per_room` es una media que puede no ser entera (un cliente con varias habitaciones o estancias). Particionar en tres perfiles da variables interpretables para el perfilado de segmentos.
- **Salida e interpretación:** **Solo: 13 883 (21.8 %), Pareja: 40 767 (64.1 %), Grupo: 8 901 (14.0 %), Niños: 598 (0.9 %)**. Casi dos de cada tres clientes viajan en pareja, lo que encaja con un hotel urbano de Lisboa; las familias con bebé detectables por cuna son menos del 1 %.
- **Si te preguntan…** *"¿Por qué el corte de pareja llega hasta 2.5 personas por habitación?"* — "Porque la variable es una media: una pareja que en alguna estancia añadió una persona extra puede dar 2.3, y no quiero clasificarla como grupo por ese redondeo. El umbral 2.5 captura el 'modo pareja' con tolerancia, y de hecho el resultado, un 64 % de parejas, es coherente con el negocio."

### Celda 12 (markdown) — Encabezado: solicitudes especiales

- **Qué hace:** presenta la sección 5 (§3.3.5): análisis de prevalencia de las 13 columnas `SR*` (special requests) y creación de los agregados `total_special_requests` y `has_special_requests`. Subraya que este bloque es el **diferenciador** respecto al dataset público estándar de Kaggle.
- **Por qué se hace:** las solicitudes especiales (habitación tranquila, piso alto, cama king…) son la señal más directa de preferencias del cliente que existe en el dataset, y son la materia prima de los scores proxy.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Qué aporta este dataset frente al de reservas de Kaggle más conocido?"* — "Este dataset está a nivel de cliente, no de reserva, e incluye 13 solicitudes especiales desagregadas, cosa que el dataset clásico de reservas no trae con este detalle. Esas solicitudes son las que me permiten inferir preferencias de actividades, que es la aportación central del TFM."

### Celda 13 (código) — Prevalencia de las solicitudes especiales y agregados

- **Qué hace:** detecta dinámicamente las columnas que empiezan por "SR" con una list comprehension (`col.startswith('SR')`), calcula la prevalencia de cada una con `df[sr_cols].sum().sort_values(ascending=False)` y la imprime con porcentajes. Después crea `total_special_requests` (suma por fila con `sum(axis=1)`) y el binario `has_special_requests` (1 si el total es mayor que 0).
- **Por qué se hace:** conocer la prevalencia es esencial para calibrar el sistema proxy: una solicitud muy rara no puede sostener sola un score. Los agregados capturan el "nivel de exigencia" global del cliente.
- **Salida e interpretación:** se encuentran **13** columnas SR. Ranking real: **SRKingSizeBed 22 101 (34.78 %)**, **SRTwinBed 8 693 (13.68 %)**, **SRQuietRoom 5 527 (8.70 %)**, **SRHighFloor 2 841 (4.47 %)**, **SRCrib 598 (0.94 %)**, y el resto por debajo del 0.4 % (SRAwayFromElevator 235, SRBathtub 171, SRShower 110, SRLowFloor 82, SRMediumFloor 56, SRNearElevator 23, SRAccessibleRoom 19, SRNoAlcoholInMiniBar 5). El **52.6 %** de los clientes (33 457) tiene al menos una solicitud, con una media de **0.64** solicitudes y un máximo de **4** por cliente. Interpretación: solo las 4-5 primeras solicitudes tienen masa suficiente para discriminar; por eso son justo las que reciben peso en los scores (QuietRoom y HighFloor en CR, TwinBed en NS, KingSizeBed en GASTRO, Crib en OUT).
- **Si te preguntan…** *"¿Tiene sentido meter en el clustering solicitudes con 5 o 19 casos sobre 63 551?"* — "Su poder discriminante es casi nulo, sí, pero las conservo en el bloque por completitud y porque tras el escalado y el PCA del Notebook 03 su contribución a la varianza es marginal y no distorsionan. Las que de verdad trabajan en los scores proxy son las cuatro frecuentes: king size con un 35 %, twin con un 14 %, habitación tranquila con un 9 % y piso alto con un 4 %."

### Celda 14 (markdown) — Encabezado: canal y mercado

- **Qué hace:** presenta la sección 6 (§3.3.6): one-hot encoding de `DistributionChannel` y `MarketSegment`, y agrupación de `Nationality` en regiones geográficas (Southern_Europe, Western_Europe, Northern_Europe, etc.) con mapeo manual y *fallback* a `Other`.
- **Por qué se hace:** las variables categóricas no pueden entrar tal cual en K-means (que calcula distancias euclídeas); el one-hot encoding ("crear una columna binaria 0/1 por cada categoría") las convierte en numéricas. Agrupar ~190 nacionalidades posibles en regiones evita una explosión de columnas dispersas.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Por qué one-hot y no codificar la categoría como un número entero?"* — "Porque un entero impondría un orden artificial: si Direct fuera 1 y Corporate 2, el algoritmo entendería que Corporate está 'más lejos' de Direct que de sí mismo. Con one-hot cada categoría es una dimensión binaria independiente y la distancia euclídea las trata simétricamente."

### Celda 15 (código) — One-hot de canal, segmento y región geográfica

- **Qué hace:** aplica `pd.get_dummies(..., prefix='channel', drop_first=False)` a `DistributionChannel` y concatena las columnas resultantes con `pd.concat(axis=1)`; repite con `MarketSegment` (prefijo `segment`). Después define `region_map`, un diccionario manual que asigna 22 códigos ISO de país a 8 regiones (p. ej. PRT/ESP/ITA → Southern_Europe; DEU/AUT/CHE → Central_Europe; CHN/JPN/KOR → East_Asia), lo aplica con `df['Nationality'].map(region_map).fillna('Other')` (cualquier país no mapeado cae en `Other`) y genera los dummies de región. `drop_first=False` conserva todas las categorías en vez de eliminar la primera.
- **Por qué se hace:** canal y segmento describen *cómo* llega el cliente al hotel (intermediado o directo), señal valiosa para el perfilado; la región aproxima diferencias culturales de origen sin fragmentar el espacio en cientos de columnas.
- **Salida e interpretación:** Canales: **Travel Agent/Operator 52 243, Direct 8 532, Corporate 2 287, Electronic Distribution 489** → **4 dummies**; la intermediación domina abrumadoramente. Segmentos: **Other 35 714, Travel Agent/Operator 9 283, Direct 8 161, Groups 7 860, Corporate 1 918, Complementary 391, Aviation 224** → **7 dummies** (nótese que el segmento mayoritario es la etiqueta genérica "Other"). Regiones: **Southern_Europe 15 978, Western_Europe 13 767, Central_Europe 10 579, Northern_Europe 8 523, Other 7 495, North_America 3 410, Latin_America 2 292, East_Asia 1 032, Eastern_Europe 475** → **9 dummies** (8 regiones + Other). Clientela mayoritariamente europea.
- **Si te preguntan…** *"En el clustering con drop_first=False introduces multicolinealidad perfecta entre los dummies, ¿no es un problema?"* — "Para una regresión sería un problema, pero para clustering no necesito invertir ninguna matriz: mantengo todas las categorías porque hace los centroides directamente interpretables, y la redundancia lineal la absorbe el PCA del Notebook 03, que elimina precisamente esas direcciones de varianza nula."

### Celda 16 (markdown) — Encabezado: sistema proxy-actividad

- **Qué hace:** presenta la sección 7 (§3.3.7), el corazón del TFM: construcción de los cuatro scores ponderados en [0, 1] que mapean comportamiento observable a categorías de actividad (CR, NS, GASTRO, OUT), seguida de la validación con correlaciones cruzadas, la distribución de la categoría dominante y los histogramas.
- **Por qué se hace:** el dataset no contiene ninguna etiqueta de "qué actividades prefiere el cliente"; el sistema proxy es la propuesta metodológica para inferirlo de señales indirectas, y la validación posterior comprueba que los cuatro scores miden cosas distintas.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Qué es exactamente un 'proxy' aquí?"* — "Una variable sustituta: no observo la preferencia real del cliente por la gastronomía, pero sí observo señales correlacionadas con ella —tarifa alta, viajar en pareja, cama king—, y las combino en un score que actúa como aproximación de esa preferencia latente."

### Celda 17 (código) — Cálculo y validación de los cuatro scores proxy

- **Qué hace:** (1) Crea las variables auxiliares binarias/continuas que piden los diccionarios de pesos: `los_medium`, `los_short`, `los_long` (a partir de `los_cat`), `lead_lastminute`, `low_cancellation = 1 − cancellation_rate`, `no_children = 1 − has_children` y `adr_below_median` (ADR por debajo de la mediana). (2) Llama a `calculate_weighted_score` con cada diccionario de pesos para obtener `score_CR`, `score_NS`, `score_GASTRO` y `score_OUT`, todos renormalizados a [0, 1]. (3) Valida: `describe()` de los cuatro scores, matriz de correlaciones con `.corr()`, y la **categoría dominante** por cliente con `idxmax(axis=1)` (el score más alto de los cuatro). (4) Dibuja un histograma 2×2 (`bins=50`) con la mediana marcada en rojo y lo guarda como `02_proxy_scores_distribution.png` a 300 dpi.
- **Por qué se hace:** la validación de correlaciones es el control de calidad del diseño: si dos scores estuvieran correlacionados cerca de 1 medirían lo mismo y sobraría uno. La categoría dominante anticipa cómo se repartirán las preferencias antes de hacer clustering, y los histogramas detectan distribuciones degeneradas.
- **Salida e interpretación:** medias y medianas: **CR 0.242 / 0.218, NS 0.352 / 0.325, GASTRO 0.425 / 0.458, OUT 0.084 / 0.023**. El `describe()` (n = 63 551 en los cuatro) muestra que OUT está colapsado hacia abajo: su percentil 25, su mediana y su percentil 75 valen los tres **0.023218**, es decir, al menos la mitad de los clientes comparten un mismo valor bajo cercano al mínimo (el mínimo real es 0), porque casi nadie activa las señales del score (niños 0.9 %, grupos 14 %). Correlaciones: **CR–GASTRO +0.666** (comparten señales: pareja, lead time, estancia media), **CR–NS −0.479** y **NS–GASTRO −0.561** (perfiles opuestos: planificador frente a último minuto), **NS–OUT +0.009** (independientes). Ninguna correlación llega a |0.7|, así que los cuatro scores aportan información distinta. Categoría dominante: **GASTRO 34 727 (54.64 %), NS 23 293 (36.65 %), CR 3 223 (5.07 %), OUT 2 308 (3.63 %)**. La figura generada (no incluida en el extracto) muestra los cuatro histogramas con sus medianas.
- **Si te preguntan…** *"¿No le preocupa que GASTRO domine en el 54.6 % de los clientes? ¿Es comparable un idxmax entre scores construidos con pesos distintos?"* — "Es una limitación que asumo: cada score se renormaliza por separado con min-max, así que comparar máximos entre scores es una aproximación, no una probabilidad calibrada. GASTRO domina porque sus señales —ADR y viajar en pareja— son las más prevalentes en este hotel. Por eso la categoría dominante es solo descriptiva: la segmentación real la hace el clustering sobre las 50 features, y el perfilado del Notebook 04 contrasta estos scores con el resto de variables."

### Celda 18 (markdown) — Encabezado: preparación para clustering

- **Qué hace:** presenta la sección 8: selección de las features de cada bloque que pasan al clustering, verificación de valores faltantes (NaN) y construcción del DataFrame final con las 50 columnas previstas en el TFM.
- **Por qué se hace:** no todas las columnas creadas deben entrar al clustering (las categóricas tipo `los_cat` o los duplicados sin normalizar sobran); hace falta una selección explícita y auditable.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Con qué criterio decides qué features entran al clustering?"* — "Entran las versiones numéricas y normalizadas de cada bloque: scores en [0, 1], binarios 0/1 y dummies. Quedan fuera las variables brutas redundantes y las categóricas de etiqueta, que solo sirven para interpretar. El resultado son las 50 features que están especificadas en la memoria."

### Celda 19 (código) — Ensamblaje de los 8 bloques y verificación de NaN

- **Qué hace:** define el diccionario `feature_blocks` con 8 bloques, cada uno construido filtrando las columnas existentes por nombre (p. ej. RFM coge las que contienen `recency_score`, `frequency_score`, `monetary_score` o `is_new_customer`; Channel/Segment/Region cogen las que empiezan por su prefijo; Special_Requests las 13 `SR*`; Proxy_Scores los 4 scores). Concatena todo en `clustering_features`, comprueba NaN con `isnull().sum()` (y los rellenaría con 0 si hubiera, cosa que no ocurre) y construye `df_features = df[['ID'] + clustering_features]`.
- **Por qué se hace:** organizar por bloques hace el recuento verificable contra la memoria (§3.3) y deja los metadatos listos para serializar. La comprobación de NaN es defensiva: K-means no admite valores faltantes.
- **Salida e interpretación:** recuento por bloque: **RFM 4, Temporal 4, Composition 5, Special_Requests 13, Channel 4, Segment 7, Region 9, Proxy_Scores 4 = 50 features en total**, exactamente las previstas. "Sin NaN en features de clustering." Dataset final: **63 551 filas × 51 columnas (ID + 50 features)**. (Matiz: el filtro Temporal usa la subcadena `cancellation_rate`, que coincide tanto con `cancellation_rate` como con `cancellation_rate_score`, por eso ese bloque suma 4.)
- **Si te preguntan…** *"¿Por qué exactamente 50 features?"* — "Porque es la suma de los 8 bloques diseñados en la sección 3.3 de la memoria: 4 de RFM, 4 temporales, 5 de composición, 13 solicitudes especiales, 4 de canal, 7 de segmento, 9 de región y los 4 scores proxy. El notebook lo verifica imprimiendo el recuento por bloque, y coincide con el diseño."

### Celda 20 (markdown) — Encabezado: normalización

- **Qué hace:** presenta la sección 9 (§3.4): aplicación de `StandardScaler` (z-score) para igualar la contribución de variables con escalas distintas, y recuerda que la reducción con PCA (`n_components=30`) se hace en el Notebook 03.
- **Por qué se hace:** K-means y PCA se basan en distancias y varianzas: sin estandarizar, una variable con rango grande dominaría a los binarios 0/1. El z-score ("a cada columna se le resta su media y se divide por su desviación típica, quedando con media 0 y desviación 1") pone todas en pie de igualdad.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Por qué StandardScaler y no MinMaxScaler para todo?"* — "Min-max ya lo uso internamente para construir los scores en [0, 1], pero de cara al clustering el z-score es más robusto frente a la forma de la distribución y es el estándar previo al PCA, porque el PCA trabaja sobre varianzas y necesita variables centradas y con escala comparable."

### Celda 21 (código) — Estandarización z-score con StandardScaler

- **Qué hace:** separa la columna `ID` (no debe escalarse: es un identificador, no una feature), ajusta y transforma con `scaler.fit_transform(features_only)` —`fit` aprende media y desviación de cada columna, `transform` aplica (x − media) / desviación—, reconstruye un DataFrame con los mismos nombres e índice, y reinserta `ID` en la primera posición con `insert(0, 'ID', ids)`. Imprime media y desviación globales de la matriz escalada.
- **Por qué se hace:** mantener `ID` fuera del escalado evita que un identificador arbitrario contamine las distancias; conservar nombres e índice permite trazar cada cliente hasta el final del pipeline.
- **Salida e interpretación:** "Media de features escaladas: **0.000000**" (perfecto: el centrado funciona) y "Std de features escaladas: **0.969536**", no exactamente 1. La explicación es que la desviación se calcula globalmente sobre toda la matriz y hay columnas constantes (p. ej. `cancellation_rate` e `is_new_customer`, que son 0 para el 100 % de los clientes, como vimos en las celdas 7 y 9): `StandardScaler` deja esas columnas en cero (varianza 0), y al promediar 47 columnas con varianza 1 y 3 con varianza 0 sobre 50, la desviación global queda en √(47/50) ≈ 0.9695.
- **Si te preguntan…** *"¿Por qué la desviación típica global es 0.97 y no 1 si acaba de estandarizar?"* — "Porque cada columna individual sí queda con desviación 1, pero la cifra impresa es la desviación de toda la matriz junta, y tenemos unas pocas columnas degeneradas —la tasa de cancelación y el flag de cliente nuevo, que son constantes tras la limpieza— que el escalador deja a cero. Al promediar su varianza nula con la del resto, el global baja a 0.97. Es un diagnóstico, no un error."

### Celda 22 (markdown) — Encabezado: persistencia de resultados

- **Qué hace:** presenta la sección 10: guardado de los tres ficheros que alimentan el Notebook 03 — `hotel_features.csv` (sin escalar), `hotel_features_scaled.csv` (z-score) y `features_metadata.json` con los pesos del sistema proxy y las estadísticas resumen de los cuatro scores.
- **Por qué se hace:** materializar los resultados en disco desacopla los notebooks: el 03 no necesita re-ejecutar el 02, y el JSON de metadatos documenta con qué configuración exacta se generaron las features.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Para qué guardas también la versión sin escalar?"* — "Para el perfilado: las medias de un segmento en euros o noches solo son interpretables en la escala original. La versión escalada es para los algoritmos; la cruda, para explicar los resultados al negocio."

### Celda 23 (código) — Guardado de CSVs y metadatos JSON

- **Qué hace:** escribe `df_features.to_csv(..., index=False)` y lo mismo para la versión escalada, imprimiendo el tamaño en disco con `Path.stat().st_size`. Construye el diccionario `metadata` con: timestamp (`datetime.now().isoformat()`), rutas de entrada/salida, semilla (42), `n_samples`, `n_features`, número de features por bloque, los cuatro diccionarios de pesos proxy (con claves legibles: Culture_Relax, Nightlife_Social, Gastronomy, Outdoor_Adventure), estadísticas (media, mediana, desviación, mín, máx) de cada score y la distribución de la categoría dominante. Lo serializa con `json.dump(indent=2, ensure_ascii=False)` a `features_metadata.json`.
- **Por qué se hace:** los metadatos son la "ficha técnica" reproducible del experimento: si en el futuro cambian los pesos, el JSON permite saber con qué versión se generó cada resultado. `ensure_ascii=False` conserva los caracteres no ASCII legibles.
- **Salida e interpretación:** `hotel_features.csv` guardado, **20.04 MB**; `hotel_features_scaled.csv` guardado, **59.02 MB** (pesa unas tres veces más porque los z-scores son floats con muchos decimales frente a los muchos 0/1 compactos del crudo); `features_metadata.json` guardado en `data/processed/`.
- **Si te preguntan…** *"¿Cómo sabría yo, como revisor, qué pesos exactos generaron sus resultados?"* — "Están serializados en features_metadata.json junto con el timestamp, la semilla y las estadísticas de cada score: no hace falta leer el código para auditar la configuración. Es la misma filosofía de trazabilidad que aplico en los notebooks 01 y 03 con sus respectivos JSON de metadatos."

### Celda 24 (markdown) — Encabezado: resumen ejecutivo

- **Qué hace:** anuncia la recapitulación final: features construidas por bloque, distribución de la categoría dominante y referencia a los ficheros generados que sirven de entrada al Notebook 03.
- **Por qué se hace:** cerrar cada notebook con un resumen autocontenido permite revisar el pipeline completo leyendo solo las últimas celdas de cada cuaderno.
- **Salida e interpretación:** celda de texto, sin salida.
- **Si te preguntan…** *"¿Qué le entrega este notebook al siguiente?"* — "La matriz de 63 551 clientes por 50 features, en versión cruda y estandarizada, más los metadatos. El Notebook 03 la toma, aplica PCA y compara K-means, GMM y HDBSCAN para elegir la segmentación final."

### Celda 25 (código) — Resumen ejecutivo impreso

- **Qué hace:** imprime un informe formateado (f-string multilínea) que recapitula: los 5 bloques clásicos con sus recuentos calculados en vivo (RFM 4, Temporal 4, Composición 5, 13 SR, Canal+Segmento+Región 20), la distribución de la categoría dominante recalculada sobre `df`, la justificación bibliográfica de los pesos ("atribución honesta": CR ← cohen1979+cohen2014+kastenholz1999; NS ← cohen1972+frochot2000; GASTRO ← cohen1979+cohen2014; OUT ← plog1974+kastenholz1999, con SRCrib pendiente de validar), los outputs generados y el siguiente paso (Notebook 03: K-means, GMM y HDBSCAN con k ∈ [3..10], selección multi-objetivo, perfiles con scores proxy y validación de estabilidad por bootstrap y temporal).
- **Por qué se hace:** los números se calculan desde las variables vivas (no están escritos a mano), de modo que el resumen nunca puede quedar desincronizado con los resultados reales; y verbalizar la atribución de pesos en el output deja constancia de la honestidad metodológica.
- **Salida e interpretación:** confirma las cifras finales: bloques 4+4+5+13+20+4 = 50 features; categoría dominante **Cultura & Relax 3 223 (5.1 %), Nightlife & Social 23 293 (36.7 %), Gastronomy 34 727 (54.6 %), Outdoor & Adventure 2 308 (3.6 %)**; outputs `hotel_features.csv` (63 551 × 50), `hotel_features_scaled.csv`, `features_metadata.json` y la figura `02_proxy_scores_distribution.png`. Termina con "NOTEBOOK 02 - FEATURE ENGINEERING COMPLETADO".
- **Si te preguntan…** *"¿Cuál es la mayor debilidad metodológica de este notebook y cómo la mitiga?"* — "Que los pesos del sistema proxy son heurísticos: están encuadrados en la literatura de tipologías turísticas, pero ninguna referencia los valida numéricamente, y lo digo de forma explícita tanto en el código como en el resumen. La mitigación es doble: transparencia total, con los pesos serializados en el JSON, y validación posterior, porque en el Notebook 04 contrasto si los perfiles de cluster son coherentes con lo que los scores predicen."

---

## Cifras clave para memorizar

| Cifra | Qué significa | Dónde sale |
|---|---|---|
| 63 551 × 34 | Filas y columnas del dataset limpio de entrada | Celda 5 |
| 50 (+ ID = 51 columnas) | Features finales para clustering, en 8 bloques | Celda 19 |
| 4 / 4 / 5 / 13 / 4 / 7 / 9 / 4 | Features por bloque: RFM / Temporal / Composición / SR / Canal / Segmento / Región / Proxy | Celda 19 |
| 97.8 % (62 178) | Clientes con una sola estancia (frecuencia media 1.03) | Celda 7 |
| 381.97 € / 302 € | Revenue de alojamiento medio / mediano | Celda 7 |
| 127.15 € / 108 € | ADR (tarifa media diaria) medio / mediano | Celda 7 |
| 528 días | Mediana de días desde la última estancia (recency) | Celda 7 |
| 15.1 % / 37.1 % | Reservas last minute (<7 días) / long term (>90 días) | Celda 9 |
| 100.0 % | Clientes sin cancelaciones (la tasa queda constante = 0) | Celda 9 |
| 21.8 % / 64.1 % / 14.0 % / 0.9 % | Solo / pareja / grupo / con niños (vía SRCrib) | Celda 11 |
| 34.78 % | Prevalencia de SRKingSizeBed, la solicitud especial más frecuente | Celda 13 |
| 52.6 % (33 457) | Clientes con ≥1 solicitud especial (media 0.64, máx 4) | Celda 13 |
| 52 243 | Clientes por Travel Agent/Operator (canal dominante de 4) | Celda 15 |
| 0.242 / 0.352 / 0.425 / 0.084 | Medias de score_CR / NS / GASTRO / OUT | Celda 17 |
| +0.666 | Correlación CR–GASTRO, la más alta entre scores (ninguna ≥ 0.7) | Celda 17 |
| 54.64 % / 36.65 % / 5.07 % / 3.63 % | Categoría dominante: GASTRO / NS / CR / OUT | Celda 17 |
| 0.000000 / 0.969536 | Media y desviación global tras StandardScaler (≠1 por columnas constantes) | Celda 21 |
| 20.04 MB / 59.02 MB | Tamaño de hotel_features.csv / hotel_features_scaled.csv | Celda 23 |
| 42 | Semilla aleatoria fija (random seed) de todo el pipeline | Celda 3 |

---

## Resumen en 60 segundos

"El Notebook 02 transforma los 63 551 clientes limpios del Notebook 01 en una matriz de 50 features organizadas en 8 bloques. Primero construyo el bloque RFM adaptado al hotel: la recencia mediana es de 528 días, el 97.8 % son clientes de una sola estancia y el ADR medio es de 127 euros. Luego añado patrones temporales —el 37 % reserva con más de 90 días de antelación—, la composición del grupo —un 64 % viaja en pareja— y las 13 solicitudes especiales, donde la cama king size destaca con un 35 %. Codifico canal, segmento y región con one-hot encoding. La aportación central son los cuatro scores proxy de actividad —Cultura-Relax, Nightlife-Social, Gastronomía y Outdoor— construidos como sumas ponderadas de señales observables, con pesos heurísticos anclados en la literatura turística y declarados honestamente; ningún par de scores se correlaciona por encima de 0.67, y Gastronomía domina en el 54.6 % de los clientes. Finalmente estandarizo con StandardScaler y guardo las versiones cruda y escalada, más un JSON de metadatos, como entrada del clustering del Notebook 03."
