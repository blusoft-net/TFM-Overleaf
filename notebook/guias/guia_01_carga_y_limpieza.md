# Guía de defensa — Notebook 01: Carga y limpieza de datos

## Propósito del notebook

Este notebook es el primero de los cuatro que componen el pipeline del TFM (01 limpieza → 02 *feature engineering* → 03 *clustering* → 04 perfilado). Recibe como entrada el fichero original de Kaggle `data/raw/HotelCustomersDataset.xlsx` (dataset *Hotel Booking Demand* de Antonio, Almeida y Nunes, 2020: un hotel urbano de Lisboa, reservas 2015-2018, **83.590 clientes y 31 columnas**) y produce como salida el dataset limpio `data/processed/hotel_cleaned.csv` (**63.551 filas y 34 columnas**, una retención del 76,0 %), junto con un fichero de trazabilidad `cleaning_metadata.json` y una figura de control de calidad. Las operaciones aplicadas son: exclusión de clientes con cancelaciones, eliminación de estancias con cero noches, *capping*/winsorización al percentil 99 de las variables monetarias (`LodgingRevenue`, `OtherRevenue`) y de `RoomNights`, más un cap fijo de 365 días para `AverageLeadTime`, imputación defensiva de categóricas con `'Unknown'` y creación de tres variables derivadas (`TotalRevenue`, `adr`, `avg_persons_per_room`). Su papel en el pipeline es garantizar que el Notebook 02 parta de datos coherentes, sin atípicos extremos que distorsionen el escalado y el clustering posteriores.

---

## Explicación celda a celda

### Celda 1 (markdown) — Portada y resumen del notebook

- **Qué hace:** Es la cabecera del notebook. Declara el TFM ("Segmentación de clientes hoteleros con inferencia de preferencias de actividades"), el dataset (*Hotel Booking Demand*, Antonio, Almeida y Nunes, 2020; hotel urbano de Lisboa, reservas 2015-2018, fuente Kaggle), la entrada (`data/raw/HotelCustomersDataset.xlsx`, 83.590 registros), la salida (`data/processed/hotel_cleaned.csv`, 63.551 registros, aprox. 24 % eliminado), las reglas de limpieza del §3.2 del TFM y la semilla de reproducibilidad `random_seed = 42`.
- **Por qué se hace:** Documentar entrada, salida y reglas al inicio hace el notebook autoexplicativo y enlaza el código con la memoria escrita (§3.2), algo que el tribunal valora.
- **Salida e interpretación:** Es markdown: no produce salida ejecutable. Las cifras que anuncia (83.590 → 63.551, ~24 % eliminado) se verifican luego en las celdas 19 y 25.
- **Si te preguntan…:** *"¿Por qué fijar una semilla en un notebook que solo limpia datos?"* — "En este notebook concreto no hay operaciones aleatorias, pero fijamos `random_seed = 42` como convención de todo el pipeline: la misma semilla se usa en los notebooks 02 y 03, donde sí hay aleatoriedad (K-Means, muestreos). Así garantizamos que cualquier persona que ejecute los cuatro notebooks en orden obtenga exactamente los mismos resultados."

### Celda 2 (markdown) — Sección "Configuración del entorno"

- **Qué hace:** Anuncia la carga de dependencias (`pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl`) y la configuración del estilo de visualización. Menciona que la instalación vía `%pip` se trasladará a un `requirements.txt` en una iteración posterior (el comentario de la celda 3 confirma que el traslado ya está hecho: "Dependencias declaradas en requirements.txt").
- **Por qué se hace:** Separar la configuración en una sección propia sigue la estructura estándar de un notebook reproducible: primero entorno, luego datos.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Cómo gestionas las dependencias del proyecto?"* — "Las dependencias están declaradas en un `requirements.txt` en la raíz del repositorio, de forma que basta un `pip install -r requirements.txt` para reproducir el entorno. Originalmente había una línea `%pip install` dentro del notebook, pero la trasladamos al fichero de requisitos porque es la práctica más limpia."

### Celda 3 (código) — Imports, constantes y rutas

- **Qué hace:** Importa `json`, `datetime`, `Path` (de `pathlib`), `pandas`, `numpy`, `matplotlib.pyplot` y `seaborn`. Fija el estilo gráfico (`plt.style.use('seaborn-v0_8-darkgrid')`, paleta `husl`). Define las constantes del notebook: `RANDOM_SEED = 42`, las rutas `DATA_RAW`, `DATA_PROCESSED` y `REPORTS_FIGS`, creando estas dos últimas con `mkdir(parents=True, exist_ok=True)` si no existen (`DATA_RAW` no se crea: es el directorio de entrada que debe contener el Excel), el nombre del fichero de datos, y dos topes (*caps*): `LEAD_TIME_CAP_DAYS = 365` (máximo de días entre reserva y llegada) y `MAX_PERSONS_PER_ROOM = 4` (máximo de personas por habitación). Imprime las versiones de las librerías.
- **Por qué se hace:** Centralizar las constantes arriba evita "números mágicos" repartidos por el código: si mañana cambiara el cap del *lead time*, se cambia en un solo sitio. Usar `pathlib.Path` hace las rutas portables entre sistemas operativos, y `exist_ok=True` permite re-ejecutar el notebook sin errores.
- **Salida e interpretación:** Imprime "Librerías cargadas correctamente", **Pandas 2.3.3** y **NumPy 2.0.2**. Documentar las versiones es parte de la reproducibilidad: el resultado podría variar con versiones muy distintas.
- **Si te preguntan…:** *"¿Por qué un cap de 365 días para el lead time y de 4 personas por habitación?"* — "Son umbrales de plausibilidad de negocio: una antelación de más de un año es rarísima en un hotel urbano y suele ser ruido o reservas de grupos atípicas, y más de 4 personas por habitación no es físicamente razonable en habitaciones estándar; suele deberse a que la variable es un cociente agregado. Los definimos como constantes al inicio para que la decisión quede explícita y sea fácil de modificar."

### Celda 4 (markdown) — Sección "1. Carga del dataset (§3.1)"

- **Qué hace:** Anuncia la lectura del Excel con el motor `openpyxl` y recuerda que es el dataset agregado **por cliente** (no por reserva) del *Hotel Booking Demand Dataset*, con 83.590 clientes únicos del Hotel Lisboa.
- **Por qué se hace:** Aclara un punto conceptual importante: cada fila es un cliente con sus métricas agregadas, lo cual es justo lo que necesita una segmentación de clientes.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿La unidad de análisis es la reserva o el cliente?"* — "Es el cliente. Antonio et al. publicaron dos datasets: el famoso de reservas y este, agregado por cliente, con 83.590 clientes únicos. Para segmentar clientes nos interesa esta versión, porque cada fila ya resume el comportamiento de una persona: ingresos acumulados, noches, solicitudes especiales, etc."

### Celda 5 (código) — Lectura del Excel e inspección inicial

- **Qué hace:** `pd.read_excel(DATASET_PATH, engine='openpyxl')` carga el `.xlsx` en el DataFrame `df_raw` (se especifica `openpyxl` porque es el motor que pandas necesita para el formato `.xlsx` moderno). Después imprime dimensiones, memoria (`memory_usage(deep=True)` mide el tamaño real incluyendo cadenas), `head(3)` (vista previa), `dtypes` (tipo de cada columna) e `info()` (recuento de no-nulos por columna).
- **Por qué se hace:** Es la inspección básica obligada antes de tocar nada: confirmar que el fichero se carga entero, conocer los tipos (qué es numérico y qué es texto) y detectar a simple vista columnas con nulos.
- **Salida e interpretación:** **83.590 filas, 31 columnas, 52,15 MB** en memoria. En la vista previa se ven columnas clave: `ID`, `Nationality`, `Age`, `AverageLeadTime`, `LodgingRevenue`, `OtherRevenue`, `BookingsCanceled`, y las columnas `SR*` (Special Requests: solicitudes especiales binarias como `SRKingSizeBed` o `SRQuietRoom`). En los tipos: 5 columnas `object` (texto) y el resto numéricas. El `info()` revela que **`Age` tiene 79.811 no-nulos** sobre 83.590, es decir, ya se intuyen los ~3.800 nulos de edad (la salida de `info()` aparece truncada en el extracto, pero el detalle de nulos se confirma en la celda 7).
- **Si te preguntan…:** *"¿Qué son las columnas que empiezan por SR?"* — "Son *flags* binarios de *Special Requests*, solicitudes especiales del cliente: cama king-size, habitación tranquila, piso alto, cuna, etc. Valen 0 o 1. Son muy importantes en este TFM porque más adelante alimentan los *proxies* de preferencia de actividad: por ejemplo, pedir habitación tranquila apunta a un perfil cultura/relax."

### Celda 6 (markdown) — Sección "2. Análisis inicial de calidad (§3.2.1)"

- **Qué hace:** Anuncia el inventario previo a la limpieza: nulos por columna, cardinalidad de las categóricas e identificación de columnas tipo *flag* (binarias) que actuarán como discriminantes en el clustering del Notebook 03.
- **Por qué se hace:** Antes de limpiar hay que diagnosticar: cuántos nulos hay, qué categóricas tienen demasiados valores únicos para codificarse, y qué flags existen.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Qué entiendes por cardinalidad y por qué la miras?"* — "La cardinalidad es el número de valores únicos de una variable categórica. La miro porque condiciona la codificación: una variable con 4 categorías se puede pasar a one-hot encoding sin problema, pero una con decenas de miles de valores únicos, como un hash de nombre, no es codificable y solo sirve como identificador."

### Celda 7 (código) — Nulos, cardinalidad y detección de flags

- **Qué hace:** Tres bloques. (1) `df_raw.isnull().sum()` cuenta nulos por columna y se construye una tabla con el porcentaje, mostrando solo las columnas con nulos. (2) `select_dtypes(include=['object'])` selecciona las categóricas y `nunique()` cuenta sus valores únicos. (3) Recorre las columnas numéricas y, si tienen 5 o menos valores únicos (típico de un *flag*), imprime su `value_counts()` — el objetivo declarado era localizar posibles columnas de estado de cancelación.
- **Por qué se hace:** Cuantifica los tres problemas de calidad que luego se tratan: nulos (solo `Age`), categóricas inservibles para modelar (los hashes) y el inventario de flags binarios disponibles.
- **Salida e interpretación:** (1) Solo **`Age` tiene nulos: 3.779 (4,52 %)**. (2) Cardinalidad: `Nationality` 188 valores, `NameHash` 80.642, `DocIDHash` 76.993 (los hashes son casi únicos por cliente: son identificadores anonimizados, no variables), `DistributionChannel` 4 y `MarketSegment` 7. (3) Aparecen los 13 flags `SR*` con sus recuentos (p. ej. `SRKingSizeBed`: 29.481 unos; `SRQuietRoom`: 7.387; `SRNoAlcoholInMiniBar`: solo 10) y `BookingsNoShowed` (83.546 ceros, 36 unos, 7 doses, 1 tres). Nótese que `BookingsCanceled` no aparece en este listado porque tiene más de 5 valores únicos.
- **Si te preguntan…:** *"¿Solo el 4,5 % de nulos en todo el dataset? ¿Es creíble?"* — "Sí: el dataset viene ya curado de un PMS hotelero y agregado por los autores, así que la cobertura es excelente. El único hueco real es `Age`, con 3.779 nulos, un 4,52 %. Decidimos no imputar la edad con una media porque distorsionaría la distribución; la dejamos como NaN y no se usa como feature crítica del clustering."

### Celda 8 (markdown) — Sección "3. Exclusión de cancelaciones (§3.2.2, Paso 1)"

- **Qué hace:** Anuncia que se descartan los clientes con `BookingsCanceled > 0`, con la justificación metodológica: la segmentación se centra en el comportamiento *in-stay* (durante la estancia), no en intenciones previas, y las cancelaciones meterían ruido en las *features* de actividad. Anticipa una "eliminación esperada de aprox. 20.000 registros (24 %)".
- **Por qué se hace:** Un cliente que canceló no generó comportamiento observable en el hotel; sus ingresos y noches no reflejan preferencias reales de actividad.
- **Salida e interpretación:** Sin salida (es markdown). **Ojo a un matiz importante para la defensa:** la cifra "aprox. 20.000 (24 %)" que anticipa esta celda corresponde en realidad a la reducción TOTAL del notebook (20.039 registros), no solo a este paso: la celda 9 muestra que las cancelaciones por sí solas eliminan únicamente 118 registros, y el grueso (19.921) cae después por estancias de cero noches.
- **Si te preguntan…:** *"¿Por qué excluyes las cancelaciones en vez de usarlas como una variable más?"* — "Porque mi objetivo es segmentar por comportamiento durante la estancia para inferir preferencias de actividades. Un cliente que solo canceló no ha mostrado ese comportamiento: sus ingresos y noches son cero o no representativos. En otro problema, como predecir cancelaciones, esa variable sería justo el objetivo, pero aquí es ruido."

### Celda 9 (código) — Filtrado de clientes con cancelaciones

- **Qué hace:** Busca de forma robusta la columna de cancelaciones con `df_raw.columns.str.lower().str.contains('cancel')` (búsqueda insensible a mayúsculas, por si el nombre variara) y, si existe, filtra `df = df_raw[df_raw[cancel_column] == 0].copy()`. El `.copy()` crea una copia independiente para evitar el aviso `SettingWithCopyWarning` de pandas y no modificar `df_raw`. Imprime registros iniciales, restantes y eliminados.
- **Por qué se hace:** Materializa el Paso 1 del §3.2.2. La búsqueda dinámica de la columna hace el código defensivo, y conservar `df_raw` intacto permite calcular al final cuánto se eliminó en total.
- **Salida e interpretación:** De **83.590** registros se pasa a **83.472**: se eliminan solo **118 clientes (0,1 %)**. Es decir, en este dataset agregado por cliente casi nadie tiene `BookingsCanceled > 0` — muy distinto del dataset de reservas de los mismos autores, donde las cancelaciones rondan el 30-40 % de las filas. Hay que saber explicar esta diferencia con la expectativa de la celda 8.
- **Si te preguntan…:** *"En tu markdown esperabas eliminar ~20.000 registros por cancelaciones y solo eliminaste 118. ¿Cómo lo explicas?"* — "Es cierto, y es un matiz de redacción: el 24 % es la reducción total del notebook, no la de este paso. Como el dataset está agregado por cliente, solo 118 clientes registran cancelaciones; el grueso de la limpieza, 19.921 registros, cae después por ser clientes con cero noches de estancia, es decir, sin estancia efectiva. La suma de ambos pasos da los 20.039 eliminados, el 23,97 %."

### Celda 10 (markdown) — Sección "4. Tratamiento de valores atípicos (§3.2.2, Paso 4)"

- **Qué hace:** Anuncia el *capping* al percentil 99 de `LodgingRevenue` (P99 ≈ 1.740 €) y `OtherRevenue` (P99 ≈ 473 €), el cap fijo de 365 días para `AverageLeadTime`, la creación de `TotalRevenue = LodgingRevenue + OtherRevenue`, y que los ingresos negativos se eliminarían por ser errores de captura del PMS (*Property Management System*, el software de gestión del hotel).
- **Por qué se hace:** Los atípicos extremos (una suite de 9.682 €) distorsionarían la estandarización y el K-Means del Notebook 03, que es muy sensible a outliers porque minimiza distancias euclídeas al cuadrado.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Qué es la winsorización y por qué al percentil 99 y no eliminar los outliers?"* — "Winsorizar, o hacer *capping*, al percentil 99 significa que todo valor por encima del valor que deja debajo al 99 % de los datos se recorta a ese umbral, en vez de eliminarse la fila. Lo preferimos a eliminar porque esos clientes son reales y valiosos — un cliente de suite sigue siendo un cliente — pero su magnitud extrema distorsionaría el escalado y los centroides del K-Means. Así conservamos al cliente limitando su influencia."

### Celda 11 (código) — Capping de revenue, lead time, noches y ocupación

- **Qué hace:** Cuatro sub-bloques. **(4.1)** Crea `TotalRevenue = LodgingRevenue + OtherRevenue`; comprueba ingresos negativos; calcula los P99 con `quantile(0.99)` (el valor que deja por debajo al 99 % de los datos) y aplica `clip(upper=p99)`, que recorta todo lo que supere ese umbral. **(4.2)** Capa `AverageLeadTime` al tope fijo de 365 días con una asignación `df.loc[...]`. **(4.3)** Winsoriza `RoomNights` a su P99. **(4.4)** Crea `avg_persons_per_room = PersonsNights / RoomNights` y la capa a 4.
- **Por qué se hace:** Es el tratamiento de outliers del §3.2.2 (Paso 4): contener las colas extremas de las variables monetarias y de comportamiento sin perder clientes.
- **Salida e interpretación:** Cifras reales: rangos originales `LodgingRevenue` [0, 9.682,40 €], `OtherRevenue` [0, 7.730,25 €], `TotalRevenue` [0, 11.930,66 €]. **Cero ingresos negativos** (no se elimina nada por esa vía). **P99 LodgingRevenue = 1.740,00 €** (848 valores recortados) y **P99 OtherRevenue = 473,04 €** (835 recortados); `TotalRevenue` queda en [0, 2.213,04 €] (que es exactamente 1.740,00 + 473,04). `AverageLeadTime` iba de **−1 a 588 días**; se recortan **1.051 valores** a 365 (el −1 se conserva: es un valor centinela del dataset, no un error tratado aquí). `RoomNights` iba de 0 a 116 y se winsoriza a **8 noches** (su P99). `avg_persons_per_room` sale con rango [0,0, 14,5] y se capan **167 registros** a 4. Importante: en este punto aún existen filas con `RoomNights = 0`, por eso la división genera valores no válidos que reaparecen como NaN en la celda 13.
- **Si te preguntan…:** *"¿Por qué AverageLeadTime tiene un mínimo de −1 y lo dejas pasar?"* — "El −1 es un valor centinela del dataset original: los autores lo usan para clientes sin ese dato, igual que en `DaysSinceLastStay`. No es un outlier de magnitud, así que el cap superior de 365 días no le afecta, y preferimos no destruir esa semántica en la fase de limpieza; se tiene en cuenta después, en el feature engineering."

### Celda 12 (markdown) — Sección "5. Imputación de valores faltantes (§3.2.2, Paso 5)"

- **Qué hace:** Anuncia que las categóricas con NaN (`Nationality`, `DocIDHash`, `NameHash`) se imputarían con la etiqueta `'Unknown'`, preservando el registro sin introducir sesgo numérico, y recuerda que la cobertura del dataset en variables críticas es excelente.
- **Por qué se hace:** Imputar una categoría explícita "desconocido" es preferible a borrar filas o a inventar la moda: no se pierde información y el "no sabemos" queda codificado honestamente.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Por qué 'Unknown' y no la moda (el valor más frecuente)?"* — "Porque imputar con la moda inventaría información: asignaría la nacionalidad portuguesa, por ejemplo, a clientes de los que no sabemos nada, sesgando la distribución. Con la etiqueta 'Unknown' el dato faltante queda representado como lo que es: una categoría propia que el modelo puede tratar explícitamente."

### Celda 13 (código) — Imputación con 'Unknown' y recuento de NaN

- **Qué hace:** Para `Nationality` y luego para `DocIDHash` y `NameHash`, comprueba si hay nulos con `isnull().sum()` y, solo si los hay, aplica `fillna('Unknown')` e imprime cuántos imputó. Después cuenta los NaN restantes en todo el DataFrame.
- **Por qué se hace:** Es una imputación **defensiva**: el código está preparado por si el fichero trajera nulos en esas columnas, sin asumirlo.
- **Salida e interpretación:** No aparece ninguna línea de imputación, lo que significa que **ninguna de las tres columnas tenía NaN** en esta ejecución: no se imputó nada en la práctica. Quedan **23.678 NaN** en el dataset: **3.759 en `Age`** (los originales, menos los que cayeron con los 118 cancelados) y **19.919 en `avg_persons_per_room`**. Estos últimos son los generados en la celda 11 al dividir entre `RoomNights = 0` (0/0 da NaN): son exactamente las filas de cero noches que se eliminan en la celda 15.
- **Si te preguntan…:** *"Tu salida no muestra ninguna imputación. ¿Entonces para qué está esta celda?"* — "Es código defensivo: la regla del §3.2.2 prevé imputar categóricas con 'Unknown', y la celda la implementa de forma condicional. En esta ejecución concreta esas columnas no traían nulos, así que no se imputó nada, y la salida lo demuestra. Lo relevante de la salida es el diagnóstico: los 19.919 NaN de `avg_persons_per_room` delatan las filas con cero noches, que se eliminan en el paso siguiente."

### Celda 14 (markdown) — Sección "6. Registros inconsistentes (§3.2.2)"

- **Qué hace:** Anuncia la eliminación de estancias físicamente imposibles (cero noches: `PersonsNights == 0` o `RoomNights == 0`) y la decisión de **conservar** los nuevos clientes (`DaysSinceLastStay == -1`), porque son reservas válidas sin historial previo, no datos faltantes.
- **Por qué se hace:** Un cliente con cero noches no tiene estancia real que segmentar; en cambio, el −1 de "sin estancia anterior" es información válida (cliente nuevo).
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Cómo distingues un dato inconsistente de un valor centinela válido?"* — "Por su semántica de negocio. Cero noches con check-in es físicamente imposible para un cliente alojado, así que es inconsistencia y se elimina. En cambio, `DaysSinceLastStay = −1` es un código documentado del dataset que significa 'cliente sin estancia previa': es información válida sobre clientes nuevos y eliminarla sesgaría la muestra contra ellos."

### Celda 15 (código) — Eliminación de estancias con cero noches y sanity check

- **Qué hace:** Cuenta cuántas filas tienen `PersonsNights == 0` y `RoomNights == 0` y filtra quedándose solo con las que tienen ambas **> 0**. Después cuenta los clientes nuevos (`DaysSinceLastStay == -1`) que se conservan, y ejecuta un `assert` que verifica que todos los clientes restantes tienen `BookingsCheckedIn > 0` (si fallara, el notebook se detendría con error).
- **Por qué se hace:** Materializa la regla de inconsistencias y añade una verificación automática de integridad: tras quitar cancelados y cero-noches, todo cliente del dataset limpio debe haber hecho al menos un check-in.
- **Salida e interpretación:** **19.921 filas con `PersonsNights == 0`** y **19.919 con `RoomNights == 0`**; se eliminan **19.921 registros** (el filtro exige ambas condiciones, y las filas con `RoomNights == 0` están contenidas casi exactamente en las de `PersonsNights == 0`). Este es el **grueso de toda la limpieza** (~99 % de los 20.039 eliminados). Tras el filtro quedan **0 clientes con `DaysSinceLastStay == −1` (0,00 %)**: en la práctica, todos los "clientes nuevos sin historial" eran precisamente los de cero noches, así que la regla de conservación no retiene a nadie. El `assert` pasa: "Consistencia verificada".
- **Si te preguntan…:** *"¿No es mucho eliminar casi 20.000 clientes, un 24 % del dataset?"* — "Es un volumen grande pero justificado: son clientes sin ninguna noche de estancia, probablemente registros creados en el PMS sin estancia materializada. No tienen comportamiento *in-stay* que segmentar: su ADR, sus noches y su gasto serían cero o indefinidos, y meterían un clúster artificial de 'clientes vacíos'. Aun así conservamos el 76 % del dataset, 63.551 clientes, una muestra muy robusta para clustering."

### Celda 16 (markdown) — Sección "7. Variables derivadas (§3.2.2, Paso 6)"

- **Qué hace:** Anuncia la creación de las variables derivadas sobre los datos ya saneados: `adr` (*Average Daily Rate*, ingreso de alojamiento por noche) y `avg_persons_per_room` (composición típica de la reserva), recordando que `TotalRevenue` ya se creó en la sección 4. Señala que estas tres variables alimentan el *feature engineering* del Notebook 02.
- **Por qué se hace:** Los ingresos absolutos no son comparables entre clientes con estancias de distinta duración; el ADR normaliza por noche y la ratio personas/habitación describe la composición del grupo.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Qué aporta el ADR que no aporte LodgingRevenue?"* — "El ADR es ingreso de alojamiento dividido por noches: mide el nivel de gasto por noche, es decir, la categoría del cliente, independientemente de cuánto tiempo se quedó. Dos clientes con 600 € de ingreso son muy distintos si uno estuvo 2 noches a 300 €/noche y otro 6 noches a 100 €/noche. Para inferir el perfil GASTRO, por ejemplo, esa distinción es clave."

### Celda 17 (código) — Creación de `adr` y recálculo de `avg_persons_per_room`

- **Qué hace:** Calcula `adr = LodgingRevenue / RoomNights` y **recalcula** `avg_persons_per_room = PersonsNights / RoomNights` (ahora sin divisiones por cero, porque las filas de cero noches ya no existen). Incluye un "salvavidas": si el ADR máximo supera 1.000 €, se winsoriza al P99 con `clip(upper=adr_p99)`. Finalmente cuenta los clientes con ADR > 500 €.
- **Por qué se hace:** El ADR hereda la cola extrema que el capping de `LodgingRevenue` (a 1.740 €) no elimina del todo cuando las estancias son de 1 noche (1.740 €/1 noche = ADR 1.740 €), de ahí la segunda winsorización específica.
- **Salida e interpretación:** `adr` con rango [0, 1.740 €] y **mediana 108,00 €**; como 1.740 > 1.000, se activa el salvavidas y el ADR se winsoriza al **P99 = 459,45 €**; tras ello hay **0 clientes con ADR > 500 € (0,00 %)**. `avg_persons_per_room` queda con rango [0,25, 14,50] y **mediana 2,00** (el cliente típico viaja en pareja). **Matiz para la defensa:** al recalcular la columna desde cero, el cap a 4 personas aplicado en la celda 11 queda sobrescrito — por eso el `describe` de la celda 19 muestra un máximo de 14,5 y no de 4. Conviene saberlo y reconocerlo si lo detectan.
- **Si te preguntan…:** *"En tu resumen dices que avg_persons_per_room se capa a 4, pero el describe final muestra un máximo de 14,5. ¿Qué ha pasado?"* — "Buena observación: el cap a 4 se aplicó en la sección 4, pero en esta celda la variable se recalcula desde `PersonsNights/RoomNights` ya sin las filas de cero noches, y ese recálculo no reaplica el cap, por eso el máximo final es 14,5. Afecta a un puñado de casos extremos (con el dataset anterior eran 167 registros) y la mediana se mantiene en 2. Es una mejora pendiente identificada: reaplicar el cap tras el recálculo, y de hecho el bloque de composición del Notebook 02 vuelve a tratar esta variable."

### Celda 18 (markdown) — Sección "8. Estadísticas post-limpieza (§3.2.3)"

- **Qué hace:** Anuncia el resumen descriptivo del dataset resultante: 63.551 clientes, 34 columnas (31 originales + 3 derivadas: `TotalRevenue`, `adr`, `avg_persons_per_room`), estadísticos clave y distribución por canal y segmento de mercado.
- **Por qué se hace:** Tras limpiar hay que validar el resultado con números: es la "foto" final que se cita en el §3.2.3 de la memoria.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Por qué pasan de 31 a 34 columnas si estás limpiando, no creando?"* — "Porque la fase de limpieza incluye el Paso 6 del §3.2.2: crear las tres variables derivadas básicas — `TotalRevenue`, `adr` y `avg_persons_per_room` — que ya requieren los datos saneados para calcularse bien. El feature engineering completo, con los 50 features en 8 bloques, llega en el Notebook 02; aquí solo se derivan las tres magnitudes elementales."

### Celda 19 (código) — Estadísticas descriptivas del dataset limpio

- **Qué hace:** Imprime filas finales, eliminados totales y columnas; `describe()` de 9 variables clave (media, desviación, cuartiles, mínimo y máximo); `value_counts()` de `DistributionChannel` y `MarketSegment`; top 10 nacionalidades con porcentajes; top 10 solicitudes especiales (sumando los flags `SR*`); y un resumen de bookings (total y media por cliente).
- **Por qué se hace:** Verificación cuantitativa final y generación de las cifras descriptivas que aparecen en la memoria.
- **Salida e interpretación:** **63.551 filas finales; 20.039 eliminados (23,97 %); 34 columnas.** Del `describe`: `AverageLeadTime` media **85,6 días** (mediana 58, máx 365); `TotalRevenue` media **466,69 €** (máx 2.213,04 €); `adr` media **127,15 €**, mediana 108 €, máx 459,45 €; `RoomNights` media 3,04 (máx 8); `avg_persons_per_room` mediana 2 (máx 14,5); `Age` media 47,3 con **60.641 valores** (quedan 2.910 NaN) y rango llamativo [−11, 114] — edades imposibles que este notebook no corrige; `BookingsCanceled` todo ceros (confirma el filtro). Canales: **Travel Agent/Operator 52.243** (≈82 %), Direct 8.532, Corporate 2.287, Electronic Distribution 489. Segmentos: Other 35.714, Travel Agent/Operator 9.283, Direct 8.161, Groups 7.860, Corporate 1.918, Complementary 391, Aviation 224. Nacionalidades: **PRT 14,93 %**, FRA 14,76 %, DEU 12,43 %, GBR 10,33 %, ESP 6,19 %. Solicitudes: **KingSizeBed 22.101 (34,78 %)**, TwinBed 8.693 (13,68 %), QuietRoom 5.527 (8,70 %), HighFloor 2.841 (4,47 %). Bookings: 65.578 check-ins (media 1,03 por cliente), 0 cancelados, 31 no-shows.
- **Si te preguntan…:** *"Veo edades de −11 y 114 años en tu describe. ¿Por qué no las tratas?"* — "Es correcto: `Age` conserva valores implausibles, como −11 o 114 años, además de 2.910 nulos. Decidimos no recortar la edad en esta fase porque no es una variable estructural del clustering — los features del Notebook 02 se construyen sobre comportamiento: RFM, antelación, composición y solicitudes — y preferimos no manipular una variable demográfica que solo se usa de forma descriptiva. Es una limitación documentada del dato de origen."

### Celda 20 (markdown) — Sección "9. Visualizaciones de verificación"

- **Qué hace:** Anuncia una cuadrícula de distribuciones para confirmar visualmente que el capping al P99 eliminó las colas extremas y que las variables principales (`adr`, `AverageLeadTime`, `RoomNights`, `Age`) conservan formas plausibles. Se presenta como control de calidad antes del Notebook 02.
- **Por qué se hace:** Las estadísticas numéricas pueden ocultar formas raras (bimodalidades, picos artificiales); un histograma las delata de un vistazo.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Qué buscabas comprobar visualmente que no te diera ya el describe?"* — "La forma de las distribuciones. El describe me da cuartiles y extremos, pero no me dice si el capping creó un pico artificial en el umbral o si una variable quedó con una forma implausible. Los histogramas confirman que las colas extremas desaparecieron y que las distribuciones siguen teniendo formas razonables para un hotel urbano."

### Celda 21 (código) — Figura 3×3 de distribuciones post-limpieza

- **Qué hace:** Construye con `fig.add_gridspec(3, 3)` una figura de 9 paneles: (1) histograma del ADR con su mediana marcada con `axvline` en línea discontinua, (2) histograma del *lead time*, (3) histograma de `RoomNights`, (4) histograma de `Age` (con `dropna()` para ignorar nulos), (5) barras horizontales del top 10 de nacionalidades, (6) barras de canales de distribución con el valor rotulado encima de cada barra, (7) barras de segmentos de mercado, (8) top 10 de solicitudes especiales, y (9) totales de reservas por tipo (check-in en verde, canceladas en rojo, no-show en gris). Guarda la figura con `plt.savefig(..., dpi=300, bbox_inches='tight')` en `reports/figs/`.
- **Por qué se hace:** Reúne en una sola figura el control de calidad visual completo y la persiste a 300 ppp, calidad de imprenta, para poder citarla en la memoria.
- **Salida e interpretación:** Imprime "Figura guardada: `../reports/figs/01_distributions_post_cleaning.png`" y genera una figura de 9 ejes (en el extracto consta como imagen generada, sin contenido visual incluido). Lo que se puede afirmar de ella es lo que el código dibuja con los datos ya descritos: medianas de ADR 108 €, *lead time* 58 días, 3 noches, 47 años, y los rankings de nacionalidades, canales, segmentos y solicitudes de la celda 19.
- **Si te preguntan…:** *"¿Qué se ve en esa figura y para qué la usas en la memoria?"* — "Son nueve paneles: cuatro histogramas de las variables continuas clave con su mediana marcada, y cinco gráficos de barras con la composición del dataset: nacionalidades, canales, segmentos, solicitudes especiales y tipos de reserva. En la memoria sirve como evidencia visual de que tras el capping no quedan colas extremas y de que el dataset limpio mantiene distribuciones plausibles antes del feature engineering."

### Celda 22 (markdown) — Sección "10. Persistencia del dataset limpio"

- **Qué hace:** Anuncia el guardado del DataFrame como `data/processed/hotel_cleaned.csv` y de los parámetros de limpieza (recuentos, transformaciones, semilla) como `data/processed/cleaning_metadata.json`, para trazabilidad y reproducibilidad del Notebook 02.
- **Por qué se hace:** Desacopla los notebooks: el 02 lee el CSV sin re-ejecutar la limpieza, y el JSON deja constancia auditable de qué se hizo y con qué umbrales.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Por qué guardas un JSON de metadata además del CSV?"* — "Por trazabilidad: el CSV contiene los datos, pero no cuenta su historia. El JSON registra cuántas filas se eliminaron y por qué regla, los umbrales exactos de winsorización — el P99 de 1.740 € de LodgingRevenue, por ejemplo —, la semilla y el timestamp. Cualquier resultado de los notebooks siguientes se puede auditar contra ese fichero."

### Celda 23 (código) — Guardado del CSV y de la metadata JSON

- **Qué hace:** `df.to_csv(output_path, index=False, encoding='utf-8')` guarda el dataset limpio (sin la columna de índice). Después construye un diccionario `metadata` con: timestamp (`datetime.now().isoformat()`), fuente del dataset, semilla, recuentos (filas originales, finales, eliminadas, porcentaje), exclusiones (ingresos negativos, cero noches), transformaciones con sus umbrales exactos (P99 de revenues, cap de lead time, P99 de RoomNights, cap de personas/habitación), flags de imputación, lista de columnas, columnas derivadas detectadas dinámicamente (comparando con `df_raw.columns`) y estadísticos de resumen. Lo serializa con `json.dump(..., indent=2, ensure_ascii=False)`.
- **Por qué se hace:** Es la materialización del principio de reproducibilidad: los productos del notebook quedan versionables y auditables.
- **Salida e interpretación:** `hotel_cleaned.csv` ocupa **15,60 MB** con **63.551 filas × 34 columnas**; `cleaning_metadata.json` ocupa **2,11 KB**. Coincide exactamente con lo anunciado en la portada del notebook.
- **Si te preguntan…:** *"¿Por qué CSV y no un formato binario como parquet?"* — "Por simplicidad e inspección: con 63.551 filas y 15,6 MB, el CSV se carga en menos de un segundo y se puede abrir con cualquier herramienta para revisarlo, lo que facilita la transparencia del TFM. Parquet sería más eficiente con volúmenes mayores, pero aquí la legibilidad y la portabilidad pesan más que el rendimiento."

### Celda 24 (markdown) — Sección "11. Resumen ejecutivo"

- **Qué hace:** Anuncia la recapitulación final: registros conservados (63.551), transformaciones aplicadas y referencia a los ficheros generados que sirven de entrada al Notebook 02 (*Feature Engineering*).
- **Por qué se hace:** Cierra el notebook con una vista de conjunto que se puede leer sin ejecutar nada.
- **Salida e interpretación:** Sin salida (es markdown).
- **Si te preguntan…:** *"¿Qué le entrega exactamente este notebook al siguiente?"* — "Tres artefactos: el dataset limpio `hotel_cleaned.csv` con 63.551 clientes y 34 columnas, la metadata de limpieza en JSON con todos los umbrales y recuentos, y la figura de verificación de distribuciones. El Notebook 02 parte del CSV para construir los 50 features en 8 bloques y los cuatro proxies de actividad."

### Celda 25 (código) — Resumen ejecutivo impreso

- **Qué hace:** Recalcula las cifras clave (originales, finales, eliminados, porcentaje), agrega las solicitudes especiales (`df[sr_cols].sum().sum()` para el total y `(df[sr_cols].sum(axis=1) > 0).sum()` para clientes con al menos una), obtiene la nacionalidad principal, e imprime un informe formateado con: dataset original, dataset limpio, las 5 transformaciones aplicadas, los outputs generados, estadísticas clave y el siguiente paso del pipeline.
- **Por qué se hace:** Es el "cierre de acta" del notebook: todas las cifras de la memoria del TFM relativas a la limpieza salen de aquí.
- **Salida e interpretación:** Cifras finales: **83.590 → 63.551 filas (20.039 eliminados, 23,97 %; retención 76,0 %)**; 34 columnas; **2.910 NaN restantes** (todos en `Age`, como mostró el describe de la celda 19). Umbrales: LodgingRevenue P99 = 1.740,00 €; OtherRevenue P99 = 473,04 €; lead time cap 365 días; RoomNights P99 = 8 noches; cap 4 personas/habitación; 0 ingresos negativos; **19.921 registros de cero noches eliminados**. Estadísticas: lead time medio 85,6 días (mediana 58), ADR medio 127,15 € (mediana 108 €), estancia media 3,0 noches, edad media 47,3 años, 65.578 check-ins, 0 cancelaciones, nacionalidad principal PRT (14,9 %), y **40.461 solicitudes especiales repartidas en 33.457 clientes (52,6 % con al menos una)**. **Matiz:** el bloque "1. Exclusión de cancelaciones" imprime "Eliminados: 20.039" porque usa la variable del total eliminado; el desglose real es 118 por cancelaciones + 19.921 por cero noches (apartado 4 del propio resumen).
- **Si te preguntan…:** *"Resume en una frase qué garantiza este notebook de cara al clustering."* — "Garantiza que el clustering del Notebook 03 trabaje solo con clientes con estancia real — 63.551, el 76 % del original —, sin cancelaciones ni estancias de cero noches, con los atípicos monetarios y de antelación contenidos al percentil 99, y con todo el proceso documentado en una metadata JSON reproducible con semilla 42."

---

## Cifras clave para memorizar

| Cifra | Qué significa | Dónde sale |
|---|---|---|
| **83.590** | Filas (clientes) del dataset original; 31 columnas, 52,15 MB | Celda 5 |
| **3.779 (4,52 %)** | NaN en `Age`, única columna con nulos en bruto | Celda 7 |
| **188 / 4 / 7** | Valores únicos de `Nationality` / `DistributionChannel` / `MarketSegment` | Celda 7 |
| **118 (0,1 %)** | Clientes eliminados por tener `BookingsCanceled > 0` | Celda 9 |
| **1.740,00 €** | P99 de `LodgingRevenue` (umbral de winsorización; 848 valores recortados) | Celda 11 |
| **473,04 €** | P99 de `OtherRevenue` (835 valores recortados) | Celda 11 |
| **365 días / 1.051** | Cap del `AverageLeadTime` y nº de valores recortados (máx. original: 588) | Celda 11 |
| **8 noches** | P99 de `RoomNights` (umbral de winsorización; máx. original: 116) | Celda 11 |
| **19.921** | Registros eliminados por estancias de cero noches (el grueso de la limpieza) | Celda 15 |
| **459,45 €** | P99 al que se winsoriza el ADR (salvavidas al detectar ADR > 1.000 €) | Celda 17 |
| **108,00 € / 127,15 €** | Mediana / media del ADR del dataset limpio | Celdas 17 y 19/25 |
| **63.551 / 34** | Filas y columnas del dataset limpio (retención 76,0 %) | Celdas 19, 23 y 25 |
| **20.039 (23,97 %)** | Total eliminado = 118 cancelaciones + 19.921 cero noches | Celdas 19 y 25 |
| **85,6 días (mediana 58)** | Lead time medio del dataset limpio | Celdas 19 y 25 |
| **3,0 noches / 47,3 años** | Estancia media y edad media del cliente limpio | Celdas 19 y 25 |
| **PRT 14,93 %, FRA 14,76 %, DEU 12,43 %** | Top 3 de nacionalidades | Celda 19 |
| **52.243 (~82 %)** | Clientes del canal Travel Agent/Operator (canal dominante) | Celda 19 |
| **34,78 %** | Clientes que piden cama king-size (solicitud especial más común) | Celda 19 |
| **52,6 %** | Clientes con al menos una solicitud especial (33.457 de 63.551; 40.461 solicitudes) | Celda 25 |
| **2.910** | NaN restantes al final (todos en `Age`) | Celdas 19 y 25 |
| **42** | Semilla fija de reproducibilidad de todo el pipeline | Celdas 1 y 3 |

---

## Resumen en 60 segundos

"Este notebook prepara el dataset Hotel Lisboa de Antonio, Almeida y Nunes, 2020, para la segmentación: parto de 83.590 clientes y 31 columnas leídos del Excel original. El diagnóstico de calidad muestra una cobertura excelente: solo `Age` tiene nulos, un 4,5 %. Aplico cuatro reglas del §3.2: primero excluyo los 118 clientes con cancelaciones, porque busco comportamiento durante la estancia; segundo, winsorizo al percentil 99 las variables monetarias — 1.740 € en alojamiento, 473 € en otros ingresos — y capo el lead time a 365 días, para que los extremos no distorsionen el K-Means; tercero, elimino 19.921 registros con cero noches, que es el grueso de la limpieza; y cuarto, creo tres variables derivadas: `TotalRevenue`, el ADR — mediana 108 € — y personas por habitación, mediana 2. El resultado son 63.551 clientes, el 76 % del original, con 34 columnas, guardados en CSV junto a una metadata JSON con todos los umbrales, listos para el feature engineering del Notebook 02."
