# Visión global del pipeline y preparación de la reunión

Documento de síntesis para la defensa oral del TFM "Segmentación de clientes hoteleros con inferencia de preferencias de actividades" (Andrea Barbato, junio 2025). Todo lo que aparece aquí sale de las cuatro guías celda a celda (`guia_01` a `guia_04`) y del README del proyecto.

---

## El pipeline en un párrafo (elevator pitch de 30 segundos)

"Mi TFM segmenta los clientes de un hotel urbano de Lisboa y, para cada segmento, infiere qué actividades preferirían: cultura y relax, vida nocturna, gastronomía o aire libre. Parto del dataset público de Antonio, Almeida y Nunes de 2020, con 83.590 clientes, y lo proceso en un pipeline de cuatro notebooks: el primero limpia los datos y deja 63.551 clientes con estancia real; el segundo construye 50 variables en 8 bloques, incluidos cuatro scores proxy de actividad anclados en la literatura turística; el tercero reduce con PCA a 30 componentes, compara K-means, GMM y HDBSCAN, y selecciona K-means con k=5 por consenso de métricas y estabilidad bootstrap; y el cuarto traduce los cinco clusters en perfiles de negocio: desde las parejas gastronómicas, que son el 55 %, hasta un nicho de familias con perfil outdoor del 0,9 %. Todo es reproducible con semilla 42 y cada notebook deja metadatos JSON auditables."

---

## Mapa del pipeline

Los cuatro notebooks se ejecutan en orden; cada uno lee los artefactos del anterior.

```
data/raw/HotelCustomersDataset.xlsx  (Kaggle: 83.590 clientes × 31 columnas)
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ NB 01 — Carga y limpieza                                        │
│ Excluye 118 cancelaciones + 19.921 estancias de cero noches;    │
│ winsoriza al P99 (revenue, RoomNights), capa lead time a 365 d; │
│ crea TotalRevenue, adr, avg_persons_per_room                    │
└─────────────────────────────────────────────────────────────────┘
        │  hotel_cleaned.csv (63.551 × 34)
        │  cleaning_metadata.json
        │  figura 01_distributions_post_cleaning.png
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ NB 02 — Ingeniería de variables                                 │
│ 50 features en 8 bloques (RFM, temporal, composición, 13 SR,    │
│ canal, segmento, región, 4 scores proxy CR/NS/GASTRO/OUT);      │
│ estandariza con StandardScaler (z-score)                        │
└─────────────────────────────────────────────────────────────────┘
        │  hotel_features.csv (sin escalar, 20,04 MB)
        │  hotel_features_scaled.csv (z-score, 59,02 MB)
        │  features_metadata.json (pesos del sistema proxy)
        │  figura 02_proxy_scores_distribution.png
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ NB 03 — Clustering y segmentación                               │
│ PCA(30) con 91,11 % de varianza; barrido K-means k∈[3..8];      │
│ validación con GMM y HDBSCAN; k=5 por ranking compuesto;        │
│ bootstrap 50 iteraciones (ARI); perfiles y recomendaciones      │
└─────────────────────────────────────────────────────────────────┘
        │  kmeans_model_k4.pkl y kmeans_model_k5.pkl
        │  cluster_labels_k4.csv y cluster_labels_k5.csv
        │  clustering_metadata_k{4,5}.json
        │  segment_profiles_k{4,5}.csv, segment_recommendations_k{4,5}.csv
        │  5 figuras 03_*.png (proyecciones, selección de k, radar, tamaños)
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ NB 04 — Perfilado de clusters                                   │
│ Inner join features + etiquetas por ID; prevalencia de SR,      │
│ geografía y canal por cluster; t-SNE 2D (muestra 10.000) y      │
│ heatmap z-score de perfiles                                     │
└─────────────────────────────────────────────────────────────────┘
        │  3 tablas: 04_special_requests / 04_geography / 04_channels _by_cluster.csv
        │  3 figuras: 04_special_requests_heatmap, 04_cluster_profiles_heatmap,
        │             04_tsne_2d_clusters (.png)
        ▼
   Capítulo 5 (Resultados) de la memoria
```

Claves de conexión entre notebooks:
- **01 → 02:** `hotel_cleaned.csv` (63.551 × 34). El 02 valida con *fail fast* que el fichero existe antes de construir nada.
- **02 → 03:** la matriz escalada entra al clustering; la matriz sin escalar sirve para interpretar perfiles en euros y noches.
- **03 → 04:** las etiquetas `cluster_labels_k5.csv` se cruzan con las features mediante un inner join por `ID`; si las versiones no casaran, el recuento bajaría de 63.551 y se detectaría al instante.
- Semilla 42 fija en los cuatro notebooks y cada uno deja su JSON de metadatos (trazabilidad).

---

## Las 10 cifras que hay que saberse de memoria

| Cifra | Significado | Notebook |
|---|---|---|
| **83.590** | Clientes del dataset original de Kaggle (31 columnas) | NB 01 |
| **63.551** | Clientes del dataset limpio (34 columnas, retención del 76,0 %; se eliminan 20.039, el 23,97 %) | NB 01 |
| **19.921** | Registros eliminados por estancias de cero noches: el grueso de la limpieza (las cancelaciones solo quitan 118) | NB 01 |
| **50 / 8** | Features finales para el clustering, organizadas en 8 bloques (4+4+5+13+4+7+9+4) | NB 02 |
| **54,64 %** | Clientes con GASTRO como categoría proxy dominante antes del clustering (NS 36,65 %, CR 5,07 %, OUT 3,63 %) | NB 02 |
| **30 / 91,11 %** | Componentes PCA usados para el clustering y varianza retenida | NB 03 |
| **k=5 / 0,181 / 1,822** | k seleccionado, con silueta 0,181 y Davies-Bouldin 1,822 (k=4: silueta 0,184, DB 2,139; k=5 gana el ranking compuesto 0,867 vs 0,755) | NB 03 |
| **ARI 0,972** | Estabilidad bootstrap (50 iteraciones) del modelo k=5 con la implementación corregida; k=4 da 0,999. La memoria cita 0,934 vs 0,0002 de la implementación previa | NB 03 |
| **55,1 % (35.038)** | Segmento 1, el mayoritario: parejas al 99,2 %, perfil GASTRO (0,531), agencia al 99,7 % | NB 03/04 |
| **0,9 % (598)** | Segmento 3, el nicho: familias con cuna en el 100 % de los casos, único con perfil OUT (0,519) | NB 03/04 |

Cifras de apoyo que conviene tener a mano: ADR mediano 108 € y medio 127,15 €; 97,8 % de clientes con una sola estancia; 52,6 % con al menos una solicitud especial; canal Travel Agent/Operator con 52.243 clientes (~82 %); semilla 42.

---

## Decisiones metodológicas que seguro preguntan

### 1. Excluir a los clientes con cancelaciones
- **La decisión:** se eliminan los 118 clientes con `BookingsCanceled > 0` (NB 01).
- **Por qué:** el objetivo es segmentar por comportamiento *durante la estancia* para inferir preferencias de actividad; quien solo canceló no generó ese comportamiento.
- **Respuesta modelo:** "Mi segmentación se basa en lo que el cliente hace en el hotel: cuánto gasta por noche, cuántas noches se queda, qué pide. Un cliente que canceló no tiene ese comportamiento observable, así que sería ruido. Ojo: en este dataset agregado por cliente solo son 118 personas; el grueso de la limpieza, casi 20.000 registros, cae por ser estancias de cero noches, que tampoco tienen comportamiento que segmentar."

### 2. Capping (winsorización) al percentil 99 en vez de eliminar outliers
- **La decisión:** `LodgingRevenue` se recorta a 1.740 €, `OtherRevenue` a 473,04 €, `RoomNights` a 8 noches, el ADR a 459,45 €, y el lead time a un tope fijo de 365 días.
- **Por qué:** K-means minimiza distancias euclídeas al cuadrado y es muy sensible a extremos; un cliente de suite de 9.682 € distorsionaría el escalado y los centroides.
- **Respuesta modelo:** "Winsorizar significa recortar todo lo que supera el percentil 99 a ese umbral, en vez de borrar la fila. Lo prefiero a eliminar porque esos clientes son reales y valiosos —un cliente de suite sigue siendo un cliente—, pero su magnitud extrema dominaría la estandarización y los centroides del K-means. Así conservo al cliente limitando su influencia."

### 3. Imputar categóricas con 'Unknown' y no tocar la edad
- **La decisión:** las categóricas con nulos se imputarían con la etiqueta 'Unknown' (código defensivo: en esta ejecución no hizo falta); `Age` se deja con sus 2.910 NaN finales y sus valores implausibles.
- **Por qué:** imputar con la moda inventaría información y sesgaría la distribución; la edad no es una feature del clustering, solo descriptiva.
- **Respuesta modelo:** "Con la moda asignaría, por ejemplo, nacionalidad portuguesa a gente de la que no sé nada. La etiqueta 'Unknown' codifica honestamente el 'no sabemos'. Y la edad la dejo sin manipular porque no entra en el clustering: la segmentación se construye sobre comportamiento, no sobre demografía."

### 4. Scores proxy con pesos heurísticos
- **La decisión:** cuatro scores en [0, 1] (CR, NS, GASTRO, OUT) como sumas ponderadas de señales observables, con pesos definidos por el autor y encuadrados en la literatura (Cohen, Plog, Kastenholz, Frochot).
- **Por qué:** el dataset no trae ninguna etiqueta de preferencia de actividad; el sistema proxy es la propuesta metodológica para inferirla de señales indirectas.
- **Respuesta modelo:** "Los pesos son una heurística experta anclada en las tipologías turísticas clásicas, y lo declaro de forma explícita: el propio código marca el peso de la cuna en el score Outdoor como la decisión más débil del sistema. La mitigación es doble: transparencia total, con los pesos serializados en un JSON, y validación posterior, porque el perfilado del Notebook 04 contrasta si los clusters son coherentes con lo que los scores predicen. Y ningún par de scores se correlaciona por encima de 0,67, así que los cuatro miden cosas distintas."

### 5. StandardScaler (z-score) y PCA a 30 componentes
- **La decisión:** estandarizar las 50 features y reducir con PCA a 30 componentes, que retienen el 91,11 % de la varianza; el clustering se hace en ese espacio.
- **Por qué:** sin escalar, una variable de rango grande dominaría a los binarios 0/1; y en 50 dimensiones las distancias euclídeas pierden contraste (maldición de la dimensionalidad), además de la redundancia entre features correlacionadas.
- **Respuesta modelo:** "El z-score pone todas las variables en pie de igualdad antes de calcular distancias. Y el PCA comprime 50 dimensiones en 30 reteniendo el 91 % de la varianza: es el codo razonable entre compresión e información, elimina ruido y absorbe la redundancia lineal de los dummies one-hot, que mantengo completos porque hacen los centroides interpretables."

### 6. K-means como algoritmo final, con GMM y HDBSCAN como validación, y k=5
- **La decisión:** barrido K-means k∈[3..8] con cuatro métricas; GMM y HDBSCAN como triangulación; k=5 por ranking compuesto (0,867) y estabilidad.
- **Por qué:** GMM no mejoró (BIC sin codo, siluetas peores: 0,146 frente a 0,181 en k=5) y HDBSCAN fragmentó en 46 micro-clusters con un 16,6 % de ruido, inservible para negocio. k=4 gana por décimas en silueta (0,184 vs 0,181) pero k=5 mejora claramente el Davies-Bouldin (1,822 vs 2,139) y separa un quinto segmento con sentido de negocio.
- **Respuesta modelo:** "No me casé con K-means a ciegas: lo contrasté con un modelo probabilístico y con uno de densidad. GMM no aportó estructura adicional y HDBSCAN, aunque da mejor silueta, expulsa como ruido a uno de cada seis clientes y produce 46 segmentos inaccionables. Y elijo k=5 porque, con siluetas casi empatadas, gana en Davies-Bouldin y en el ranking compuesto, y hace emerger el segmento de grupos de alto gasto que con k=4 quedaba diluido."

### 7. Validación con métricas internas más estabilidad bootstrap
- **La decisión:** silueta, Davies-Bouldin, Calinski-Harabasz e inercia en el barrido, más 50 remuestreos bootstrap con ARI como criterio de estabilidad.
- **Por qué:** sin etiquetas reales no hay validación externa posible; ninguna métrica interna es perfecta por sí sola, y la estabilidad mide algo complementario: si la partición se reproduce cuando los datos cambian ligeramente.
- **Respuesta modelo:** "Como no tengo verdad terreno, combino dos familias de evidencia: la geometría de la partición, con tres métricas internas que normalizo y promedio en un ranking compuesto, y la robustez, reentrenando el modelo 50 veces sobre remuestreos y midiendo con el ARI si cada cliente cae en el mismo grupo. Ambos k dan ARI por encima de 0,97: estabilidad excelente."

### 8. Limitaciones reconocidas del enfoque
- **Respuesta modelo:** "Soy consciente de tres limitaciones principales. Una: los pesos de los scores proxy son heurísticos, no medidos empíricamente, aunque están declarados y serializados. Dos: la silueta del modelo final, 0,18, es modesta: los segmentos son regiones que se tocan, no islas; lo compenso con el consenso de métricas y la estabilidad. Y tres: hay variables degeneradas tras la limpieza, como la tasa de cancelación, constante a cero, o la frecuencia, casi constante porque el 97,8 % son clientes de una sola visita; las mantengo por trazabilidad con la memoria pero su aporte es nulo y lo reconozco."

---

## 15 preguntas probables del tribunal con respuesta modelo

**1. ¿Cuál es el objetivo de su TFM en una frase?**
"Segmentar a los clientes de un hotel urbano de Lisboa a partir de su comportamiento de reserva y estancia, e inferir para cada segmento sus preferencias de actividades —cultura, ocio nocturno, gastronomía o aire libre— para poder recomendarles actividades concretas de la ciudad."

**2. ¿Qué dataset usa y por qué ese?**
"El dataset *Hotel Booking Demand* de Antonio, Almeida y Nunes, de 2020, en su versión agregada por cliente: 83.590 clientes únicos de un hotel de Lisboa, con reservas de 2015 a 2018. Lo elegí porque está a nivel de cliente, no de reserva, y trae 13 solicitudes especiales desagregadas, que son la materia prima para inferir preferencias; el dataset clásico de reservas de Kaggle no tiene ese detalle."

**3. ¿Por qué elimina casi el 24 % de los datos en la limpieza?**
"Porque son clientes sin estancia efectiva: 118 con cancelaciones y 19.921 con cero noches, probablemente registros del sistema de gestión sin estancia materializada. No tienen comportamiento que segmentar y formarían un cluster artificial de clientes vacíos. Aun así me quedo con 63.551 clientes, el 76 % del original, una muestra muy robusta para clustering."

**4. ¿Qué es el ADR y por qué le da tanta importancia?**
"Es el Average Daily Rate: el ingreso de alojamiento dividido por las noches, o sea, el gasto por noche. Normaliza estancias de distinta duración: dos clientes con 600 euros de ingreso son muy distintos si uno estuvo dos noches a 300 y otro seis a 100. En mi dataset la mediana es de 108 euros y la media de 127, y es una señal clave del score gastronómico."

**5. ¿Qué son exactamente los scores proxy de actividad?**
"Son variables sustitutas: no observo la preferencia real del cliente por la gastronomía, pero sí observo señales correlacionadas con ella, como tarifa alta, viajar en pareja o pedir cama king. Combino esas señales en cuatro scores ponderados entre 0 y 1 —Cultura-Relax, Nightlife-Social, Gastronomía y Outdoor— con pesos anclados en la literatura de tipologías turísticas."

**6. ¿Por qué hace el clustering sobre datos escalados pero interpreta sobre datos sin escalar?**
"Porque la distancia euclídea del K-means exige que todas las variables estén en la misma escala: sin estandarizar, una variable de rango grande aplastaría a los flags binarios. Pero a la hora de describir los segmentos, decir 'ADR medio de 117 euros' es legible y '0,3 desviaciones típicas' no, así que guardo las dos versiones de la matriz."

**7. ¿Por qué 30 componentes de PCA?**
"Porque retienen el 91,11 % de la varianza de las 50 features originales: es el codo razonable entre compresión e información. Además, reducir dimensión mejora el comportamiento de la distancia euclídea, elimina ruido y absorbe la redundancia lineal entre features correlacionadas, como los dummies one-hot completos."

**8. ¿Por qué K-means y no un método más sofisticado?**
"Lo comparé con dos paradigmas distintos: GMM, que es la generalización probabilística con clusters elípticos, y HDBSCAN, que es por densidad y no fija k. GMM dio siluetas peores y un BIC que decrecía sin codo, y HDBSCAN fragmentó en 46 micro-clusters expulsando al 16,6 % como ruido. Para este problema, la partición compacta e interpretable de K-means resultó ser la mejor opción de negocio."

**9. ¿Por qué k=5 y no k=4, si k=4 tiene mejor silueta?**
"La diferencia en silueta es mínima, 0,184 contra 0,181, mientras que k=5 mejora claramente el Davies-Bouldin, 1,82 frente a 2,14, y encabeza el ranking compuesto de las tres métricas normalizadas con 0,867 frente a 0,755. Además, k=5 separa el segmento de grupos de alto gasto, con ADR de 164 euros, que con k=4 quedaba diluido. Y persisto los dos modelos para que la comparación sea reproducible."

**10. Descríbame los cinco segmentos y qué haría el hotel con cada uno.**
"El segmento 1 es el corazón del negocio: el 55 %, parejas al 99 % que reservan por agencia con 101 días de antelación y perfil gastronómico, así que les ofrecería experiencias gastronómicas. El 2, un 19,6 %, son viajeros solos con componente corporativo y perfil de ocio nocturno. El 0, un 12,8 %, es el único que reserva en directo, al 99,8 %, con perfil social-gastronómico. El 4, un 11,5 %, son grupos puros con el mayor gasto, orientados a vida nocturna. Y el 3 es un nicho del 0,9 %: familias con cuna en el 100 % de los casos y el único con score outdoor alto, candidatas a actividades al aire libre y servicios familiares."

**11. (Incómoda) Su silueta máxima es 0,18. ¿Eso no significa que en realidad no hay clusters?**
"Una silueta de 0,18 es modesta, y lo asumo: en datos de comportamiento de clientes en 30 dimensiones los segmentos no son islas separadas, sino regiones que se tocan. Por eso no me apoyo en una sola cifra: busco consenso entre silueta, Davies-Bouldin y Calinski-Harabasz, y sobre todo valido la estabilidad con bootstrap, que da un ARI de 0,97. La partición es real y reproducible aunque las fronteras sean suaves."

**12. (Incómoda) En la memoria pone ARI 0,934 para k=5 y 0,0002 para k=4, pero su notebook imprime 0,972 y 0,999. ¿Cuál es la buena?**
"Las cifras de la memoria venían de la implementación original del bootstrap, que tenía un error de indexación: comparaba etiquetas de puntos distintos. Al corregirla con emparejamiento del mismo punto en ambas particiones, las dos soluciones resultan muy estables: 0,999 para k=4 y 0,972 para k=5. La elección de k=5 se sostiene igualmente por el consenso de métricas, donde gana el ranking compuesto, y por su mayor riqueza interpretativa."

**13. (Incómoda) Los pesos de los scores proxy se los ha inventado usted, y GASTRO domina en el 54,6 % de los clientes. ¿Cómo defiende eso?**
"Es la limitación que más explícitamente reconozco. Los pesos son heurísticos, encuadrados en la literatura de tipologías turísticas, pero ninguna referencia los valida numéricamente, y el propio código documenta cuáles son inferencia mía. GASTRO domina porque sus señales —ADR y viajar en pareja— son las más prevalentes en este hotel, y comparar máximos entre scores normalizados por separado es una aproximación, no una probabilidad calibrada. Por eso la categoría dominante es solo descriptiva: la segmentación real la hace el clustering sobre las 50 features, y el Notebook 04 contrasta los scores con el resto de variables."

**14. (Incómoda) Sus clusters están casi definidos por el canal de reserva: 99,8 % directo en uno, 99,7 % agencia en otro. ¿No es una segmentación trivial?**
"El canal es de las variables que más separan, es cierto, pero no es lo único: los clusters 1 y 4 comparten canal de agencia al 99,7 % y al 97,8 % y aun así son segmentos opuestos, uno de parejas al 99,2 % y otro de grupos al 100 %, con perfiles de actividad y gasto distintos. Es decir, el clustering combina canal con composición del viaje y comportamiento; el canal solo no explicaría la partición."

**15. (Incómoda) No tiene etiquetas reales de preferencias de actividad. ¿Cómo sabe que sus inferencias son correctas y qué haría para validarlas?**
"No puedo afirmarlo con validación externa, y lo digo abiertamente: es un problema no supervisado sin verdad terreno. Lo que sí hago es validar la coherencia interna: los cuatro scores miden cosas distintas —ninguna correlación llega a 0,7—, los clusters son estables ante remuestreo, y el perfilado del Notebook 04 confirma que las firmas de cada segmento son coherentes, como la cuna al 100 % en el segmento familiar con score outdoor alto. El paso natural siguiente sería contrastar las recomendaciones con datos reales de consumo de actividades del hotel, que este dataset no incluye."

---

## Mini-glosario español-inglés

Términos que saldrán en la conversación, cómo decirlos y qué responder si piden definirlos.

| Término (inglés) | En español | Si piden definirlo |
|---|---|---|
| **Clustering** | Agrupamiento / análisis de clusters | "Técnica no supervisada que agrupa clientes parecidos entre sí sin etiquetas previas; aquí, K-means sobre 30 componentes PCA." |
| **K-means** | K-medias | "Algoritmo que reparte los puntos en k grupos minimizando la distancia de cada punto al centroide de su grupo; asignación dura y clusters compactos." |
| **GMM (Gaussian Mixture Model)** | Modelo de mezcla de gaussianas | "Generalización probabilística de K-means: cada cluster es una gaussiana con su propia forma y da probabilidades de pertenencia. Lo usé como contraste." |
| **HDBSCAN** | Clustering jerárquico por densidad | "Encuentra regiones densas separadas por zonas vacías, sin fijar k, y marca outliers como ruido. Aquí dio 46 micro-clusters con 16,6 % de ruido: no accionable." |
| **One-hot encoding** | Codificación one-hot (una columna binaria por categoría) | "Convierte una categórica en columnas 0/1 independientes; evita imponer un orden artificial que distorsionaría la distancia euclídea." |
| **Silhouette** | Coeficiente de silueta | "Mide para cada punto si está más cerca de su cluster que del vecino; va de −1 a 1, más alto mejor. Mi modelo final da 0,181." |
| **Davies-Bouldin** | Índice de Davies-Bouldin | "Ratio de dispersión interna frente a separación entre clusters; más bajo mejor. k=5 da 1,822, mejor que el 2,139 de k=4." |
| **Calinski-Harabasz** | Índice de Calinski-Harabasz | "Ratio de varianza entre clusters frente a varianza interna; más alto mejor." |
| **Inertia / elbow** | Inercia / método del codo | "Suma de distancias al cuadrado de cada punto a su centroide; siempre decrece con k, por eso se busca el codo y se apoya en otras métricas." |
| **Capping / winsorización** | Recorte al percentil (winsorizar) | "Todo valor por encima del percentil 99 se recorta a ese umbral en vez de eliminar la fila: conservo al cliente limitando su influencia." |
| **Estandarización (z-score, StandardScaler)** | Estandarización o tipificación | "A cada columna se le resta su media y se divide por su desviación típica: queda con media 0 y desviación 1, para que ninguna variable domine las distancias." |
| **Normalización min-max** | Normalización mínimo-máximo | "Reescalar al rango 0-1 restando el mínimo y dividiendo por el rango; la uso para construir los scores proxy comparables entre sí." |
| **PCA** | Análisis de componentes principales | "Transformación lineal que busca las direcciones de máxima varianza; comprimo 50 features en 30 componentes reteniendo el 91,11 %." |
| **UMAP** | UMAP (proyección no lineal) | "Técnica no lineal que proyecta a 2D preservando la estructura local de vecindades; la uso solo para visualizar, no para el modelo." |
| **t-SNE** | t-SNE (proyección no lineal) | "Otra proyección no lineal a 2D que mantiene cerca los puntos parecidos; en el Notebook 04, sobre una submuestra de 10.000 clientes por coste computacional." |
| **Bootstrap** | Remuestreo bootstrap | "Remuestrear los datos con reemplazo, reentrenar el modelo y comparar resultados; 50 iteraciones para medir la estabilidad de los clusters." |
| **ARI (Adjusted Rand Index)** | Índice de Rand ajustado | "Mide el acuerdo entre dos particiones corregido por azar: 1 si son idénticas salvo renombrado de etiquetas, 0 si el acuerdo es casual." |
| **RFM** | RFM: recencia, frecuencia y valor monetario | "Marco clásico de segmentación en marketing: cuán reciente fue la última estancia, cuántas veces vino el cliente y cuánto gastó." |
| **ADR (Average Daily Rate)** | Tarifa media diaria | "Ingreso de alojamiento dividido por noches: el gasto por noche, que mide la categoría del cliente con independencia de la duración." |
| **Lead time** | Antelación de la reserva | "Días entre la reserva y la llegada; reservar a última hora o con meses de antelación son comportamientos muy distintos." |
| **Proxy** | Variable sustituta o aproximada | "Una señal observable que aproxima algo que no puedo medir directamente: la preferencia de actividad la infiero de tarifa, composición y solicitudes." |
| **Special requests (SR)** | Solicitudes especiales | "Flags binarios de peticiones del cliente: cama king, habitación tranquila, cuna, piso alto… Son la señal más directa de preferencias del dataset." |
| **Feature engineering** | Ingeniería de variables | "Construir, a partir de columnas brutas, variables con significado de negocio: aquí, 50 features en 8 bloques." |
| **BIC / AIC** | Criterios de información BIC y AIC | "Premian la verosimilitud del modelo y penalizan su complejidad; más bajo mejor. En mi GMM el BIC bajó sin formar codo: no señalaba ningún k." |
| **Heatmap** | Mapa de calor | "Tabla coloreada donde cada celda representa un valor; en el 04, la huella de cada cluster en z-score por variable." |
| **Inner join / merge** | Cruce interno por clave | "Une dos tablas conservando solo las filas presentes en ambas; cruzo features y etiquetas por ID y el recuento de 63.551 valida la integridad." |
