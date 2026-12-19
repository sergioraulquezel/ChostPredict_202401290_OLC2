# Manual técnico de GhostPredict

## Objetivo y alcance

Unidad: `(partida_id, turno)`. Objetivo positivo: al menos una muerte en las transiciones que terminan en t+1 a t+10, inclusive. La etiqueta proporcionada se conserva. El sistema clasifica estados de un simulador educativo; no controla personajes ni infiere una dirección óptima.

## Arquitectura

Flask expone carga, consulta, entrenamiento, evaluación e inferencia. Un hilo de trabajo ejecuta tareas largas; un candado impide iniciar dos tareas desde la interfaz. JavaScript consulta el progreso. pandas prepara los estados; scikit-learn encapsula el preprocesamiento y cada clasificador. Joblib persiste la canalización y su contrato de variables. HTML/SVG dibuja gráficos desde estadísticas calculadas y permite editar los mapas. No hay dependencia de una API externa durante la ejecución.

## Integración y limpieza

1. Validar los seis archivos y guardar una copia inmutable identificada por SHA-256. Verificar las columnas mínimas; se preservan los originales para repetir la auditoría.
2. Normalizar espacios, mayúsculas y tildes; recuperar sufijos numéricos reconocidos como `6 bloques` y decimal con coma. No interpretar cualquier texto como un número. Las conversiones se registran por variable.
3. Validar dominios del diccionario, integridad de claves y categorías. Las cantidades imposibles pasan a faltantes. Un puntaje grande no se descarta solo por ser extremo. Se aplica una cota física conservadora de 860 puntos por transición (cuatro fantasmas, una píldora y comida); por encima de esa cota es imposible. Valores inferiores no se descartan por percentiles arbitrarios. Así se detectan las alteraciones de 100 millones de puntos sin eliminar extremos plausibles. Las distancias -1 se conservan cuando el recurso no existe.
4. Deduplicar por clave lógica antes de integrar, favoreciendo la copia con más campos válidos y usando desempate estable. Las etiquetas válidas no se calculan nuevamente. Si dos copias de un mismo estado tienen etiquetas contradictorias, la carga falla y exige revisión.
5. Unir estados con datos iniciales de partida, con cardinalidad many-to-one. El mapa de partida es la fuente de referencia y se registran sus discrepancias con el mapa del estado.
6. Pivotar los fantasmas por identidad después de deduplicar, y unir one-to-one con los estados. Los fantasmas superpuestos son válidos. Las coordenadas se contrastan con las paredes: una posición imposible pasa a faltante; no se inventa una posición vecina.
7. Agregar el número acumulado de eventos por partida y turno. `merge_asof`, hacia atrás, incorpora únicamente eventos cuyo turno es menor o igual al observado. Los eventos nunca se cruzan directamente con las cuatro filas de fantasmas. Se registra la correspondencia de las referencias. El conteo histórico se conserva para trazabilidad, pero no se usa como predictor porque el editor no solicita toda la historia.
8. Incorporar metadatos por partida sin multiplicar filas; excluirlos del modelo por carecer de efecto causal en el simulador o ser identificadores arbitrarios.

La auditoría contiene filas antes/después, duplicados, claves inválidas, faltantes, coordenadas inválidas y uniones sin referencia. `variables` describe normalización por fuente antes del pivote; `variables_integradas` compara faltantes y recálculos en el contrato final de características. Los faltantes residuales se imputan dentro de la canalización, después de separar entrenamiento. No se usa una media o moda aprendida del conjunto completo.

## Características y ausencia de recursos

La BFS explora vecinos ortogonales transitables, sin túneles. Se precalculan caminos mínimos para cada celda de los cinco mapas, sin usar etiquetas. Manhattan suma diferencias absolutas e ignora paredes. La ablación compara ambas con las mismas particiones y configuraciones de los clasificadores.

La función `features` se reutiliza desde entrenamiento, evaluación privada e inferencia. Se calculan distancias individuales a los cuatro fantasmas, distancia mínima a amenazas normales y a vulnerables, número de amenazas a distancia <=4, vecinos transitables, callejón, proporción de comida y banderas de ausencia de recursos. Poder activo se deriva del contador de poder. En ingeniería se sustituyen las mediciones redundantes de distancia y cercanía por cálculos desde coordenadas.

Cuando todos los estados de fantasmas y posiciones son conocidos y no hay un fantasma del tipo solicitado, su distancia es 195, mayor que cualquier camino simple del tablero de 195 celdas. El indicador `sin_amenazas` diferencia ese caso. Si falta información para determinar las amenazas, se conserva NaN para imputación; no se interpreta como ausencia de riesgo. La distancia -1 a un recurso tiene significado distinto de una distancia cero y se acompaña de banderas de ausencia.

Las distancias a comida/píldoras se ingresan como observaciones actuales en el editor; se validan rango, ausencia y cota superior de distancia en el mapa. No se reconstruye el historial de consumo ni se garantiza que el estado manual corresponda a una trayectoria completa de la simulación.

## Variables excluidas y selección

Se excluyen `pierde_vida` de las entradas; `partida_id`, semillas, códigos arbitrarios, ruido y configuraciones visuales; todos los campos finales de partida; y cualquier evento posterior al turno de observación. El turno sí es observable y describe el momento actual. Mapa, estrategia y parámetros iniciales del simulador son observables y se solicitan en el formulario.

En la etapa de selección, `SelectPercentile(f_classif, percentile=60)` conserva el 60% de las columnas transformadas según asociación con la clase. Se reajusta dentro de cada fold; no se calcula globalmente antes de CV. La tabla de cuatro etapas permite medir su utilidad frente a conservar variables. La importancia final usa coeficientes absolutos estandarizados para regresión logística o importancia de impureza para árboles; no se interpreta como causalidad.

## EDA y sesgos

El EDA utiliza únicamente entrenamiento: distribución de clase, tasas por mapa y estrategia, histogramas de 15 intervalos, descriptivas, categorías, matriz de correlaciones y medias por clase. Se registra el alcance en `eda.json`. Las ventanas solapadas y los estados de una misma partida están correlacionados: el número de estados no es el número de muestras independientes. Las distancias con sentinela 195 generan asociaciones fuertes entre ausencia de amenazas y vulnerabilidad; deben interpretarse con sus banderas, no como distancias físicas. Las estrategias y mapas tienen frecuencias y riesgos diferentes; por ello se incluyen desgloses de errores.

## Particiones y experimentos

`GroupShuffleSplit` separa partidas completas con semilla 2026: aproximadamente 70% entrenamiento, 15% validación y 15% prueba. La segunda división usa semilla 2027. Los tamaños reales y cada clave están registrados en `particiones.csv`. Se comprueba exclusividad de IDs entre conjuntos.

Las cuatro etapas usan exactamente las mismas filas y particiones:

| Etapa | Cambio |
|---|---|
| Básico válido | Normalización, claves, dominios y mapas; mediciones registradas, sin ingeniería |
| Limpieza ampliada | Recalcular vecinos/poder y comprobar conteos y distancias de recursos |
| Selección | Limpieza ampliada más selección cuantitativa del 60% |
| Ingeniería + ajuste | Distancias por geometría, amenazas, recursos y ajuste de hiperparámetros |

En cada ajuste se usa GroupKFold de tres folds, puntuado por ROC-AUC. Las tres primeras etapas usan una configuración de referencia por modelo; la cuarta explora tres configuraciones por familia. Los tres valores de C (0.1, 1 y 10) se representan como `alpha=1/C` en scikit-learn 1.10, con o sin ponderación de clases. Se exploran profundidad, mínimo de muestras por hoja y máximo de hojas para árbol; y número de árboles, profundidad y hojas para bosque. Los parámetros exactos, scores por fold y tiempos están en `configuraciones.json`. No se realiza sobremuestreo.

Imputación numérica por mediana, categórica por moda; escalado estándar y one-hot con categorías desconocidas ignoradas. Todos se ajustan dentro del entrenamiento de cada fold. El escalado es útil para regresión y mantiene una canalización común para las comparaciones. La ejecución limita bibliotecas numéricas a dos hilos para evitar saturación por paralelismo anidado.

## Selección final y evaluación

Se elige por máximo F1 de validación entre variantes de ingeniería compatibles con la transformación del editor. Las etapas con mediciones registradas se mantienen como referencias; una ventaja marginal de ellas no obliga a que la inferencia dependa de mediciones alteradas. El umbral se busca entre 0.10 y 0.90 en pasos de 0.01 sobre validación. No se reajusta con validación ni con prueba después de elegir. La prueba se reserva para el informe final, y una evaluación privada carga el artefacto sin ejecutar `fit`.

Accuracy se compara con la base mayoritaria para contextualizar el desequilibrio. Precision describe cuántas alertas fueron correctas; recall, cuántas pérdidas reales se detectaron. F1 equilibra ambas sin fijar un costo universal. ROC-AUC mide discriminación a través de umbrales. Los falsos positivos producen alertas innecesarias y los falsos negativos omiten pérdidas reales. Las probabilidades no están calibradas. Resultados, matrices y errores por grupo se presentan en `RESULTADOS.md`, la interfaz y los reportes exportados.

## Persistencia, validaciones y limitaciones

`model.joblib` contiene pipeline, mapa, etapa, representación de distancia, orden de columnas, umbral y metadatos/versiones. La interfaz carga exclusivamente ese artefacto local. No se admite cargar archivos pickle arbitrarios desde el navegador. Las pruebas verifican inferencia después de guardar/cargar y coherencia del cálculo compartido.

El editor valida celdas, integridad de coordenadas, categorías, rangos, ausencia de recursos y que un fantasma vulnerable tenga poder disponible. Los errores devuelven HTTP 400 sin probabilidad. La carga permite ZIP con archivos conocidos, evita extracción de rutas arbitrarias y limita tamaño comprimido/descomprimido.

Los resultados describen este dataset y estas políticas programadas; no son probabilidades universales de Pac-Man. La partición por partida no prueba generalización a nuevos mapas, otras políticas o humanos. El pequeño conjunto de hiperparámetros se eligió para ejecución local; un ajuste más amplio requeriría un protocolo adicional y nuevas partidas reservadas. La publicación externa de v1.0.0 queda separada de la entrega local y documentada en RELEASE.md.

Referencias técnicas: [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html), [carga de archivos con Flask](https://flask.palletsprojects.com/en/stable/patterns/fileuploads/).
