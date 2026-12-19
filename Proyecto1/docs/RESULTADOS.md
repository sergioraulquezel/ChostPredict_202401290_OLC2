# Resultados medidos

Modelo activo: **logistica / ingenieria / bfs**. Umbral **0.54**. Semilla 2026. Dataset `1a4a270aa902faef`.

## Integración

Se conservan **138,234 estados**. Se retiraron **22,001 duplicados** por clave entre las cinco fuentes. Referencias sin partida: {'estados_sin_partida': 0, 'fantasmas_sin_partida': 0, 'eventos_sin_partida': 0, 'metadata_sin_partida': 0}. Las coordenadas inválidas y los faltantes están registrados por variable en auditoria.json.

| Conjunto | Partidas | Estados | Positivos |
|---|---:|---:|---:|
| entrenamiento | 1071 | 97300 | 31260 |
| validacion | 229 | 21353 | 6653 |
| prueba | 230 | 19581 | 6727 |

## Prueba del modelo final

| Métrica | Modelo | Base mayoritaria |
|---|---:|---:|
| accuracy | 0.8020 | 0.6565 |
| precision | 0.6797 | 0.0000 |
| recall | 0.8014 | 0.0000 |
| f1 | 0.7355 | 0.0000 |
| roc_auc | 0.8900 | 0.5000 |

Matriz (filas reales, columnas predichas): `[[10313, 2541], [1336, 5391]]`. Falsos positivos: 2541; falsos negativos: 1336.

## Comparación en validación

| Etapa | Modelo | Distancia | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---:|---:|---:|---:|
| basico | logistica | registrada | 0.6712 | 0.7879 | 0.7249 | 0.8925 |
| basico | arbol | registrada | 0.6016 | 0.7992 | 0.6865 | 0.8604 |
| basico | bosque | registrada | 0.6262 | 0.8186 | 0.7096 | 0.8809 |
| limpieza | logistica | registrada | 0.6711 | 0.7882 | 0.7250 | 0.8924 |
| limpieza | arbol | registrada | 0.6016 | 0.7992 | 0.6865 | 0.8607 |
| limpieza | bosque | registrada | 0.6253 | 0.8186 | 0.7090 | 0.8809 |
| seleccion | logistica | registrada | 0.6824 | 0.7628 | 0.7204 | 0.8881 |
| seleccion | arbol | registrada | 0.6021 | 0.7993 | 0.6868 | 0.8609 |
| seleccion | bosque | registrada | 0.6237 | 0.8177 | 0.7076 | 0.8811 |
| ingenieria | logistica | bfs | 0.6622 | 0.7959 | 0.7229 | 0.8925 |
| ingenieria | arbol | bfs | 0.6390 | 0.7824 | 0.7035 | 0.8732 |
| ingenieria | bosque | bfs | 0.6468 | 0.8142 | 0.7209 | 0.8912 |
| ingenieria | logistica | manhattan | 0.6507 | 0.7792 | 0.7092 | 0.8818 |
| ingenieria | arbol | manhattan | 0.6324 | 0.7878 | 0.7016 | 0.8695 |
| ingenieria | bosque | manhattan | 0.6548 | 0.7933 | 0.7174 | 0.8872 |

## Interpretación

Máximo F1 de validación entre variantes de ingeniería, compatibles con el editor; configuración por ROC-AUC de CV agrupada (3 folds). Umbral 0.10–0.90, paso 0.01. Prueba reservada hasta selección.

- logistica: F1 BFS 0.7229, Manhattan 0.7092; diferencia +0.0138. Se comparó con las mismas particiones y parámetros.
- arbol: F1 BFS 0.7035, Manhattan 0.7016; diferencia +0.0019. Se comparó con las mismas particiones y parámetros.
- bosque: F1 BFS 0.7209, Manhattan 0.7174; diferencia +0.0035. Se comparó con las mismas particiones y parámetros.

La selección univariada no garantiza una mejora. Debe juzgarse por la tabla: eliminar variables relacionadas puede descartar interacciones o señales complementarias. El modelo final se restringe a la ingeniería compartida con el editor aunque una referencia básica pueda lograr un resultado marginalmente superior. No se eligió por el conjunto de prueba.

En entrenamiento, la clase positiva representa 32.13%. Los estados de una misma partida y las ventanas solapadas están relacionados; por eso se separan partidas completas.

## Errores por grupo

| Variable | Grupo | Estados | F1 | FP | FN |
|---|---|---:|---:|---:|---:|
| mapa_id | M01 | 3459 | 0.7324 | 426 | 255 |
| mapa_id | M02 | 4483 | 0.7855 | 464 | 194 |
| mapa_id | M03 | 4481 | 0.6947 | 706 | 288 |
| mapa_id | M04 | 2884 | 0.7926 | 341 | 217 |
| mapa_id | M05 | 4274 | 0.6819 | 604 | 382 |
| estrategia | aleatorio | 3761 | 0.7643 | 481 | 295 |
| estrategia | evasivo | 6405 | 0.7666 | 661 | 365 |
| estrategia | hibrido | 5230 | 0.7105 | 567 | 361 |
| estrategia | recolector | 4185 | 0.6954 | 832 | 315 |

## Evidencia y límites

Se registraron 18 combinaciones de etapa/modelo/configuración, cada una con tres folds agrupados. La ejecución completa tardó 2.8 minutos en esta computadora; puede variar según hardware. No se usa GPU ni sobremuestreo.

Estos resultados corresponden al simulador y políticas del paquete. Las probabilidades no están calibradas. La importancia no demuestra causalidad. Nuevos mapas, políticas o jugadores pueden cambiar la distribución; no se garantiza una métrica en evaluación privada.

Consulta reports/configuraciones.json para parámetros y scores de cada fold; reports/particiones.csv para trazabilidad; reports/predicciones_prueba.csv para cada error.
