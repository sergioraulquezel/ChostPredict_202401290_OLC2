# GhostPredict

Aplicación web local para estimar la pérdida de al menos una vida de Pac-Man en las diez transiciones posteriores al estado observado. Backend, limpieza, entrenamiento e inferencia en Python; frontend sencillo con Flask, HTML, CSS y JavaScript, sin servicios externos.

## 1. Abrir la aplicación en esta computadora

1. Entra a `Proyecto1`.
2. Ejecuta `iniciar.bat` y mantén abierta su consola.
3. Abre **http://127.0.0.1:5000**.

Ya hay un Python local en `.python`, dependencias instaladas, datos preparados y un modelo entrenado. La predicción carga `artifacts/model.joblib`: no necesitas entrenar nuevamente. El Python portátil se descargó del sitio oficial de Python; no modifica el Python MSYS del sistema.

## 2. Instalar en otra computadora

Requisitos: Windows, Python oficial **3.13 de 64 bits**, 4 GB de RAM o más y espacio para datos y artefactos. El entrenamiento usa CPU y puede tomar varios minutos. Las versiones se fijan en `requirements.txt`; el modelo debe cargarse con las mismas versiones, en particular scikit-learn 1.10.0.

En PowerShell, dentro de Proyecto1:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

En esta computadora, los comandos equivalentes usan `.\.python\python.exe`. El entorno `.venv` de MSYS que apareció durante la preparación no es el entorno de ejecución utilizado.

## 3. Cargar datos

En **Datos**, pulsa **Cargar datos de Proyecto1** para procesar `DataSet/GhostPredict_Estudiantes`. También puedes importar el ZIP o seleccionar juntos los cinco CSV y `maze_layouts.json`. La carga valida columnas, claves, referencias y mapas; muestra errores explícitos. Se conservan los originales en `artifacts/originals/<hash>/`, junto a un manifiesto SHA-256. El paquete suministrado nunca se sobrescribe.

El módulo muestra auditoría por fuente y variable; en **Exploración** hay distribuciones, histogramas, estadísticas, correlaciones y comparación por clase, calculados exclusivamente sobre entrenamiento.

## 4. Entrenar

En **Entrenamiento**, elige el modelo activo por mejor F1 global o limita la elección a una familia. Pulsa **Ejecutar experimento completo**. Siempre se comparan las tres familias y las cuatro etapas para conservar evidencia; la elección limita solamente los candidatos finales. La interfaz muestra el avance y bloquea tareas simultáneas. El modelo anterior permanece disponible hasta que se completa el nuevo.

La división es por partida (semilla 2026), aproximadamente 70/15/15. Se usa GroupKFold de tres folds, tres configuraciones por familia en ingeniería y un umbral elegido sobre validación. Todos los imputadores, escaladores, codificadores y selectores se ajustan únicamente en entrenamiento o en el entrenamiento de cada fold.

Por consola:

```powershell
.\.python\python.exe -X utf8 -m ghostpredict.training
```

Las variantes básicas son experimentos de referencia. Para producción son elegibles las variantes de ingeniería, que calculan las distancias con la misma función utilizada por el editor. No se reajusta sobre validación o prueba después de elegir el modelo.

## 5. Evaluar y exportar

**Evaluación** presenta Accuracy, Precision, Recall, F1, ROC-AUC, matriz de confusión, curva ROC, importancia y errores por mapa/estrategia. La tabla comparativa muestra validación; el panel principal muestra exclusivamente prueba. Descarga CSV y PDF desde esa vista.

Los archivos también están en `reports/`: `evaluacion.json`, `comparacion.csv`, `configuraciones.json`, `particiones.csv`, `predicciones_prueba.csv`, `limpieza_variables.csv`, `auditoria.json`, `eda.json` y `GhostPredict_evaluacion.pdf`.

## 6. Predecir

Selecciona un mapa, elige un personaje y pulsa celdas transitables para colocarlo. Configura dirección, vulnerabilidad, turno, vidas, recursos y las variables observables. Los cuatro fantasmas pueden compartir celda. Las distancias BFS a recursos se ingresan manualmente porque no se solicita un simulador de consumo de comida; usa -1 solo cuando no quede el recurso correspondiente. Las distancias a fantasmas, amenazas y vecinos se calculan automáticamente.

Pulsa **Estimar riesgo**. Se muestran clase, probabilidad positiva, umbral y modelo activo. No se emite predicción para estados inválidos. La probabilidad no garantiza lo que ocurrirá.

## 7. Evaluar partidas privadas sin entrenamiento

```powershell
.\.python\python.exe -X utf8 evaluate_private.py "C:\ruta\al\paquete_privado"
```

Se aplican el modelo y las transformaciones persistidas, sin ejecutar `fit`, cambiar umbral o ajustar parámetros. Los mapas deben coincidir. Se generan métricas y predicciones en `reports/privado/`.

## 8. Pruebas

```powershell
.\.python\python.exe -X utf8 -m unittest discover -s tests -v
```

Las pruebas cubren paredes, coordenadas fraccionarias, categorías y rangos, sentinelas de recursos, fantasmas superpuestos, BFS, particiones exclusivas, ausencia de predictores futuros, persistencia, inferencia, endpoints y exportaciones.

## Archivos principales

| Archivo | Responsabilidad |
|---|---|
| `app.py` | Rutas Flask, carga masiva, trabajos en segundo plano y API |
| `ghostpredict/data.py` | Auditoría, integración, BFS, características y validación |
| `ghostpredict/training.py` | Particiones, experimentos, selección y persistencia |
| `ghostpredict/reporting.py` | Reportes PDF |
| `templates/index.html`, `static/` | Las cinco vistas y editor gráfico |
| `artifacts/model.joblib` | Modelo, preprocesamiento, mapas, variables, umbral y metadatos |
| `docs/MANUAL_TECNICO.md` | Decisiones y evidencia técnica |
| `docs/MANUAL_USUARIO.md` | Flujo de uso con capturas |
| `docs/RESULTADOS.md` | Resumen medido del experimento |
| `docs/RELEASE.md` | Preparación de la versión v1.0.0 |

## Solución de problemas

- **Puerto ocupado**: cierra otra instancia de GhostPredict antes de ejecutar `iniciar.bat`.
- **Faltan archivos o columnas**: selecciona el paquete completo y conserva sus encabezados CSV UTF-8.
- **Estado inválido**: revisa el mensaje; las paredes, las vidas fuera de 1–3 y los recursos incompatibles bloquean la inferencia.
- **Modelo no disponible**: completa un entrenamiento; si tienes el artefacto entregado, restaura `artifacts/model.joblib`.
- **Otro dataset cargado**: el modelo conserva los mapas y la procedencia de su entrenamiento; vuelve a entrenar para actualizarlo al nuevo paquete.
- **Resultados diferentes entre versiones**: usa las versiones fijadas y la semilla. La duración depende del hardware.

La aplicación está preparada para uso local. No se publicó una release externa ni se realizaron commits automáticamente.
