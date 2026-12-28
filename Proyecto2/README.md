# AgroMind

Aplicación local de aprendizaje por refuerzo para una parcela educativa de papa.

## Paso 1: instalar

Con Python 3.11 o posterior instalado, abre PowerShell en esta carpeta:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

En este equipo `iniciar.bat` también puede aprovechar el Python existente de Proyecto1. La instalación con entorno propio es la opción portable.

## Paso 2: ejecutar

Abre `iniciar.bat` y visita http://127.0.0.1:5002. También puedes ejecutar:

```powershell
.\.venv\Scripts\python.exe app.py
```

## Paso 3: simular

Selecciona un agente y una semilla. Pulsa Iniciar / reiniciar. Avanza día a día o ejecuta la temporada completa. Exporta la traza CSV. La salud cero o completar el día 90 termina la temporada. El crecimiento visual depende de G, no del día. El clima superior es el del día que se va a ejecutar; el detalle inferior identifica el último día ejecutado.

## Paso 4: entrenar y cargar

Las tablas seleccionadas ya están en `models/qlearning.json` y `models/sarsa.json`. Al iniciar se cargan automáticamente. Puedes cargar otro JSON compatible y guardar cada tabla desde la interfaz. Ajusta los parámetros y entrena al menos 2000 episodios; el progreso se actualiza cada 20 episodios. El entrenamiento comienza con Q en cero y reemplaza la tabla del algoritmo al terminar. Una simulación abierta conserva la política con la que comenzó; reiníciala para usar la nueva.

## Paso 5: evaluar

Pulsa Evaluar políticas actuales: usa las mismas 100 temporadas para los cinco agentes. No actualiza Q. La tabla muestra la evaluación actual; la gráfica guardada corresponde al experimento original. `reports/ui_evaluation.csv` conserva el último resultado por temporada. No uses la prueba final para decidir hiperparámetros.

## Paso 6: reproducir el experimento académico

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe experiments.py
.\.venv\Scripts\python.exe make_manuals.py
```

El experimento entrena tres configuraciones por algoritmo, 2000 episodios cada una (12000 episodios en total). Selecciona por recompensa media de validación, semillas 100000 a 100099. Solo después evalúa las elegidas con semillas 200000 a 200099. Reejecutarlo reemplaza los reportes originales y modelos. La semilla de exploración es 42; el clima usa un generador independiente.

## Archivos

- `core.py`: entorno exacto, discretización, aprendizaje manual y baselines.
- `experiments.py`: seis entrenamientos, validación, selección, prueba y gráficas SVG.
- `app.py`, `templates/`, `static/`: servidor local e interfaz.
- `models/`: tablas Q de las seis configuraciones y dos seleccionadas; JSON con los 240 estados en orden y cuatro valores por estado.
- `reports/`: CSV por episodio, validación, resumen experimental, prueba por temporada y gráficas.
- `docs/`: manual técnico y manual de usuario en PDF.
- `tests/`: ejemplos del enunciado, fronteras, terminales, actualización numérica, SARSA y API.

No se requiere dataset, Minecraft, internet durante la ejecución ni servicios de IA. Es una simulación educativa; los índices no son recomendaciones de riego real. La aplicación está diseñada para uso local individual. No publiques el servidor en internet.
