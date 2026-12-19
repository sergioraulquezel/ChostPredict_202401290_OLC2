# Manual de usuario

## Abrir

Ejecuta `iniciar.bat` desde Proyecto1, mantén el servidor abierto y entra a http://127.0.0.1:5000. La aplicación funciona localmente. El modelo entregado permite predecir sin repetir el entrenamiento.

## 1. Datos

Pulsa **Cargar datos de Proyecto1** para procesar los datos suministrados. Para otro paquete, pulsa **Importar paquete** y selecciona su ZIP o los cinco CSV y el JSON juntos. Espera el mensaje de integración. Revisa la tabla de calidad, las transformaciones por variable y las referencias. Los archivos originales se conservan automáticamente.

![Vista de datos](capturas/datos.jpg)

## 2. Exploración

Consulta el porcentaje de estados que pierden una vida, el riesgo por mapa/estrategia y las categorías observadas. Cambia la variable del histograma. La matriz muestra asociaciones entre variables; desplázate dentro de la tabla para ver todas las columnas. El panel indica que los cálculos usan entrenamiento.

![Vista de exploración](capturas/exploracion.jpg)

## 3. Entrenamiento

Elige la familia del modelo activo o la selección automática. Pulsa **Ejecutar experimento completo**. Siempre se comparan las tres familias y cuatro etapas; la opción limita la selección final. El registro informa de cada etapa. Conserva abierto el servidor mientras trabaja. Después, el artefacto reemplaza al modelo anterior y queda disponible al reiniciar.

![Vista de entrenamiento](capturas/entrenamiento.jpg)

## 4. Evaluación

Lee las métricas principales de prueba y la matriz de confusión. La tabla de etapas corresponde a validación. Un falso positivo alerta aunque no se pierde una vida; un falso negativo no detecta una pérdida real. Consulta los errores por mapa/estrategia y descarga CSV o PDF.

![Vista de evaluación](capturas/evaluacion.jpg)

## 5. Predicción

1. Elige uno de los cinco mapas.
2. Selecciona Pacman o un fantasma y pulsa una celda transitable. Las paredes no se pueden seleccionar. Los fantasmas pueden coincidir entre sí.
3. Configura las direcciones y la vulnerabilidad. Si un fantasma es vulnerable, debe haber turnos de poder disponibles.
4. Ingresa el turno, vidas, puntuación, recursos y las distancias BFS actuales a comida y píldoras. Usa -1 cuando no quede el recurso. Estas distancias se ingresan manualmente; las distancias a fantasmas se calculan automáticamente considerando paredes.
5. Selecciona estrategia, probabilidad de movimiento y agresividad del simulador.
6. Pulsa **Estimar riesgo**. Ante un error, corrige el campo indicado y vuelve a enviar.

![Predicción con resultado real](capturas/prediccion.jpg)

**Clase 1** significa que la probabilidad supera el umbral guardado y se estima pérdida de vida en los próximos diez turnos. **Clase 0** significa que queda por debajo. Una probabilidad baja no garantiza supervivencia; una alta no garantiza muerte. El modelo no recomienda un movimiento ni convierte el tablero en una partida jugable. La sección de características permite revisar los valores calculados para esa consulta.

## Mensajes frecuentes

| Mensaje o situación | Acción |
|---|---|
| Faltan archivos/columnas | Importar el paquete completo, con sus encabezados originales |
| Posición no transitable | Seleccionar otra celda libre |
| Fuera de rango | Ajustar la variable indicada según el formulario |
| Use distancia -1 | Revisar que distancia y cantidad del recurso coincidan |
| Fantasma vulnerable sin poder | Activar poder o cambiarlo a normal |
| Ya hay una tarea en ejecución | Esperar a que termine la carga o entrenamiento |
| Aún no hay modelo | Entrenar o restaurar el artefacto entregado |
| No se abre la página | Mantener `iniciar.bat` abierto y revisar el puerto 5000 |

Para cerrar, termina el servidor con Ctrl+C en su consola. Los datos y el modelo permanecen guardados.
