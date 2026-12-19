# Preparación de v1.0.0

La entrega local contiene aplicación, dependencias fijadas, modelo, originales auditables, reportes y manuales. La publicación en GitHub no se realizó: requiere acceso al repositorio privado y una acción de publicación externa que el usuario no solicitó expresamente.

Antes de publicar:

1. Ejecutar las pruebas descritas en README.md.
2. Revisar que código, `artifacts/model.joblib`, reportes, capturas y manuales estén incluidos. `.python`, entornos, cachés y `work/` están excluidos por `.gitignore`.
3. Revisar el tamaño de los archivos; adjuntar artefactos grandes a la release o usar Git LFS si corresponde.
4. Crear el commit, etiqueta `v1.0.0` y release en el repositorio privado con los accesos de la asignatura.

Notas sugeridas: “GhostPredict v1.0.0: aplicación Flask con carga y auditoría del paquete, EDA, comparación de tres clasificadores en cuatro etapas, validación agrupada, modelo persistido, reportes CSV/PDF y editor gráfico de estados.”
