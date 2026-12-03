# Radiografías de tórax: apoyo para detectar posible neumonía

Trabajo práctico integrador de Aprendizaje Automático (Universidad Nacional de Luján) · Visión por computadora · Autora: Dovico, M. Rosario · Legajo: 206585

## Contenido del repositorio
- `notebooks/TP_INTEGRADOR_AP_AUTOMATICO.ipynb`: notebook completo (código, explicaciones y resultados).
- `results/`: tablas (CSV) y gráficos generados por el notebook.
- `informe/Informe_TP_Neumonia.pdf`: informe en PDF.
- `requirements.txt`: dependencias.

## 1. Problema y datos

Situación. En un servicio de pediatría con muchas radiografías de tórax para leer, una herramienta que marque cuáles tienen más probabilidad de neumonía podría ayudar a revisar esos estudios primero.

Tarea. Clasificación binaria de una radiografía de tórax: `PNEUMONIA` vs. `NORMAL`.

Quién la usaría y qué decisión habilita: Meidcos de guardia o radiólogos. El modelo calcula una probabilidad de neumonía y, con el umbral de 0,985, la convierte en una alerta binaria ("posible neumonía" / "sin alerta") que sirve para priorizar la lectura. No es un diagnóstico.

Datos reales y procedencia.
- Colección original: *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification* (Kermany, Zhang y Goldbaum, 2018), radiografías de tórax pediátricas (1 a 5 años) de un hospital de Guangzhou, etiquetadas por especialistas. Mendeley Data, V2. doi:10.17632/rscbjbr9sj.2
- Copia usada: Hugging Face `hf-vision/chest-xray-pneumonia` (licencia CC BY 4.0), con 5.216 imágenes de entrenamiento (1.341 normales y 3.875 neumonía), 16 de validación y 624 de prueba (234 normales y 390 neumonía).
- Acceso: el notebook la descarga automáticamente con la librería `datasets`. No se redistribuyen datos en este repositorio.
- Particiones usadas. Prueba = split `test` original (624). Como el split de validación original tiene solo 16 imágenes (que no se usaron), se separó un 15 % estratificado del entrenamiento: 4.433 para entrenar y 783 para validar.

Limitaciones de los datos (detalladas en el informe):
- Una sola institución y solo niños: no se sabe si funcionaría con adultos u otros hospitales.
- La copia usada no trae identificadores de paciente, por lo que no se pudo separar por paciente. Una misma persona puede tener varias radiografías y estar en entrenamiento y validación a la vez, lo que vuelve la validación optimista.
- Proporciones distintas entre entrenamiento y prueba: 74,3 % de neumonías en entrenamiento y 62,5 % en prueba, tal como viene el dataset original.
- Posibles "atajos" (marcas, cables, brillo) que no son la enfermedad.

## 2. Enfoque e implementación

- Representación: cada radiografía es una matriz de intensidades en escala de grises, reducida a 224×224 (con pérdida de detalle fino y de proporción).
- Alternativa simple: estadísticas del histograma (media, desvío, asimetría, energía, entropía y 32 tramos) + regresión logística. Sirve para medir qué aporta la red neuronal.
- Modelo principal: ResNet18 preentrenada en ImageNet con transferencia de aprendizaje (hay pocas imágenes para entrenar desde cero). Dos fases: 3 épocas con solo la capa final y 7 épocas reentrenando también el último bloque (`layer4`).
- Desbalance: entropía cruzada con pesos por clase (≈1,94 normal y 0,67 neumonía).
- Data augmentation suave: rotación hasta 10°, traslación, zoom y leves cambios de brillo y contraste. Sin espejado horizontal.
- Búsqueda de hiperparámetros: 7 configuraciones (cada una cambia una cosa respecto de la base: tasa de aprendizaje, weight decay, bloques descongelados, augmentation y tamaño de lote), comparadas solo en validación (mayor AUC con 4 decimales y, si empatan, menor error). Resultados en `results/busqueda_hiperparametros.csv`.
- Umbral de decisión: para cada red se elige en validación el umbral más alto con el que la sensibilidad es ≥ 95 % y se aplica sin cambios en prueba. Resultó 0,430 para la primera red y 0,985 para la red final, que es el umbral de uso. Se informa también el 0,5 solo como referencia.
- Análisis de errores y Grad-CAM para ver en qué zona se fija la red.
- Semilla fija (42) en la búsqueda de hiperparámetros; los resultados pueden variar levemente entre ejecuciones. Entorno: Google Colab con GPU T4.

## 3. Cómo ejecutarlo 

1. Abrir `notebooks/TP_INTEGRADOR_AP_AUTOMATICO.ipynb` en Google Colab (Entorno de ejecución → GPU T4).
2. Ejecutar todas las celdas en orden (≈ 30 minutos, la mayor parte en la búsqueda de hiperparámetros).
3. Los gráficos y tablas de la corrida usada para este trabajo ya están en la carpeta `results/` de este repositorio:
   - `historial_entrenamiento.csv` y `curvas_entrenamiento.png`
   - `busqueda_hiperparametros.csv` y `hiperparametros.png`
   - `metricas_test_final.csv` y `roc_y_confusion.png`
   - `gradcam.png`, `matrices_confusion.png` y `resumen_resultados.png`

Resultados en el conjunto de prueba (`results/metricas_test_final.csv`):

| Modelo | AUC | Sensibilidad | Especificidad | Falsos negativos | Falsos positivos |
|---|---|---|---|---|---|
| Alternativa simple: regresión logística (histograma, umbral 0,5) | 0,775 | 0,803 | 0,585 | 77 | 97 |
| CNN final `lr_alta` (umbral 0,985 elegido en validación) | 0,967 | 0,979 | 0,812 | 8 | 44 |
| CNN final `lr_alta` (umbral 0,5) | 0,967 | 0,997 | 0,590 | 1 | 96 |

La CNN supera ampliamente a la regresión logística (AUC 0,967 contra 0,775). Con el umbral elegido en validación detecta 382 de 390 neumonías (se pierden 8) y marca como enfermos a 44 de 234 sanos. Con el umbral 0,5 se pierde solo 1 neumonía, pero las falsas alarmas suben a 96. La regresión logística deja pasar 77 neumonías.

![Curva ROC y matriz de confusión en prueba](results/roc_y_confusion.png)

![Matrices de confusión con los dos umbrales](results/matrices_confusion.png)

![Resumen de resultados](results/resumen_resultados.png)

![Grad-CAM: casos de error y de acierto](results/gradcam.png)

## 4. Uso real y limitaciones

- Entrada: una radiografía de tórax frontal. Salida: probabilidad de neumonía, convertida con el umbral 0,985 en una alerta binaria, usada para ordenar la lectura. La decisión y el diagnóstico son de la persona especialista.
- Qué debe revisar una persona: todos los estudios, con especial atención a los de probabilidad baja por el riesgo de falsos negativos. Los falsos positivos generan revisiones innecesarias.
- Limitaciones: datos de una sola institución y solo pediátricos; sin separación por paciente; validación optimista; proporciones distintas entre entrenamiento y prueba; imágenes reducidas a 224 px; posibles atajos.
- Qué falta para un uso real: validación externa en otros hospitales y edades, separación por paciente, estudio del impacto clínico y aprobación regulatoria.

## Informe y declaración de uso de IA
El informe completo, con la declaración de uso de IA, está en [`informe/Informe_TP_Neumonia.pdf`](informe/Informe_TP_Neumonia.pdf).

## Referencias
- Kermany, D., Zhang, K., Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification.* Mendeley Data, V2. doi:10.17632/rscbjbr9sj.2
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Selvaraju, R. et al. (2017). Grad-CAM. ICCV.
