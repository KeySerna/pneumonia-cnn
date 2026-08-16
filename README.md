# Explorando Capas Convolucionales — Clasificación de Neumonía en Rayos X
## Alumna: Keyla Yunuette Serna Illescas

Entregable para el curso TDSE, que compara una red neuronal densa (baseline) contra una red convolucional (CNN) para clasificar radiografías de tórax pediátricas como `normal` o `pneumonia`, e incluye el despliegue del modelo en Amazon SageMaker.

## 1. Descripción del problema

El objetivo es clasificar imágenes de rayos X de tórax en dos categorías (`normal` / `pneumonia`), comparando el desempeño de una arquitectura sin capas convolucionales (Flatten + Dense) contra una arquitectura convolucional diseñada específicamente para este problema, y analizar en qué medida la convolución aporta una ventaja real sobre una red densa equivalente.

## 2. Descripción del dataset

**Dataset:** [PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2), derivado del dataset original *Chest X-Ray Images (Pneumonia)* de Kermany et al., con radiografías de tórax de pacientes pediátricos de 1 a 5 años del Guangzhou Women and Children's Medical Center.

- 5,856 imágenes en escala de grises, 28×28 píxeles
- 2 clases: `normal` (0) y `pneumonia` (1)
- Splits: 4,708 entrenamiento / 524 validación / 624 prueba
- Licencia CC BY 4.0

**Distribución de clases (desbalanceada):**

| Split | Normal | Pneumonia |
|---|---|---|
| Train | 25.8% | 74.2% |
| Val | 25.8% | 74.2% |
| Test | 37.5% | 62.5% |

El detalle completo del EDA (dimensiones, rango de píxeles, ejemplos por clase) está en `notebooks/eda.ipynb`, sección 1.

## 3. Arquitecturas

**Modelo base (Flatten + Dense):** 104,641 parámetros — Flatten → Dense(128, ReLU) → Dense(32, ReLU) → Dense(1, sigmoid).

**CNN diseñada:** 55,041 parámetros
Justificación completa de cada decisión de diseño (kernel size, stride, padding, pooling, activaciones) en `notebooks/eda.ipynb`, sección 3.

## 4. Resultados experimentales

**CNN vs. Modelo base (test):**

| Métrica | Modelo base | CNN |
|---|---|---|
| Accuracy | 0.7997 | **0.8526** |
| Loss | 0.7688 | **0.5454** |
| Recall (normal) | 0.48 | **0.63** |
| Recall (pneumonia) | 0.99 | 0.99 |
| Parámetros | 104,641 | 55,041 |

**Experimento controlado — Profundidad (1 vs. 2 vs. 3 capas conv):**

| Capas conv | Test accuracy | Test loss | Recall (normal) | Parámetros |
|---|---|---|---|---|
| 1 | **0.8622** | 0.4543 | **0.6667** | 100,577 |
| 2 | 0.8365 | 0.5778 | 0.5855 | 55,041 |
| 3 | 0.8606 | 0.5376 | 0.6453 | **41,793** |

1 capa obtuvo el mejor accuracy y recall, pero 3 capas logra un desempeño casi idéntico con menos de la mitad de parámetros — evidencia de que, para este dataset, el beneficio de la profundidad está más en la eficiencia de parámetros que en la mejora directa de accuracy. Detalle completo en `notebooks/eda.ipynb`, sección 4.

## 5. Interpretación

La CNN supera al modelo base con casi la mitad de parámetros gracias a su sesgo inductivo: localidad (los patrones relevantes, como opacidades pulmonares, son estructuras espaciales locales) e invariancia traslacional (weight sharing), que le permiten aprender patrones visuales generalizables en vez de memorizar relaciones píxel-a-píxel. Sin embargo, más profundidad no garantiza mejor desempeño — con imágenes de 28×28 y ~4,700 ejemplos, una sola capa convolucional ya captura la mayoría de los patrones relevantes.

La convolución no sería apropiada en datos sin estructura espacial local (datos tabulares), en problemas donde la posición absoluta es información relevante, o en tareas con dependencias de largo alcance entre elementos no locales (por eso los Transformers superan a las CNN en NLP). Interpretación completa y razonada en `notebooks/eda.ipynb`, sección 5.

## 6. Despliegue en SageMaker

El modelo CNN se entrenó como un Training Job de SageMaker (`ml.m5.large`, ~3 minutos de cómputo) y se desplegó en un endpoint de inferencia en tiempo real (`ml.m5.large`), probado exitosamente con imágenes reales del set de test. Notebook completo del proceso en `notebooks/sagemaker_training_deploy.ipynb`; evidencia del entrenamiento completado en `notebooks/Training job completed.png`.

> **Nota:** el endpoint se eliminó tras las pruebas para no incurrir en costos innecesarios sobre el presupuesto del AWS Academy Learner Lab.

