# Proyecto Final — Introducción a Deep Learning

Implementación, entrenamiento y análisis de **tres arquitecturas de redes neuronales profundas** aplicadas a tres problemas reales y a tres tipos de datos distintos: **datos tabulares** médicos, **imágenes** de señales de tráfico y **texto** de redes sociales.

- **Estudiante:** Magdiel Asicona
- **Framework:** PyTorch
- **Notebooks:** [`01_MLP.ipynb`](notebooks/01_MLP.ipynb) · [`02_CNN.ipynb`](notebooks/02_CNN.ipynb) · [`03_RNN.ipynb`](notebooks/03_RNN.ipynb)

---

## Resumen de resultados

| # | Modelo | Problema | Resultado en test | Baseline (modelo simple de referencia) |
|---|---|---|---|---|
| 01 | **MLP** | Predecir enfermedad cardiovascular a partir de un chequeo médico | **Accuracy 73.1 %** · F1 0.715 · ROC-AUC 0.796 | Regresión logística: 72.4 % · F1 0.703 · AUC 0.788 |
| 02 | **CNN** | Reconocer 43 tipos de señales de tráfico en fotografías | **Accuracy 98.2 %** · F1 macro 0.967 | MLP sobre píxeles: 87.0 % · F1 macro 0.825 |
| 03 | **LSTM / GRU** | Clasificar el sentimiento de tweets sobre aerolíneas (negativo / neutral / positivo) | **Accuracy 81.2 %** · F1 macro 0.764 (BiLSTM + GloVe) | TF-IDF + regresión logística: 79.2 % · F1 macro 0.746 |

---

## Estructura del repositorio

```
deep-learning-project-2026/
├── README.md
├── requirements.txt        # Librerías y versiones exactas
├── notebooks/
│   ├── 01_MLP.ipynb        # Red feedforward  — datos tabulares
│   ├── 02_CNN.ipynb        # Red convolucional — imágenes
│   └── 03_RNN.ipynb        # Red recurrente    — texto
├── figures/                # Gráficas exportadas por los notebooks (usadas en este README)
├── models/                 # Checkpoints .pt (se generan al ejecutar; no se suben a GitHub)
└── data/                   # Datasets (se descargan automáticamente; no se suben a GitHub)
```

Cada notebook es **autocontenido**: descarga sus datos, los explora, los preprocesa, entrena varios modelos, los evalúa y termina con análisis y conclusiones. Todos siguen la misma estructura: introducción → EDA → preprocesamiento → baseline → modelo → entrenamiento y experimentos → evaluación → análisis de errores → conclusiones.

---

## Datasets

### 1. Cardiovascular Disease (MLP)
- **Fuente:** [Kaggle — sulianova/cardiovascular-disease-dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
- **Contenido:** 70,000 pacientes con 11 variables de un chequeo médico básico (edad, sexo, altura, peso, presión sistólica y diastólica, colesterol, glucosa, tabaquismo, alcohol, actividad física) y la variable objetivo `cardio` (0/1).
- **Retos:** **datos sucios**: presiones negativas o de hasta 16,020 mmHg, alturas de 55 cm, casos con la presión diastólica mayor que la sistólica. Se eliminó el 2.1 % de los registros por ser fisiológicamente imposibles. Las clases están balanceadas (50/50).

### 2. GTSRB — German Traffic Sign Recognition Benchmark (CNN)
- **Fuente:** [benchmark.ini.rub.de](https://benchmark.ini.rub.de/gtsrb_dataset.html) (se descarga con `torchvision.datasets.GTSRB`)
- **Contenido:** 26,640 imágenes de entrenamiento y 12,630 de test oficial, de **43 clases** de señales, fotografiadas desde un auto en movimiento.
- **Retos:** desbalance de 10× entre clases, imágenes pequeñas (mediana 43×43 px), el **19.5 % son muy oscuras**, y hay clases casi idénticas (límites de velocidad, señales triangulares de peligro). Las imágenes vienen en **secuencias de 30 fotos de la misma señal física**: dividirlas al azar entre train y validación produciría *data leakage*, así que se dividieron **por secuencia**.

### 3. Twitter US Airline Sentiment (RNN)
- **Fuente:** [Kaggle — crowdflower/twitter-airline-sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
- **Contenido:** 14,640 tweets de febrero de 2015 dirigidos a 6 aerolíneas de EE. UU., etiquetados por personas como negativos (63 %), neutrales (21 %) o positivos (16 %).
- **Retos:** texto informal (menciones, URLs, emojis, abreviaturas, sarcasmo), **desbalance de clases** y **ruido en las etiquetas**: en el 26 % de los tweets los anotadores humanos tuvieron poco acuerdo (confianza < 0.7).

---

## Modelos

### 01 — MLP (Multi-Layer Perceptron)
- **Arquitectura:** `16 entradas → [Linear → BatchNorm → ReLU → Dropout] × 2 (64, 32 neuronas) → 1 salida` (3,393 parámetros).
- **Preprocesamiento:** limpieza de valores imposibles, nueva variable **IMC**, one-hot encoding de colesterol y glucosa, estandarización (ajustada solo con train) y división estratificada 70/15/15.
- **Entrenamiento:** `BCEWithLogitsLoss`, Adam (lr = 1e-3, weight decay 1e-4), batch 256, early stopping (paciencia 10) y checkpoint de la mejor época.
- **Experimentos:** 4 configuraciones (de 641 a 46,465 parámetros y dos learning rates).

### 02 — CNN (Convolutional Neural Network)
- **Arquitectura:** 3 bloques `[Conv3×3 → BN → ReLU → Conv3×3 → BN → ReLU → MaxPool]` con 32 → 64 → 128 filtros, seguidos de un clasificador `Dropout → Linear(2048→256) → ReLU → Dropout → Linear(256→43)` (823 mil parámetros). **Entrenada desde cero.**
- **Preprocesamiento:** recorte de la señal con la ROI anotada, redimensionamiento a 32×32 y normalización por canal. **Data augmentation**: rotación ±15°, traslación, zoom, brillo y contraste. **Sin volteo horizontal**, porque convertiría "gire a la izquierda" en "gire a la derecha".
- **Entrenamiento:** `CrossEntropyLoss`, Adam (lr = 1e-3) con `ReduceLROnPlateau`, batch 128 y early stopping. Se entrenó en la GPU de Apple (MPS), unas 10× más rápido que en CPU.
- **Experimentos:** MLP sobre píxeles (baseline) vs. CNN vs. CNN + augmentation.

### 03 — RNN (LSTM / GRU)
- **Arquitectura:** `Embedding(5,225 palabras × 100) → LSTM bidireccional (128 unidades por dirección) → último hidden state de ambas direcciones → Dropout(0.5) → Linear(256→3)` (759 mil parámetros).
- **Preprocesamiento:** limpieza del texto (entidades HTML, URLs, **menciones eliminadas** para que el modelo no aprenda "esta aerolínea = negativo"), tokenización que conserva signos y emojis, vocabulario construido solo con train (frecuencia ≥ 2) y división estratificada 70/15/15.
- **Manejo de secuencias:** *padding* hasta 33 tokens (percentil 99), longitudes reales y `pack_padded_sequence`, para que la LSTM se detenga en el último token real y no procese el relleno.
- **Entrenamiento:** `CrossEntropyLoss` **con pesos de clase** (por el desbalance), Adam (lr = 1e-3), *gradient clipping* (norma 1.0), batch 64 y early stopping sobre el **F1 macro** de validación.
- **Embeddings preentrenados:** en el modelo final, la capa Embedding se inicializa con **GloVe Twitter** (ver [Uso de modelos preentrenados](#uso-de-modelos-preentrenados)).
- **Experimentos:** LSTM vs. BiLSTM vs. BiGRU, con y sin pesos de clase, y con y sin GloVe (6 configuraciones).

---

## Resultados y análisis

### 01 — MLP: enfermedad cardiovascular

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Regresión logística (baseline) | 72.4 % | 75.1 % | 66.1 % | 0.703 | 0.788 |
| **MLP [64, 32]** | **73.1 %** | **75.3 %** | **68.0 %** | **0.715** | **0.796** |

<p align="center"><img src="figures/mlp_curvas_entrenamiento.png" width="90%"></p>

- El MLP supera al baseline en todas las métricas, pero por poco. **Las 4 arquitecturas probadas convergen al mismo ~74 % en validación**, sin importar su tamaño (de 641 a 46 mil parámetros): el límite lo pone la **información disponible en los datos**, no el modelo. Este techo coincide con lo que se reporta habitualmente para este dataset.
- Las variables más importantes son la presión arterial, la edad, el colesterol y el IMC.
- **Análisis de errores:** el modelo falla sobre todo en la "zona gris" de presión sistólica de 120–139 mmHg (32–37 % de error). Ahí los pacientes se reparten casi a la mitad entre sanos y enfermos.
- **Umbral de decisión:** bajarlo de 0.5 a 0.4 sube el recall de 68 % a 77 %. Para un tamizaje médico, donde no detectar a un enfermo es lo más grave, conviene un umbral menor.

### 02 — CNN: señales de tráfico

| Modelo | Parámetros | Accuracy | F1 macro | Errores (de 12,630) |
|---|---|---|---|---|
| MLP sobre píxeles (baseline) | 1.72 M | 87.0 % | 0.825 | 1,639 |
| CNN | 0.82 M | 97.7 % | 0.958 | 296 |
| **CNN + data augmentation** | **0.82 M** | **98.2 %** | **0.967** | **226** |

<p align="center"><img src="figures/cnn_curvas_entrenamiento.png" width="90%"></p>
<p align="center"><img src="figures/cnn_errores.png" width="95%"></p>

- **La arquitectura convolucional reduce los errores un 82 %** respecto al MLP, con la mitad de parámetros, gracias a los filtros locales y a que comparten pesos en toda la imagen. La **data augmentation** reduce los errores otro 24 %.
- 98.2 % está cerca del **rendimiento humano (~98.8 %)** reportado en el artículo original del benchmark.
- **Análisis de errores:** los errores se concentran en imágenes casi negras o sobreexpuestas y en clases visualmente parecidas. La confusión más frecuente (30 imágenes de "Curva peligrosa izq." clasificadas como "Camino resbaladizo") corresponde muy probablemente a **una sola señal física** fotografiada 30 veces en condiciones de muy poca luz.
- El modelo "sabe" cuándo duda: su confianza promedio es de 99.5 % en los aciertos y de 70.6 % en los errores.

### 03 — RNN: sentimiento en tweets

| Modelo | Accuracy | F1 macro | F1 Negativo | F1 Neutral | F1 Positivo |
|---|---|---|---|---|---|
| Siempre "negativo" | 63.0 % | 0.258 | 0.773 | 0.000 | 0.000 |
| TF-IDF + regresión logística (baseline) | 79.2 % | 0.746 | 0.863 | 0.628 | 0.747 |
| Mejor RNN desde cero (LSTM) | 79.3 % | 0.741 | 0.867 | 0.636 | 0.720 |
| **BiLSTM + GloVe (modelo final)** | **81.2 %** | **0.764** | **0.881** | **0.659** | **0.752** |

<p align="center"><img src="figures/rnn_curvas_entrenamiento.png" width="90%"></p>
<p align="center"><img src="figures/rnn_matriz_confusion.png" width="85%"></p>

- **Entrenadas desde cero, las RNN no superan al baseline TF-IDF:** con ~10,000 tweets, la red ve muchas palabras apenas 2 o 3 veces y no logra aprender su significado. **Con embeddings GloVe, la BiLSTM supera al baseline en todas las métricas y en las tres clases.** El orden de las palabras aporta valor solo cuando el modelo ya sabe qué significa cada palabra.
- **Pesos de clase:** sin ellos, el modelo favorece la clase mayoritaria y el F1 de la clase neutral cae de 0.60 a 0.57.
- **Overfitting:** aparece desde la época ~6 (train 87 % vs. validación ~80 %). El early stopping sobre el F1 conserva los pesos de la época 7.
- **Análisis de errores:** la clase neutral es la más difícil (el 22 % se predice como negativa). El modelo acierta el **89 %** de los tweets en que los anotadores humanos coincidieron, pero solo el 25–63 % de los ambiguos. Algunos "errores" son en realidad **etiquetas incorrectas**: un tweet sarcástico etiquetado como positivo que el modelo clasificó, con razón, como negativo. Falla con el **sarcasmo** y la **doble negación** (*"not bad at all"*).

---

## Instalación y ejecución

### Requisitos
- Python 3.12
- ~3 GB de espacio libre (datasets + embeddings GloVe)
- GPU opcional. La CNN usa automáticamente `cuda` (NVIDIA) o `mps` (Apple Silicon) si están disponibles. El MLP y la RNN se ejecutan en CPU, que para esos modelos resultó más rápida.

### Pasos
```bash
# 1. Clonar el repositorio
git clone https://github.com/f-magdiel/deep-learning-project-2026.git
cd deep-learning-project-2026

# 2. Crear un entorno virtual e instalar las dependencias
python3.12 -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Abrir Jupyter y ejecutar los notebooks (en cualquier orden; son independientes)
jupyter lab
```

**Los datos se descargan automáticamente** la primera vez que se ejecuta cada notebook:

| Notebook | Descarga | Tamaño |
|---|---|---|
| 01 | Dataset de Kaggle vía `kagglehub` (no requiere cuenta) | 3 MB |
| 02 | GTSRB vía `torchvision` | ~300 MB |
| 03 | Dataset de Kaggle vía `kagglehub` + embeddings GloVe Twitter (copia oficial en Hugging Face) | ~1.5 GB |

**Tiempo aproximado de ejecución** (Mac M4 Pro): 01 ≈ 1 min · 02 ≈ 5 min · 03 ≈ 5 min (sin contar las descargas).

**Google Colab:** también funcionan en Colab. Sube el notebook, ejecuta `!pip install kagglehub torchinfo` y, para la CNN, activa la GPU en *Entorno de ejecución → Cambiar tipo de entorno de ejecución*.

**Reproducibilidad:** todas las semillas aleatorias están fijadas (`SEED = 42`) y las versiones de las librerías están en `requirements.txt`.

---

## Conclusiones y aprendizajes

1. **Qué limita el rendimiento depende del problema.** En los tres proyectos, la mayor mejora vino de algo distinto:
   - **MLP:** el límite lo ponían **los datos**. Redes de 641 a 46 mil parámetros llegaron al mismo ~74 %, porque las 11 variables no contienen más información.
   - **CNN:** lo decisivo fue **la arquitectura**. Pasar de un MLP a una red convolucional redujo los errores un 82 %.
   - **RNN:** lo decisivo fue **el conocimiento previo**. Con pocos datos, los embeddings preentrenados aportaron más que cualquier cambio de arquitectura (LSTM vs. GRU, uni- vs. bidireccional).
2. **Un baseline simple da contexto.** Un 73 % parece bajo hasta ver que un modelo lineal logra 72.4 %. En texto, el baseline TF-IDF obligó a buscar una mejora real (GloVe) en lugar de quedarse con una RNN que no aportaba nada.
3. **Entender cómo se recolectaron los datos es parte del modelo:**
   - **Valores imposibles** por errores de captura (presiones de 16,020 mmHg).
   - **Data leakage** por fotogramas casi idénticos de una misma señal: se evitó dividiendo por secuencia.
   - **Atajos:** se eliminaron las menciones a las aerolíneas para que el modelo no las usara en lugar del contenido.
   - **Etiquetas ruidosas** que limitan el techo de cualquier modelo.
4. **Las métricas deben elegirse según el problema:**
   - **F1 macro y pesos de clase** con clases desbalanceadas.
   - **Recall y umbral de decisión** en un contexto médico.
   - **Early stopping** sobre la métrica que realmente importa.
5. **La data augmentation debe respetar el significado de los datos:** voltear horizontalmente una señal de "gire a la izquierda" la convierte en otra señal.
6. **Buenas prácticas que hicieron el trabajo reproducible y eficiente:**
   - semillas fijas y checkpoints de la mejor época;
   - early stopping;
   - elegir CPU o GPU según el modelo (la GPU aceleró 10× la CNN, pero fue más lenta para el MLP y la LSTM).

---

## Uso de modelos preentrenados

El enunciado permite usar transfer learning siempre que se explique qué parte es preentrenada:
- **01 MLP y 02 CNN:** **todo se entrenó desde cero.**
- **03 RNN:** en los experimentos E y F, solo la **inicialización de la capa de Embedding** proviene de **GloVe Twitter** (Pennington et al., 2014). Esos vectores se siguen ajustando durante el entrenamiento. La LSTM/GRU, el clasificador, el vocabulario y todo el preprocesamiento son implementación propia. Los experimentos A–D se entrenaron completamente desde cero y sirven para medir el aporte de GloVe.

---

## Referencias
- Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition.* Neural Networks, 32.
- Pennington, J., Socher, R., & Manning, C. (2014). *GloVe: Global Vectors for Word Representation.* EMNLP.
- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8).
- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP (GRU).
- Documentación de [PyTorch](https://pytorch.org/docs/) y [scikit-learn](https://scikit-learn.org/).
