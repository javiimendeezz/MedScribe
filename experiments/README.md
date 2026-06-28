# Descripción

Este repositorio contiene el entorno experimental desarrollado para el Trabajo Fin de Grado.

El objetivo es evaluar un pipeline completamente local para el procesamiento de consultas médicas compuesto por:

- reconocimiento automático del habla;
- diarización de locutores;
- generación de resúmenes extractivos del paciente.

Todos los experimentos son reproducibles mediante los scripts incluidos en el repositorio.

## Estructura

```text
experiments/
├── audio/
│   ├── raw/              # Audios originales
│   ├── normalized/       # Audios convertidos a WAV 16 kHz mono
│   └── clips/            # Fragmentos utilizados en experimentos
├── figures/              # Figuras generadas
├── ground_truth/         # Transcripciones manuales de referencia
├── runs/                 # Resultados generados por los modelos
├── scripts/              # Scripts de ejecución y evaluación
├── tools/                # Modelos externos: Vosk, whisper.cpp, etc.
├── audio_manifest.csv    # Inventario de audios utilizados
├── requirements.txt      # Dependencias directas
├── requirements-lock.txt # Entorno congelado completo
└── README.md
```

## Preparación del entorno

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

FFmpeg debe estar instalado en el sistema y disponible desde terminal.

## Normalización del audio

Todos los experimentos utilizan audio WAV PCM, mono, 16 kHz.

```bash
ffmpeg -y \
  -i audio/raw/consulta1.wav \
  -ac 1 \
  -ar 16000 \
  -c:a pcm_s16le \
  audio/normalized/consulta1_16k_mono.wav
```

## Modelos ASR evaluados

### WhisperX

Modelos:

* base
* small
* medium

```bash
./.venv/Scripts/python scripts/run_whisperx.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model base \
  --output_dir runs/whisperx_base

./.venv/Scripts/python scripts/run_whisperx.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model small \
  --output_dir runs/whisperx_small

./.venv/Scripts/python scripts/run_whisperx.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model medium \
  --output_dir runs/whisperx_medium
```

Cada ejecución genera transcripción, segmentos, subtítulos y metadatos.

### Vosk

```bash
./.venv/Scripts/python scripts/run_vosk.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model_path tools/vosk_models/vosk-model-small-es-0.42 \
  --output_dir runs/vosk
```

### whisper.cpp

Modelos cuantizados:

* tiny
* base
* small

```bash
./.venv/Scripts/python scripts/run_whispercpp.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model tiny \
  --output_dir runs/whispercpp_tiny

./.venv/Scripts/python scripts/run_whispercpp.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model base \
  --output_dir runs/whispercpp_base

./.venv/Scripts/python scripts/run_whispercpp.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model small \
  --output_dir runs/whispercpp_small
```

## Evaluación ASR frente al ground truth

Audio de referencia:

```text
audio/normalized/consulta1_16k_mono.wav
```

Ground truth:

```text
ground_truth/consulta1_groundtruth.tsv
```

Comparación:

```bash
./.venv/Scripts/python scripts/compare_models_with_gt.py
```

El script calcula:

* WER
* CER
* tiempo de ejecución
* RTF
* diferencia de palabras
* detección de repeticiones/alucinaciones

Salidas generadas:

```text
runs/results/comparison.csv
runs/results/comparison.json
runs/results/comparison_main.tex
runs/results/comparison_hallucinations.tex
figures/asr_error_metrics.png
figures/asr_execution_time.png
figures/asr_time_vs_wer.png
figures/asr_rtf.png
figures/asr_rtf_vs_wer.png
```

## Evaluación de captura de audio

### Posicionamiento del micrófono cableado

```bash
./.venv/Scripts/python scripts/evaluate_mic_positions.py \
  --audio_a "audio/raw/Prueba 3.mp3" \
  --audio_b "audio/raw/Prueba 4.mp3" \
  --label_a punto_A \
  --label_b punto_B \
  --whisperx_model small \
  --out_dir runs/mic_eval
```

Se evalúan:

* volumen medio
* volumen máximo
* proporción de silencio
* estabilidad textual

### Cable frente a Bluetooth

El mismo script se emplea para comparar la mejor posición del micrófono cableado frente al dispositivo Bluetooth.

## Diarización

Una vez seleccionado el modelo ASR mediante la evaluación frente al *ground truth*, se incorporó una etapa de diarización de locutores con el objetivo de separar automáticamente las intervenciones de cada participante de la consulta. Esta etapa constituye el paso previo necesario para la generación de resúmenes específicos por locutor.

El *pipeline* adoptado utiliza WhisperX junto con los modelos de diarización de **pyannote.audio**, obteniendo para cada segmento transcrito el intervalo temporal y el identificador del locutor correspondiente.

El *ground truth* de `consulta1` contiene, además de la transcripción manual, la información temporal y el locutor de cada intervención, por lo que permite evaluar la diarización de forma objetiva.

Formato del *ground truth*:

```text
inicio    fin    LOCUTOR | texto
```

### Locutores considerados

Aunque la consulta analizada contiene principalmente dos interlocutores (médico y paciente), en un entorno clínico real pueden intervenir otras personas, como acompañantes, personal de enfermería, personal administrativo o médicos en formación. Por este motivo, el *ground truth* agrupa estas intervenciones bajo la etiqueta **DESCONOCIDO**, ya que no forman parte del objetivo principal del sistema y serán descartadas durante la fase de resumen extractivo.

Las clases utilizadas durante la evaluación son:

* **MEDICO**
* **PACIENTE**
* **DESCONOCIDO**

### Metodología de evaluación

La evaluación desarrollada combina métricas temporales propias con métricas oficiales de diarización.

En primer lugar, los identificadores generados automáticamente por WhisperX (`SPEAKER_00`, `SPEAKER_01`, etc.) se asignan a las clases del *ground truth* mediante un mapeo automático basado en el mayor solapamiento temporal entre segmentos.

Posteriormente se realiza una evaluación temporal mediante un muestreo uniforme de la línea temporal de la consulta, permitiendo calcular:

* Accuracy temporal.
* Tasa de confusión entre locutores.
* Tasa de tiempo no detectado.
* Accuracy individual para cada clase.
* Matriz de confusión temporal.

Además, la implementación incorpora las métricas oficiales proporcionadas por **pyannote.metrics**:

* **DER (Diarization Error Rate)**.
* **JER (Jaccard Error Rate)**.

Estas métricas complementan la evaluación temporal desarrollada específicamente para este trabajo.

### Sensibilidad al collar temporal

Las transiciones entre interlocutores en conversaciones espontáneas suelen presentar interrupciones, solapamientos y pequeñas imprecisiones temporales. Por este motivo, se estudió la influencia del parámetro *collar*, que excluye de la evaluación un intervalo alrededor de cada cambio de locutor.

El script permite ejecutar automáticamente un análisis de sensibilidad para distintos valores de *collar*, generando tablas y figuras que muestran la evolución de:

* Accuracy temporal.
* Confusión.
* Tiempo no detectado.
* Accuracy por clase.

Este análisis facilita seleccionar un valor de *collar* adecuado y comprobar la estabilidad de las métricas obtenidas.

### Visualización de resultados

La evaluación genera automáticamente distintos recursos gráficos para documentar los resultados obtenidos:

* evolución de las métricas frente al *collar*;
* accuracy por clase;
* matriz de confusión temporal;
* representación temporal del *ground truth* y de la diarización obtenida.

Todas las figuras se exportan tanto en formato PNG como en formato PDF vectorial para su incorporación directa en la memoria del TFG.

### Reproducción de los experimentos

#### 1. Generar la transcripción diarizada

```bash
./.venv/Scripts/python scripts/run_whisperx.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model small \
  --diarize \
  --output_dir runs/whisperx_small_diarization
```

#### 2. Evaluar la diarización

```bash
./.venv/Scripts/python scripts/evaluate_diarization.py \
  --gt ground_truth/consulta1_groundtruth.tsv \
  --pred runs/whisperx_small_diarization/consulta1_16k_mono.json \
  --collar 0.5 \
  --resolution 0.1 \
  --collars 0 0.25 0.5 0.75 1.0 \
  --out_dir runs/diarization_eval
```

La evaluación genera automáticamente:

* métricas temporales;
* métricas oficiales (DER y JER);
* análisis de sensibilidad al *collar*;
* matriz de confusión;
* representación temporal de la diarización;
* tablas en CSV, JSON y LaTeX;
* figuras en PNG y PDF vectorial.

#### 3. Diarización con número de locutores fijado (opcional)

```bash
./.venv/Scripts/python scripts/run_whisperx.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model small \
  --diarize \
  --num_speakers 3 \
  --output_dir runs/whisperx_small_diarization_3spk
```

Esta ejecución permite comparar el comportamiento de la diarización automática frente a una configuración donde se fija previamente el número esperado de locutores.


### Integración con el resumen extractivo

El resultado final de esta etapa consiste en una transcripción donde cada intervención queda asociada a un locutor.

Esta información constituye la entrada del siguiente bloque del sistema, dedicado al resumen extractivo por locutor. El objetivo principal será generar un resumen formado exclusivamente por intervenciones literales del **PACIENTE**, descartando automáticamente las pertenecientes al médico y al resto de participantes.

# Resumen extractivo del paciente

El objetivo del sistema es generar un resumen extractivo formado exclusivamente por intervenciones literales del paciente a partir de una consulta previamente transcrita y diarizada.

El flujo completo es:

```text
Audio
    ↓
ASR
    ↓
Diarización
    ↓
Intervenciones del paciente
    ↓
Resumen extractivo
```

## Resumen de referencia

Para evaluar objetivamente los distintos métodos de resumen se construyó un resumen de referencia (*gold standard*) a partir del *ground truth*. Cada intervención del paciente incluye su identificador, intervalo temporal, texto y una marca indicando si pertenece o no al resumen de referencia.

Archivo:

```text
ground_truth/consulta1_patient_summary_reference.json
```

El resumen de referencia puede generarse mediante:

```bash
./.venv/Scripts/python scripts/create_summary_reference.py
```

## Métodos implementados

Actualmente el repositorio incluye los siguientes métodos de resumen extractivo:

| Método              | Tipo                   |
| ------------------- | ---------------------- |
| Heurístico          | Basado en reglas       |
| TF-IDF              | Estadístico            |
| TextRank            | Grafo                  |
| Embedding centroide | Semántico              |
| Embedding Queries   | Recuperación semántica |
| Híbrido             | Reglas + embeddings    |


Todos los métodos generan un JSON normalizado con las intervenciones seleccionadas y la información necesaria para su evaluación.

## Selección automática del tamaño del resumen

El sistema permite dos modos de funcionamiento:

- **Modo fijo**, indicando explícitamente el número de intervenciones (`top_k`).
- **Modo automático**, calculando el tamaño del resumen como una fracción del número de intervenciones del paciente, acotada entre un mínimo y un máximo configurables.

Esto permite adaptar automáticamente el tamaño del resumen a consultas de distinta longitud.

## Evaluación

La evaluación calcula Precision, Recall, F1 y la matriz de aciertos y errores respecto al resumen de referencia.

Además se generan automáticamente:

- tablas CSV;
- tablas LaTeX;
- figuras PNG y PDF;
- análisis cualitativo de las intervenciones seleccionadas.

## Experimentos disponibles

El repositorio incluye scripts para:

- evaluar un método de resumen;
- estudiar la influencia del parámetro α del método híbrido;
- analizar el efecto del número de intervenciones seleccionadas (`top_k`);
- comparar automáticamente todos los métodos implementados.

## Reproducción de los experimentos

### Generar un resumen

```bash
./.venv/Scripts/python scripts/extractive_summary.py \
  --source gt \
  --input ground_truth/consulta1_patient_summary_reference.json \
  --speaker PACIENTE \
  --method hybrid \
  --alpha 0.3 \
  --top_k_mode ratio \
  --summary_ratio 0.16 \
  --min_k 5 \
  --max_k 25 \
  --out_dir runs/summaries/gt_hybrid
```

### Evaluar el resumen

```bash
./.venv/Scripts/python scripts/evaluate_summary.py \
  --reference ground_truth/consulta1_patient_summary_reference.json \
  --prediction runs/summaries/gt_hybrid/hybrid_summary.json \
  --out_dir runs/summary_eval/gt_hybrid
```

### Barrido del parámetro α

```bash
./.venv/Scripts/python scripts/sweep_hybrid_summary.py
```

### Barrido del número de intervenciones

```bash
./.venv/Scripts/python scripts/sweep_summary_topk.py
```

### Comparación entre métodos

```bash
./.venv/Scripts/python scripts/compare_summary_methods.py
```

Todos los experimentos generan automáticamente los resultados necesarios para la memoria del TFG, incluyendo archivos JSON, tablas CSV y LaTeX, figuras en formato vectorial (PDF) y análisis cualitativos.