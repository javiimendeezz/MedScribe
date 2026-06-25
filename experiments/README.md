# Experimentos ASR + Diarización

Este directorio contiene los experimentos realizados para evaluar distintos motores de reconocimiento automático del habla (ASR) y, posteriormente, la diarización de locutores en consultas médicas.

## Estructura del proyecto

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
├── tools/                # Modelos externos (Vosk, whisper.cpp, ...)
├── audio_manifest.csv    # Inventario de audios utilizados
├── requirements.txt
└── README.md
```

---

## Preparación del entorno

Crear un entorno virtual:

```bash
python -m venv .venv
```

Activarlo:

```bash
source .venv/Scripts/activate
```

Instalar dependencias:

```bash
pip install -r requirements.txt
```

---

## Normalización del audio

Todos los experimentos utilizan audio WAV PCM de 16 kHz y un único canal.

```bash
ffmpeg -y \
-i audio/raw/consulta1.wav \
-ac 1 \
-ar 16000 \
-c:a pcm_s16le \
audio/normalized/consulta1_16k_mono.wav
```
## Dependencias

El proyecto incluye dos ficheros de dependencias:

- **requirements.txt**: contiene únicamente las dependencias directas necesarias para ejecutar los experimentos.
- **requirements-lock.txt**: contiene la lista completa de paquetes y versiones del entorno utilizado durante el desarrollo, generada mediante `pip freeze`, con fines de reproducibilidad.
---

# Modelos evaluados

## WhisperX

Se evaluarán los siguientes modelos:

* base
* small
* medium

Todos ellos se ejecutan en CPU utilizando cuantización INT8.

### WhisperX Base

```bash
./.venv/Scripts/python scripts/run_whisperx.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model base \
  --output_dir runs/whisperx_base
```

### WhisperX Small

```bash
./.venv/Scripts/python scripts/run_whisperx.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model small \
  --output_dir runs/whisperx_small
```

### WhisperX Medium

```bash
./.venv/Scripts/python scripts/run_whisperx.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model medium \
  --output_dir runs/whisperx_medium
```

Cada ejecución genera:

* transcripción (.txt)
* subtítulos (.srt y .vtt)
* segmentos (.json)
* metadatos (.meta.json)

Los metadatos incluyen el modelo utilizado y el tiempo de ejecución.

---

## Vosk

```bash
./.venv/Scripts/python scripts/run_vosk.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model_path tools/vosk_models/vosk-model-small-es-0.42 \
  --output_dir runs/vosk
```

---
## whisper.cpp

Se evaluarán los siguientes modelos cuantizados:

- tiny
- base
- small

Todos los experimentos se ejecutan mediante el script `run_whispercpp.py`, que automatiza la ejecución de `whisper.cpp`, mide el tiempo de ejecución y genera un archivo `*.meta.json` con los metadatos del experimento.

### Tiny

```bash
./.venv/Scripts/python scripts/run_whispercpp.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model tiny \
  --output_dir runs/whispercpp_tiny
```

### Base

```bash
./.venv/Scripts/python scripts/run_whispercpp.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model base \
  --output_dir runs/whispercpp_base
```

### Small

```bash
./.venv/Scripts/python scripts/run_whispercpp.py \
  --audio audio/normalized/consulta1_16k_mono.wav \
  --model small \
  --output_dir runs/whispercpp_small
```

Cada ejecución genera automáticamente:

- Transcripción (`.txt`)
- Subtítulos (`.srt`)
- Subtítulos WebVTT (`.vtt`)
- Metadatos del experimento (`.meta.json`)

Los modelos utilizados son:

| Parámetro | Modelo cargado |
|-----------|----------------|
| `tiny` | `ggml-tiny-q5_1.bin` |
| `base` | `ggml-base-q5_1.bin` |
| `small` | `ggml-small-q5_1.bin` |
---

# Evaluación frente al ground truth

El audio de referencia es:

```
audio/normalized/consulta1_16k_mono.wav
```

La transcripción manual se encuentra en:

```
ground_truth/consulta1_groundtruth.tsv
```

A partir de estos archivos se calcularán:

* Word Error Rate (WER)
* Character Error Rate (CER)
* Tiempo de ejecución
* Estabilidad de la transcripción
* Análisis cualitativo de errores clínicamente relevantes

---

# Evaluación de la captura de audio

## Posicionamiento del micrófono cableado

Se comparan dos posiciones del micrófono mediante:

```bash
./.venv/Scripts/python scripts/evaluate_mic_positions.py \
  --audio_a "audio/raw/Prueba 3.mp3" \
  --audio_b "audio/raw/Prueba 4.mp3" \
  --label_a punto_A \
  --label_b punto_B \
  --whisperx_model small \
  --out_dir runs/mic_eval
```

Se analizan:

* volumen medio
* volumen máximo
* proporción de silencio
* estabilidad del texto generado

---

## Comparación cable vs Bluetooth

El mismo script se empleará para comparar el mejor posicionamiento del micrófono cableado con el dispositivo Bluetooth.

---

# Próximas fases

Una vez seleccionado el modelo ASR con mejor compromiso entre precisión y coste computacional, se evaluará la diarización de locutores utilizando WhisperX y se comparará con la anotación manual del ground truth para el desarrollo del sistema de resumen extractivo por hablante.

