# Entorno experimental de MedScribe

Esta carpeta contiene los experimentos utilizados para evaluar el pipeline local de MedScribe:

- reconocimiento automático del habla;
- captura y calidad del audio;
- diarización de locutores;
- resumen extractivo del paciente.

Los experimentos no forman parte del flujo obligatorio de ejecución de la aplicación web.

## Estructura

```text
experiments/
├── audio/
│   ├── raw/                         # Audios originales
│   ├── normalized/                  # WAV PCM, mono, 16 kHz
│   └── clips/                       # Fragmentos de prueba
├── figures/                         # Figuras PNG y PDF
├── ground_truth/                    # Referencias manuales
├── resources/                       # Recursos semánticos
├── runs/                            # Salidas y evaluaciones
├── scripts/                         # Ejecución y análisis
├── tools/                           # Vosk y whisper.cpp
├── audio_manifest.csv
├── requirements-nemotron-lock.txt
├── requirements-qwen-lock.txt
└── README.md
```

Las dependencias del entorno estable están en la raíz:

```text
requirements.txt
requirements-lock.txt
```

Los directorios `audio/`, `runs/` y `tools/` pueden quedar fuera del control de versiones por contener datos, modelos o resultados pesados.

## Entornos Python

### Entorno estable

Desde la raíz:

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements-lock.txt
```

Versiones principales:

```text
Python 3.12.6
WhisperX 3.3.4
torch 2.5.1+cpu
torchaudio 2.5.1+cpu
CTranslate2 4.4.0
pyannote.audio 3.4.0
```

Los comandos posteriores se ejecutan desde `experiments/`.

### Entorno Nemotron

Desde la raíz:

```bash
python -m venv .venv_nemotron
.venv_nemotron\Scripts\python -m pip install -r experiments/requirements-nemotron-lock.txt
```

### Entorno Qwen3-ASR

Desde la raíz:

```bash
python -m venv .venv_qwen
.venv_qwen\Scripts\python -m pip install -r experiments/requirements-qwen-lock.txt
```

Nemotron y Qwen3-ASR están aislados porque requieren dependencias diferentes de las utilizadas por la aplicación principal.

## Audio de referencia

La consulta principal tiene una duración de `695.12 s`.

Normalización:

```bash
ffmpeg -y   -i audio/raw/consulta1.wav   -ac 1   -ar 16000   -c:a pcm_s16le   audio/normalized/consulta1_16k_mono.wav
```

Ground truth:

```text
ground_truth/consulta1_groundtruth.tsv
```

Formato:

```text
inicio    fin    LOCUTOR | texto
```

## Modelos ASR evaluados

Se evaluaron nueve configuraciones:

| Familia | Configuraciones |
|---|---|
| WhisperX | base, small, medium |
| Vosk | vosk-model-small-es-0.42 |
| whisper.cpp | tiny, base, small cuantizados |
| NVIDIA Nemotron | Nemotron 3.5 ASR Streaming 0.6B |
| Qwen | Qwen3-ASR 0.6B |

### WhisperX

```bash
../.venv/Scripts/python scripts/run_whisperx.py   --audio audio/normalized/consulta1_16k_mono.wav   --model base   --output_dir runs/whisperx_base

../.venv/Scripts/python scripts/run_whisperx.py   --audio audio/normalized/consulta1_16k_mono.wav   --model small   --output_dir runs/whisperx_small

../.venv/Scripts/python scripts/run_whisperx.py   --audio audio/normalized/consulta1_16k_mono.wav   --model medium   --output_dir runs/whisperx_medium
```

### Vosk

```bash
../.venv/Scripts/python scripts/run_vosk.py   --audio audio/normalized/consulta1_16k_mono.wav   --model_path tools/vosk_models/vosk-model-small-es-0.42   --output_dir runs/vosk
```

### whisper.cpp

```bash
../.venv/Scripts/python scripts/run_whispercpp.py   --audio audio/normalized/consulta1_16k_mono.wav   --model tiny   --output_dir runs/whispercpp_tiny

../.venv/Scripts/python scripts/run_whispercpp.py   --audio audio/normalized/consulta1_16k_mono.wav   --model base   --output_dir runs/whispercpp_base

../.venv/Scripts/python scripts/run_whispercpp.py   --audio audio/normalized/consulta1_16k_mono.wav   --model small   --output_dir runs/whispercpp_small
```

### Nemotron 3.5 ASR Streaming 0.6B

La consulta final se procesó en bloques secuenciales de `30 s` con `1 s` de solapamiento:

```bash
../.venv_nemotron/Scripts/python scripts/run_nemotron_asr_chunked.py
```

Salida:

```text
runs/nemotron_0.6b/consulta1_16k_mono.json
```

La reconstrucción utiliza el máximo solapamiento exacto de palabras. El script sin fragmentación se conserva para pruebas cortas:

```text
scripts/run_nemotron_asr.py
```

### Qwen3-ASR 0.6B

```bash
../.venv_qwen/Scripts/python scripts/run_qwen3_asr_chunked.py
```

Salida:

```text
runs/qwen3_0.6b/consulta1_16k_mono.json
```

El script `run_qwen3_asr.py` no se recomienda para consultas completas en equipos con poca memoria. En el equipo de pruebas alcanzó aproximadamente el `99 %` de RAM sin fragmentación y el `90 %` con fragmentación. Nemotron fragmentado se situó alrededor del `78 %`.

## Evaluación ASR

Desde `experiments/`:

```bash
../.venv/Scripts/python scripts/compare_models_with_gt.py
```

El script calcula:

- WER;
- CER;
- tiempo de procesamiento;
- RTF;
- número de palabras;
- diferencia respecto a la referencia;
- indicadores heurísticos de repetición consecutiva.

La heurística de repetición es un indicador de estabilidad textual. No constituye una métrica estándar de alucinación ni detecta todas las omisiones o sustituciones.

Para Nemotron y Qwen3-ASR deben distinguirse:

- `inference_seconds`: suma de inferencia de los fragmentos;
- `total_seconds`: ejecución interna completa;
- RTF extremo a extremo: `total_seconds / 695.12`.

La tabla principal debe utilizar `total_seconds` para mantener una comparación temporal coherente. Los tiempos de inferencia pueden conservarse como información complementaria.

Salidas:

```text
runs/results/comparison.csv
runs/results/comparison.json
runs/results/comparison_main.tex
runs/results/comparison_hallucinations.tex
figures/asr_error_metrics.png
figures/asr_error_metrics.pdf
figures/asr_execution_time.png
figures/asr_execution_time.pdf
figures/asr_time_vs_wer.png
figures/asr_time_vs_wer.pdf
figures/asr_rtf.png
figures/asr_rtf.pdf
figures/asr_rtf_vs_wer.png
figures/asr_rtf_vs_wer.pdf
```

Las figuras temporales utilizan escala logarítmica cuando es necesario para evitar que el elevado coste de Qwen3-ASR comprima visualmente los demás resultados.

## Evaluación de la captura de audio

```bash
../.venv/Scripts/python scripts/evaluate_mic_positions.py   --audio_a "audio/raw/Prueba 3.mp3"   --audio_b "audio/raw/Prueba 4.mp3"   --label_a punto_A   --label_b punto_B   --whisperx_model small   --out_dir runs/mic_eval
```

Se analizan volumen, silencio, estabilidad textual y similitud entre transcripciones.

## Diarización

Generación:

```bash
../.venv/Scripts/python scripts/run_whisperx.py   --audio audio/normalized/consulta1_16k_mono.wav   --model small   --diarize   --output_dir runs/whisperx_small_diarization
```

Evaluación:

```bash
../.venv/Scripts/python scripts/evaluate_diarization.py   --gt ground_truth/consulta1_groundtruth.tsv   --pred runs/whisperx_small_diarization/consulta1_16k_mono.json   --collar 0.5   --resolution 0.1   --collars 0 0.25 0.5 0.75 1.0   --out_dir runs/diarization_eval
```

Se generan accuracy temporal, confusión, tiempo no detectado, DER, JER, sensibilidad al collar, matriz de confusión, línea temporal, tablas y figuras. Las clases son `MEDICO`, `PACIENTE` y `DESCONOCIDO`.

## Resumen extractivo

Referencia:

```text
ground_truth/consulta1_patient_summary_reference.json
```

Métodos:

| Método | Enfoque |
|---|---|
| Heurístico | Reglas |
| TF-IDF | Estadístico |
| TextRank | Grafo |
| Embedding centroide | Semántico |
| Embedding Queries | Recuperación semántica |
| Híbrido | Reglas y embeddings |

Generación:

```bash
../.venv/Scripts/python scripts/extractive_summary.py   --source gt   --input ground_truth/consulta1_patient_summary_reference.json   --speaker PACIENTE   --method hybrid   --alpha 0.3   --top_k_mode ratio   --summary_ratio 0.16   --min_k 5   --max_k 25   --out_dir runs/summaries/gt_hybrid
```

Evaluación:

```bash
../.venv/Scripts/python scripts/evaluate_summary.py   --reference ground_truth/consulta1_patient_summary_reference.json   --prediction runs/summaries/gt_hybrid/hybrid_summary.json   --out_dir runs/summary_eval/gt_hybrid
```

Experimentos adicionales:

```bash
../.venv/Scripts/python scripts/sweep_hybrid_summary.py
../.venv/Scripts/python scripts/sweep_summary_topk.py
../.venv/Scripts/python scripts/compare_summary_methods.py
```

## Reproducibilidad

- Utilizar `requirements-lock.txt` para el entorno estable.
- Utilizar los locks específicos de Nemotron y Qwen3-ASR.
- Conservar el audio, el ground truth y la duración de referencia.
- Registrar por separado inferencia y tiempo total.
- No comparar como equivalentes ejecuciones con definiciones temporales distintas.
- Mantener CPU y `float32` al reproducir las condiciones originales.
- Documentar cambios en fragmentación, solapamiento o fusión.

## Limitaciones

- El estudio principal utiliza una única consulta de referencia.
- Nemotron y Qwen3-ASR necesitaron fragmentación por memoria.
- La fusión exacta puede conservar duplicaciones o perder continuidad.
- Nemotron produjo una salida vacía en uno de los 24 fragmentos.
- Los resultados describen el hardware y la configuración evaluados y no deben generalizarse directamente a GPU.
