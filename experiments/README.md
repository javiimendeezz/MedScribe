# Experimentos ASR + Diarización

## Entorno
Crear entorno:
- `python -m venv .venv`
- instalar dependencias: `pip install -r requirements.txt`

## Transcripción en CPU (recomendado)
WhisperX en CPU requiere `--compute_type int8`:

```bash
./.venv/Scripts/python -m whisperx audio/consulta1.wav --model small --language es --device cpu --compute_type int8 --output_dir preds --task transcribe
