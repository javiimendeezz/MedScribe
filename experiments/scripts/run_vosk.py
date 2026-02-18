import argparse
import json
import platform
import time
import wave
from pathlib import Path

from vosk import Model, KaldiRecognizer


def wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main():
    ap = argparse.ArgumentParser(description="Runner Vosk: ASR + tiempo + meta.json")
    ap.add_argument("--audio", required=True, help="Ruta a WAV mono PCM 16-bit (recomendado 16kHz).")
    ap.add_argument("--model_path", required=True, help="Carpeta del modelo Vosk.")
    ap.add_argument("--output_dir", required=True, help="Carpeta destino (p.ej. runs/vosk).")
    ap.add_argument("--sample_rate", type=int, default=16000, help="Sample rate esperado por el recognizer.")
    args = ap.parse_args()

    audio_path = Path(args.audio)
    model_path = Path(args.model_path)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not audio_path.exists():
        raise FileNotFoundError(f"No existe el audio: {audio_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"No existe el modelo: {model_path}")

    base = audio_path.stem

    # Cargar modelo
    model = Model(str(model_path))

    # Abrir WAV
    with wave.open(str(audio_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        comptype = wf.getcomptype()

        if comptype != "NONE":
            raise ValueError(f"El WAV debe ser PCM sin compresión. comptype={comptype}")
        if channels != 1:
            raise ValueError(f"El WAV debe ser mono (1 canal). channels={channels}")
        if sampwidth != 2:
            raise ValueError(f"El WAV debe ser PCM 16-bit (2 bytes). sampwidth={sampwidth}")

        rec = KaldiRecognizer(model, args.sample_rate)
        rec.SetWords(True)

        start = time.perf_counter()

        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            rec.AcceptWaveform(data)

        final = rec.FinalResult()
        end = time.perf_counter()

    exec_seconds = end - start

    # Parsear salida final
    try:
        final_obj = json.loads(final)
    except json.JSONDecodeError:
        final_obj = {"text": str(final)}

    text = (final_obj.get("text") or "").strip()

    # Guardar outputs
    txt_path = out_dir / f"{base}.txt"
    json_path = out_dir / f"{base}.json"
    meta_path = out_dir / f"{base}.meta.json"

    txt_path.write_text(text + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(final_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "engine": "vosk",
        "vosk_model_path": str(model_path),
        "audio": str(audio_path),
        "audio_duration_seconds": wav_duration_seconds(audio_path),
        "sample_rate_expected": args.sample_rate,
        "execution_time_seconds": exec_seconds,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Tiempo de ejecución: {exec_seconds:.2f} segundos")
    print(f"Texto: {txt_path}")
    print(f"JSON : {json_path}")
    print(f"Meta : {meta_path}")


if __name__ == "__main__":
    main()

