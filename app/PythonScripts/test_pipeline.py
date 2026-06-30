# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from datetime import datetime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    audio_path = Path(args.audio)
    out_path = Path(args.out)

    result = {
        "status": "ok",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "audio_path": str(audio_path),
        "audio_exists": audio_path.exists(),
        "audio_size_bytes": audio_path.stat().st_size if audio_path.exists() else 0,
        "pipeline_stage": "test_transcription_diarization",
        "segments": [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.8, "text": "Buenos días, ¿qué le ocurre?"},
            {"speaker": "SPEAKER_01", "start": 3.0, "end": 6.2, "text": "Me duele al caminar."},
            {"speaker": "SPEAKER_00", "start": 6.5, "end": 9.1, "text": "¿Desde cuándo le pasa?"},
            {"speaker": "SPEAKER_01", "start": 9.4, "end": 12.6, "text": "Desde hace varias semanas."},
            {"speaker": "SPEAKER_00", "start": 13.0, "end": 16.0, "text": "¿Ha tomado alguna medicación?"},
            {"speaker": "SPEAKER_01", "start": 16.4, "end": 19.4, "text": "Me cuesta subir escaleras."},
            {"speaker": "SPEAKER_00", "start": 20.0, "end": 23.0, "text": "Vamos a revisar la exploración."},
            {"speaker": "SPEAKER_01", "start": 23.5, "end": 26.5, "text": "A veces pierdo el equilibrio."},
            {"speaker": "SPEAKER_00", "start": 27.0, "end": 30.0, "text": "Le voy a explicar el plan a seguir."},
            {"speaker": "SPEAKER_01", "start": 30.5, "end": 34.0, "text": "Me preocupa que vaya a más."}
        ]
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()