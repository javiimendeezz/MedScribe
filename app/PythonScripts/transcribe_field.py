# -*- coding: utf-8 -*-

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_whisperx(audio_path: Path, out_dir: Path, model: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "whisperx",
        str(audio_path),
        "--model", model,
        "--language", "es",
        "--device", "cpu",
        "--compute_type", "int8",
        "--output_dir", str(out_dir),
        "--task", "transcribe",
    ]

    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)

    json_path = out_dir / f"{audio_path.stem}.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    text = " ".join(
        (seg.get("text") or "").strip()
        for seg in data.get("segments", [])
        if (seg.get("text") or "").strip()
    ).strip()

    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="small")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    out_path = Path(args.out)

    text = run_whisperx(
        audio_path=audio_path,
        out_dir=out_path.parent / "whisperx_field",
        model=args.model,
    )

    out = {
        "status": "ok",
        "text": text,
    }

    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()