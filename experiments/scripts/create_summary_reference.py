import argparse
import json
from pathlib import Path


def parse_gt_line(line: str):
    line = line.strip()

    if not line or "|" not in line:
        return None

    left, text = line.split("|", 1)
    parts = left.strip().split()

    if len(parts) < 3:
        return None

    return {
        "start": float(parts[0]),
        "end": float(parts[1]),
        "speaker": " ".join(parts[2:]).strip().upper(),
        "text": text.strip(),
    }


def load_interventions(gt_path: Path, target_speaker: str):
    interventions = []

    with gt_path.open("r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_gt_line(line)

            if parsed is None:
                continue

            if parsed["speaker"] != target_speaker:
                continue

            interventions.append({
                "id": len(interventions) + 1,
                "selected": False,
                "start": parsed["start"],
                "end": parsed["end"],
                "speaker": parsed["speaker"],
                "text": parsed["text"],
            })

    return interventions


def main():
    parser = argparse.ArgumentParser(
        description="Crea un JSON para anotar manualmente el resumen extractivo de referencia."
    )
    parser.add_argument(
        "--gt",
        default="ground_truth/consulta1_groundtruth.tsv",
        help="Archivo ground truth de entrada.",
    )
    parser.add_argument(
        "--speaker",
        default="PACIENTE",
        help="Locutor objetivo para el resumen extractivo.",
    )
    parser.add_argument(
        "--out",
        default="ground_truth/consulta1_patient_summary_reference.json",
        help="JSON de salida para anotación manual.",
    )

    args = parser.parse_args()

    gt_path = Path(args.gt)
    out_path = Path(args.out)
    target_speaker = args.speaker.strip().upper()

    interventions = load_interventions(
        gt_path=gt_path,
        target_speaker=target_speaker,
    )

    reference = {
        "metadata": {
            "source": str(gt_path),
            "speaker": target_speaker,
            "created_by": "manual_annotation",
            "summary_type": "extractive",
            "version": 1,
            "instructions": (
                "Marcar selected=true únicamente en las intervenciones literales "
                "del paciente que deban formar parte del resumen de referencia."
            ),
        },
        "interventions": interventions,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(reference, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Intervenciones del locutor {target_speaker}: {len(interventions)}")
    print(f"JSON generado: {out_path}")
    print("Edita el archivo y cambia selected=false por selected=true en las frases relevantes.")


if __name__ == "__main__":
    main()