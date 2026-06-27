import argparse
import json
from pathlib import Path


def load_summary_reference(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))

    interventions = data["interventions"]

    return [
        {
            "id": item["id"],
            "start": item["start"],
            "end": item["end"],
            "speaker": item["speaker"],
            "text": item["text"],

            # Gold standard
            "reference_selected": item.get("selected", False),

            # Predicción del resumidor
            "score": None,
            "selected": False,
            "summary_method": None,

            # Información adicional específica del algoritmo
            "features": {},
        }
        for item in interventions
    ]


def save_normalized_interventions(interventions, out_path: Path, source: str, speaker: str):
    output = {
        "metadata": {
            "source": source,
            "speaker": speaker,
            "type": "normalized_interventions",
            "summary_type": "extractive",
        },
        "interventions": interventions,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Prepara intervenciones normalizadas para resumen extractivo."
    )
    parser.add_argument(
        "--source",
        choices=["gt"],
        default="gt",
        help="Fuente de las intervenciones. Por ahora solo ground truth.",
    )
    parser.add_argument(
        "--input",
        default="ground_truth/consulta1_patient_summary_reference.json",
        help="JSON de referencia con intervenciones anotadas.",
    )
    parser.add_argument(
        "--speaker",
        default="PACIENTE",
        help="Locutor objetivo.",
    )
    parser.add_argument(
        "--out_dir",
        default="runs/summaries/normalized_gt",
        help="Carpeta de salida.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_path = out_dir / "normalized_interventions.json"

    if args.source == "gt":
        interventions = load_summary_reference(input_path)
    else:
        raise ValueError(f"Fuente no soportada: {args.source}")

    save_normalized_interventions(
        interventions=interventions,
        out_path=out_path,
        source=args.source,
        speaker=args.speaker,
    )

    selected = [
    i for i in interventions
    if i["reference_selected"]
    ]

    print("\n=== INTERVENCIONES NORMALIZADAS ===")
    print(f"Fuente: {args.source}")
    print(f"Locutor: {args.speaker}")
    print(f"Intervenciones totales: {len(interventions)}")
    print(f"Intervenciones marcadas como referencia: {len(selected)}")
    print(f"Archivo generado: {out_path}")


if __name__ == "__main__":
    main()