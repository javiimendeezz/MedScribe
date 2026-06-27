import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


FIGURES_DIR = Path("figures")
EXPORT_PDF = True
EXPORT_PNG = True


def save_figure(name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if EXPORT_PDF:
        plt.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")

    if EXPORT_PNG:
        plt.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")

    plt.close()


def load_reference_ids(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))

    return {
        item["id"]
        for item in data["interventions"]
        if item.get("selected", False)
    }


def load_prediction_ids(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))

    return {
        item["id"]
        for item in data["interventions"]
        if item.get("selected", False)
    }


def evaluate_summary(reference_ids, prediction_ids):
    tp_ids = sorted(reference_ids & prediction_ids)
    fp_ids = sorted(prediction_ids - reference_ids)
    fn_ids = sorted(reference_ids - prediction_ids)

    precision = len(tp_ids) / len(prediction_ids) if prediction_ids else 0.0
    recall = len(tp_ids) / len(reference_ids) if reference_ids else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_reference": len(reference_ids),
        "n_prediction": len(prediction_ids),
        "n_tp": len(tp_ids),
        "n_fp": len(fp_ids),
        "n_fn": len(fn_ids),
        "tp_ids": tp_ids,
        "fp_ids": fp_ids,
        "fn_ids": fn_ids,
    }


def save_outputs(metrics: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "summary_eval_metrics.json"
    csv_path = out_dir / "summary_eval_metrics.csv"
    tex_path = out_dir / "summary_eval_metrics.tex"

    json_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    df = pd.DataFrame([{
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "n_reference": metrics["n_reference"],
        "n_prediction": metrics["n_prediction"],
        "n_tp": metrics["n_tp"],
        "n_fp": metrics["n_fp"],
        "n_fn": metrics["n_fn"],
    }])

    df.to_csv(csv_path, index=False, encoding="utf-8")

    latex_df = df.rename(columns={
        "precision": "Precisión",
        "recall": "Recall",
        "f1": "F1",
        "n_reference": "Referencia",
        "n_prediction": "Predicción",
        "n_tp": "TP",
        "n_fp": "FP",
        "n_fn": "FN",
    })

    latex_df.to_latex(
        tex_path,
        index=False,
        float_format="%.3f",
        caption="Evaluación del resumen extractivo frente al resumen de referencia.",
        label="tab:summary_eval",
        escape=True,
    )

    return json_path, csv_path, tex_path


def plot_summary_metrics(metrics: dict, name: str):
    labels = ["Precisión", "Recall", "F1"]
    values = [
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
    ]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(labels, values)
    plt.ylim(0, 1)
    plt.ylabel("Valor")
    plt.title("Evaluación del resumen extractivo")
    plt.grid(axis="y", alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    save_figure(name)


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa un resumen extractivo frente a un resumen de referencia."
    )
    parser.add_argument(
        "--reference",
        default="ground_truth/consulta1_patient_summary_reference.json",
        help="JSON con el resumen extractivo de referencia.",
    )
    parser.add_argument(
        "--prediction",
        required=True,
        help="JSON generado por un método de resumen extractivo.",
    )
    parser.add_argument(
        "--out_dir",
        default="runs/summary_eval",
        help="Carpeta de salida.",
    )
    parser.add_argument(
        "--figure_name",
        default="summary_eval_metrics",
        help="Nombre base de la figura generada.",
    )

    args = parser.parse_args()

    reference_path = Path(args.reference)
    prediction_path = Path(args.prediction)
    out_dir = Path(args.out_dir)

    reference_ids = load_reference_ids(reference_path)
    prediction_ids = load_prediction_ids(prediction_path)

    metrics = evaluate_summary(
        reference_ids=reference_ids,
        prediction_ids=prediction_ids,
    )

    json_path, csv_path, tex_path = save_outputs(metrics, out_dir)
    plot_summary_metrics(metrics, args.figure_name)

    print("\n=== EVALUACIÓN RESUMEN EXTRACTIVO ===\n")
    print(f"Referencia: {reference_path}")
    print(f"Predicción: {prediction_path}")
    print()
    print(f"Precisión: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1: {metrics['f1']:.3f}")
    print()
    print(f"Referencia seleccionada: {metrics['n_reference']}")
    print(f"Predicción seleccionada: {metrics['n_prediction']}")
    print(f"TP: {metrics['n_tp']} | FP: {metrics['n_fp']} | FN: {metrics['n_fn']}")
    print()
    print(f"TP IDs: {metrics['tp_ids']}")
    print(f"FP IDs: {metrics['fp_ids']}")
    print(f"FN IDs: {metrics['fn_ids']}")
    print()
    print("Archivos generados:")
    print(f"- {json_path}")
    print(f"- {csv_path}")
    print(f"- {tex_path}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.png'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.pdf'}")


if __name__ == "__main__":
    main()