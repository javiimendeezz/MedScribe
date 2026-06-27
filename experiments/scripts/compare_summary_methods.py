import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


FIGURES_DIR = Path("figures")


METHODS = {
    "heuristic": "runs/summary_eval/gt_heuristic/summary_eval_metrics.json",
    "tfidf": "runs/summary_eval/gt_tfidf/summary_eval_metrics.json",
    "textrank": "runs/summary_eval/gt_textrank/summary_eval_metrics.json",
    "embedding_queries": "runs/summary_eval/gt_embedding_queries/summary_eval_metrics.json",
    "hybrid_best": "runs/summary_eval/hybrid_sweep/best_alpha.json",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_reference(path: Path):
    data = load_json(path)
    return {item["id"]: item for item in data["interventions"]}


def save_figure(df: pd.DataFrame, figure_name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(df["method"], df["f1"])

    plt.ylim(0, 1)
    plt.ylabel("F1")
    plt.title("Comparación de métodos de resumen extractivo")
    plt.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=30, ha="right")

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
    plt.savefig(FIGURES_DIR / f"{figure_name}.pdf", bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{figure_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def build_method_table():
    rows = []

    for method, path_str in METHODS.items():
        path = Path(path_str)
        if not path.exists():
            continue

        data = load_json(path)

        rows.append({
            "method": method,
            "precision": data["precision"],
            "recall": data["recall"],
            "f1": data["f1"],
            "tp": data["n_tp"],
            "fp": data["n_fp"],
            "fn": data["n_fn"],
            "alpha": data.get("alpha", None),
        })

    return pd.DataFrame(rows)


def save_qualitative_report(reference_items, baseline_metrics, hybrid_metrics, out_path: Path):
    baseline_tp = set(baseline_metrics["tp_ids"])
    baseline_fp = set(baseline_metrics["fp_ids"])
    hybrid_tp = set(hybrid_metrics["tp_ids"])
    hybrid_fp = set(hybrid_metrics["fp_ids"])

    newly_recovered = sorted(hybrid_tp - baseline_tp)
    lost_correct = sorted(baseline_tp - hybrid_tp)
    removed_fp = sorted(baseline_fp - hybrid_fp)
    new_fp = sorted(hybrid_fp - baseline_fp)

    lines = []

    lines.append(r"\subsection{Análisis cualitativo del método híbrido}")
    lines.append("")
    lines.append(
        "Se comparó el método híbrido con el baseline heurístico para analizar "
        "qué intervenciones clínicas fueron recuperadas o descartadas tras incorporar "
        "el componente semántico basado en embeddings."
    )
    lines.append("")

    def add_block(title, ids):
        lines.append(rf"\paragraph{{{title}}}")
        lines.append("")
        if not ids:
            lines.append("No se identificaron intervenciones en esta categoría.")
            lines.append("")
            return

        lines.append(r"\begin{itemize}")
        for item_id in ids:
            text = reference_items[item_id]["text"].replace("_", r"\_")
            lines.append(rf"  \item \textbf{{ID {item_id}}}: {text}")
        lines.append(r"\end{itemize}")
        lines.append("")

    add_block("Intervenciones correctas recuperadas por el híbrido", newly_recovered)
    add_block("Intervenciones correctas perdidas por el híbrido", lost_correct)
    add_block("Falsos positivos eliminados respecto al heurístico", removed_fp)
    add_block("Nuevos falsos positivos introducidos por el híbrido", new_fp)

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Compara métodos de resumen extractivo y genera tablas/figuras."
    )
    parser.add_argument(
        "--reference",
        default="ground_truth/consulta1_patient_summary_reference.json",
    )
    parser.add_argument(
        "--out_dir",
        default="runs/summary_eval/method_comparison",
    )
    parser.add_argument(
        "--figure_name",
        default="summary_methods_comparison",
    )

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_method_table()

    df.to_csv(out_dir / "summary_methods_comparison.csv", index=False, encoding="utf-8")

    latex_df = df.rename(columns={
        "method": "Método",
        "precision": "Precisión",
        "recall": "Recall",
        "f1": "F1",
        "tp": "TP",
        "fp": "FP",
        "fn": "FN",
        "alpha": "Alpha",
    })

    latex_df.to_latex(
        out_dir / "summary_methods_comparison.tex",
        index=False,
        float_format="%.3f",
        caption="Comparación de métodos de resumen extractivo.",
        label="tab:summary_methods_comparison",
        escape=True,
    )

    save_figure(df, args.figure_name)

    reference_items = load_reference(Path(args.reference))
    baseline_metrics = load_json(Path(METHODS["heuristic"]))

    best_alpha = load_json(Path(METHODS["hybrid_best"]))
    alpha_tag = str(best_alpha["alpha"]).replace(".", "_")
    hybrid_metrics = load_json(
        Path(f"runs/summary_eval/hybrid_sweep/alpha_{alpha_tag}/summary_eval_metrics.json")
    )

    save_qualitative_report(
        reference_items=reference_items,
        baseline_metrics=baseline_metrics,
        hybrid_metrics=hybrid_metrics,
        out_path=out_dir / "summary_hybrid_qualitative_analysis.tex",
    )

    print("\n=== COMPARACIÓN DE MÉTODOS DE RESUMEN ===\n")
    print(df)
    print()
    print("Archivos generados:")
    print(f"- {out_dir / 'summary_methods_comparison.csv'}")
    print(f"- {out_dir / 'summary_methods_comparison.tex'}")
    print(f"- {out_dir / 'summary_hybrid_qualitative_analysis.tex'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.png'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.pdf'}")


if __name__ == "__main__":
    main()