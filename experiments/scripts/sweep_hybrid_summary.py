import argparse
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


FIGURES_DIR = Path("figures")


def run(cmd):
    subprocess.run(cmd, check=True)


def read_metrics(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_plot(df: pd.DataFrame, figure_name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(df["alpha"], df["precision"], marker="o", label="Precisión")
    plt.plot(df["alpha"], df["recall"], marker="o", label="Recall")
    plt.plot(df["alpha"], df["f1"], marker="o", label="F1")

    plt.xlabel("α")
    plt.ylabel("Valor")
    plt.title("Sensibilidad del resumen híbrido al parámetro α")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / f"{figure_name}.pdf", bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{figure_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Barrido de α para resumen híbrido heurístico + embeddings."
    )
    parser.add_argument("--reference", default="ground_truth/consulta1_patient_summary_reference.json")
    parser.add_argument("--input", default="ground_truth/consulta1_patient_summary_reference.json")
    parser.add_argument("--top_k", type=int, default=19)
    parser.add_argument("--out_dir", default="runs/summary_eval/hybrid_sweep")
    parser.add_argument("--figure_name", default="summary_hybrid_alpha_sweep")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    alphas = [round(i / 10, 1) for i in range(11)]

    for alpha in alphas:
        alpha_tag = str(alpha).replace(".", "_")

        summary_dir = Path(f"runs/summaries/gt_hybrid_alpha_{alpha_tag}")
        eval_dir = out_dir / f"alpha_{alpha_tag}"

        run([
            ".venv/Scripts/python",
            "scripts/extractive_summary.py",
            "--source", "gt",
            "--input", args.input,
            "--speaker", "PACIENTE",
            "--method", "hybrid",
            "--top_k", str(args.top_k),
            "--alpha", str(alpha),
            "--out_dir", str(summary_dir),
        ])

        run([
            ".venv/Scripts/python",
            "scripts/evaluate_summary.py",
            "--reference", args.reference,
            "--prediction", str(summary_dir / "hybrid_summary.json"),
            "--out_dir", str(eval_dir),
            "--figure_name", f"summary_eval_hybrid_alpha_{alpha_tag}",
        ])

        metrics = read_metrics(eval_dir / "summary_eval_metrics.json")

        rows.append({
            "alpha": alpha,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "n_tp": metrics["n_tp"],
            "n_fp": metrics["n_fp"],
            "n_fn": metrics["n_fn"],
        })

    df = pd.DataFrame(rows)

    df.to_csv(out_dir / "hybrid_alpha_sweep.csv", index=False, encoding="utf-8")

    df.to_latex(
        out_dir / "hybrid_alpha_sweep.tex",
        index=False,
        float_format="%.3f",
        caption="Análisis de sensibilidad del resumen híbrido al parámetro alpha.",
        label="tab:summary_hybrid_alpha_sweep",
        escape=True,
    )

    best = df.sort_values(["f1", "precision", "recall"], ascending=False).iloc[0]
    (out_dir / "best_alpha.json").write_text(
        json.dumps(best.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_plot(df, args.figure_name)

    print("\n=== BARRIDO HÍBRIDO ===\n")
    print(df)
    print()
    print(f"Mejor alpha: {best['alpha']}")
    print(f"Mejor F1: {best['f1']:.3f}")
    print()
    print("Archivos generados:")
    print(f"- {out_dir / 'hybrid_alpha_sweep.csv'}")
    print(f"- {out_dir / 'hybrid_alpha_sweep.tex'}")
    print(f"- {out_dir / 'best_alpha.json'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.png'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.pdf'}")


if __name__ == "__main__":
    main()