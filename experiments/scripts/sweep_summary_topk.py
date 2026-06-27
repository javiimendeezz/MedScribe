import argparse
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


FIGURES_DIR = Path("figures")


def run(cmd):
    subprocess.run(cmd, check=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_plot(df: pd.DataFrame, figure_name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(df["top_k"], df["precision"], marker="o", label="Precisión")
    plt.plot(df["top_k"], df["recall"], marker="o", label="Recall")
    plt.plot(df["top_k"], df["f1"], marker="o", label="F1")

    plt.xlabel("Número de intervenciones seleccionadas")
    plt.ylabel("Valor")
    plt.title("Sensibilidad del resumen híbrido al número de intervenciones")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / f"{figure_name}.pdf", bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{figure_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Barrido de top_k para resumen extractivo."
    )
    parser.add_argument("--reference", default="ground_truth/consulta1_patient_summary_reference.json")
    parser.add_argument("--input", default="ground_truth/consulta1_patient_summary_reference.json")
    parser.add_argument("--method", default="hybrid")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--top_k_values", nargs="+", type=int, default=[5, 10, 15, 19, 20, 25, 30])
    parser.add_argument("--out_dir", default="runs/summary_eval/topk_sweep")
    parser.add_argument("--figure_name", default="summary_topk_sweep")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for top_k in args.top_k_values:
        summary_dir = Path(f"runs/summaries/gt_{args.method}_topk_{top_k}")

        if args.method == "hybrid":
            summary_dir = Path(f"runs/summaries/gt_hybrid_alpha_{str(args.alpha).replace('.', '_')}_topk_{top_k}")

        eval_dir = out_dir / f"topk_{top_k}"

        cmd = [
            ".venv/Scripts/python",
            "scripts/extractive_summary.py",
            "--source", "gt",
            "--input", args.input,
            "--speaker", "PACIENTE",
            "--method", args.method,
            "--top_k", str(top_k),
            "--out_dir", str(summary_dir),
        ]

        if args.method == "hybrid":
            cmd.extend(["--alpha", str(args.alpha)])

        run(cmd)

        prediction_file = summary_dir / f"{args.method}_summary.json"

        run([
            ".venv/Scripts/python",
            "scripts/evaluate_summary.py",
            "--reference", args.reference,
            "--prediction", str(prediction_file),
            "--out_dir", str(eval_dir),
            "--figure_name", f"summary_eval_{args.method}_topk_{top_k}",
        ])

        metrics = read_json(eval_dir / "summary_eval_metrics.json")

        rows.append({
            "method": args.method,
            "alpha": args.alpha if args.method == "hybrid" else None,
            "top_k": top_k,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "n_tp": metrics["n_tp"],
            "n_fp": metrics["n_fp"],
            "n_fn": metrics["n_fn"],
        })

    df = pd.DataFrame(rows)

    df.to_csv(out_dir / "summary_topk_sweep.csv", index=False, encoding="utf-8")

    df.to_latex(
        out_dir / "summary_topk_sweep.tex",
        index=False,
        float_format="%.3f",
        caption="Análisis de sensibilidad del resumen extractivo al número de intervenciones seleccionadas.",
        label="tab:summary_topk_sweep",
        escape=True,
    )

    best = df.sort_values(["f1", "precision", "recall"], ascending=False).iloc[0]
    (out_dir / "best_topk.json").write_text(
        json.dumps(best.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_plot(df, args.figure_name)

    print("\n=== BARRIDO TOP-K ===\n")
    print(df)
    print()
    print(f"Mejor top_k: {int(best['top_k'])}")
    print(f"Mejor F1: {best['f1']:.3f}")
    print()
    print("Archivos generados:")
    print(f"- {out_dir / 'summary_topk_sweep.csv'}")
    print(f"- {out_dir / 'summary_topk_sweep.tex'}")
    print(f"- {out_dir / 'best_topk.json'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.png'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.pdf'}")


if __name__ == "__main__":
    main()