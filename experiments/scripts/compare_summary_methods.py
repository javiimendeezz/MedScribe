import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def relaunch_with_project_venv() -> None:
    script_path = Path(__file__).resolve()
    experiments_dir = script_path.parents[1]
    project_root = experiments_dir.parent

    if os.name == "nt":
        venv_python = project_root / ".venv" / "Scripts" / "python.exe"
    else:
        venv_python = project_root / ".venv" / "bin" / "python"

    current_python = Path(sys.executable).resolve()

    if not venv_python.exists():
        print(f">>> No se encontró el entorno virtual esperado en: {venv_python}")
        print(">>> Continuando con el Python actual.")
        return

    if current_python != venv_python.resolve():
        print(">>> Relanzando con el entorno virtual del proyecto:")
        print(f">>> {venv_python}")
        subprocess.run([str(venv_python), str(script_path), *sys.argv[1:]], check=True)
        sys.exit(0)


relaunch_with_project_venv()


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


FIGURES_DIR = Path("figures")


METHODS = {
    "Heurístico": "runs/summary_eval/gt_heuristic/summary_eval_metrics.json",
    "TF-IDF": "runs/summary_eval/gt_tfidf/summary_eval_metrics.json",
    "TextRank": "runs/summary_eval/gt_textrank/summary_eval_metrics.json",
    "Embeddings + consultas": "runs/summary_eval/gt_embedding_queries/summary_eval_metrics.json",
    "Híbrido": "runs/summary_eval/hybrid_sweep/alpha_0_3/summary_eval_metrics.json",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def safe_get(data: dict, key: str):
    return data.get(key, None)


def build_method_table():
    rows = []

    for method_name, path_str in METHODS.items():
        path = Path(path_str)

        if not path.exists():
            print(f">>> Aviso: no existe {path}, se omite {method_name}")
            continue

        data = load_json(path)

        rows.append({
            "method": method_name,
            "precision": safe_get(data, "precision"),
            "recall": safe_get(data, "recall"),
            "f1": safe_get(data, "f1"),
            "bleu": safe_get(data, "bleu"),
            "meteor": safe_get(data, "meteor"),
            "rouge1_f1": safe_get(data, "rouge1_f1"),
            "rouge2_f1": safe_get(data, "rouge2_f1"),
            "rougeL_f1": safe_get(data, "rougeL_f1"),
            "tp": safe_get(data, "n_tp"),
            "fp": safe_get(data, "n_fp"),
            "fn": safe_get(data, "n_fn"),
            "n_reference": safe_get(data, "n_reference"),
            "n_prediction": safe_get(data, "n_prediction"),
            "alpha": safe_get(data, "alpha"),
        })

    return pd.DataFrame(rows)


def save_selection_comparison_plot(df: pd.DataFrame, figure_name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_df = df[["method", "precision", "recall", "f1"]].copy()
    x = range(len(plot_df))

    width = 0.25

    plt.figure(figsize=(9, 4.8))

    plt.bar(
        [i - width for i in x],
        plot_df["precision"],
        width=width,
        label="Precisión",
    )
    plt.bar(
        x,
        plot_df["recall"],
        width=width,
        label="Recall",
    )
    plt.bar(
        [i + width for i in x],
        plot_df["f1"],
        width=width,
        label="F1",
    )

    plt.ylim(0, 1)
    plt.ylabel("Valor")
    plt.title("Comparación de métodos de resumen extractivo")
    plt.xticks(list(x), plot_df["method"], rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / f"{figure_name}.pdf", bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{figure_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_f1_comparison_plot(df: pd.DataFrame, figure_name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_df = df.sort_values("f1", ascending=True).copy()

    plt.figure(figsize=(8, 4.8))
    bars = plt.barh(plot_df["method"], plot_df["f1"])

    plt.xlim(0, 1)
    plt.xlabel("F1")
    plt.title("F1 por método de resumen extractivo")
    plt.grid(axis="x", alpha=0.3)

    for bar in bars:
        width = bar.get_width()
        plt.text(
            width,
            bar.get_y() + bar.get_height() / 2,
            f" {width:.3f}",
            va="center",
            ha="left",
            fontsize=9,
        )

    plt.tight_layout()

    plt.savefig(FIGURES_DIR / f"{figure_name}.pdf", bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{figure_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_text_metrics_plot(df: pd.DataFrame, figure_name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_df = df[[
        "method",
        "bleu",
        "meteor",
        "rouge1_f1",
        "rouge2_f1",
        "rougeL_f1",
    ]].copy()

    x = range(len(plot_df))
    width = 0.15

    plt.figure(figsize=(10, 5))

    metrics = [
        ("bleu", "BLEU", -2 * width),
        ("meteor", "METEOR", -width),
        ("rouge1_f1", "ROUGE-1", 0),
        ("rouge2_f1", "ROUGE-2", width),
        ("rougeL_f1", "ROUGE-L", 2 * width),
    ]

    for key, label, offset in metrics:
        if key not in plot_df.columns or plot_df[key].isna().all():
            continue

        plt.bar(
            [i + offset for i in x],
            plot_df[key],
            width=width,
            label=label,
        )

    plt.ylim(0, 1)
    plt.ylabel("Valor")
    plt.title("Métricas textuales por método de resumen")
    plt.xticks(list(x), plot_df["method"], rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / f"{figure_name}.pdf", bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{figure_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def format_float(value):
    if value is None:
        return "--"

    try:
        if pd.isna(value):
            return "--"
    except TypeError:
        pass

    return f"{float(value):.3f}"


def format_int(value):
    if value is None:
        return "--"

    try:
        if pd.isna(value):
            return "--"
    except TypeError:
        pass

    return str(int(value))


def write_latex_selection_table(df: pd.DataFrame, out_path: Path):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            f"{row['method']} & "
            f"{format_float(row['precision'])} & "
            f"{format_float(row['recall'])} & "
            f"{format_float(row['f1'])} & "
            f"{format_int(row['tp'])} & "
            f"{format_int(row['fp'])} & "
            f"{format_int(row['fn'])} \\\\"
        )

    latex = rf"""
\begin{{table}}[htbp]
\centering
\small
\caption{{Comparación de métodos de resumen extractivo mediante selección de intervenciones.}}
\label{{tab:summary_methods_selection}}
\begin{{tabular}}{{lrrrrrr}}
\hline
\textbf{{Método}} & \textbf{{Prec.}} & \textbf{{Recall}} & \textbf{{F1}} & \textbf{{TP}} & \textbf{{FP}} & \textbf{{FN}} \\
\hline
{chr(10).join(rows)}
\hline
\end{{tabular}}

\begin{{flushleft}}
\footnotesize
\textit{{Nota:}} precisión, recall y F1 se calcularon comparando los identificadores de las intervenciones seleccionadas automáticamente frente a la referencia manual. En esta comparación inicial se fijó el número de intervenciones seleccionadas al mismo número de intervenciones presentes en la referencia.
\end{{flushleft}}
\end{{table}}
""".strip()

    out_path.write_text(latex, encoding="utf-8")


def write_latex_text_metrics_table(df: pd.DataFrame, out_path: Path):
    rows = []

    for _, row in df.iterrows():
        rows.append(
            f"{row['method']} & "
            f"{format_float(row['bleu'])} & "
            f"{format_float(row['meteor'])} & "
            f"{format_float(row['rouge1_f1'])} & "
            f"{format_float(row['rouge2_f1'])} & "
            f"{format_float(row['rougeL_f1'])} \\\\"
        )

    latex = rf"""
\begin{{table}}[htbp]
\centering
\small
\caption{{Comparación textual de métodos de resumen extractivo.}}
\label{{tab:summary_methods_textual}}
\begin{{tabular}}{{lrrrrr}}
\hline
\textbf{{Método}} & \textbf{{BLEU}} & \textbf{{METEOR}} & \textbf{{ROUGE-1}} & \textbf{{ROUGE-2}} & \textbf{{ROUGE-L}} \\
\hline
{chr(10).join(rows)}
\hline
\end{{tabular}}

\begin{{flushleft}}
\footnotesize
\textit{{Nota:}} BLEU, METEOR y ROUGE se calcularon sobre el texto concatenado de las intervenciones seleccionadas en la referencia y en la predicción. Las columnas ROUGE muestran el valor F1 correspondiente.
\end{{flushleft}}
\end{{table}}
""".strip()

    out_path.write_text(latex, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Compara métodos de resumen extractivo y genera tablas/figuras."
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

    if df.empty:
        raise RuntimeError(
            "No se encontró ningún archivo de métricas. Ejecuta primero los métodos de resumen."
        )

    df = df.sort_values(["f1", "precision", "recall"], ascending=False)

    csv_path = out_dir / "summary_methods_comparison.csv"
    json_path = out_dir / "summary_methods_comparison.json"
    selection_tex_path = out_dir / "summary_methods_selection.tex"
    textual_tex_path = out_dir / "summary_methods_textual.tex"

    df.to_csv(csv_path, index=False, encoding="utf-8")
    json_path.write_text(
        json.dumps(df.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    write_latex_selection_table(df, selection_tex_path)
    write_latex_text_metrics_table(df, textual_tex_path)

    save_selection_comparison_plot(df, args.figure_name)
    save_f1_comparison_plot(df, f"{args.figure_name}_f1")
    save_text_metrics_plot(df, f"{args.figure_name}_text_metrics")

    print("\n=== COMPARACIÓN DE MÉTODOS DE RESUMEN ===\n")
    print(df)
    print()
    print("Archivos generados:")
    print(f"- {csv_path}")
    print(f"- {json_path}")
    print(f"- {selection_tex_path}")
    print(f"- {textual_tex_path}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.pdf'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}_f1.pdf'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}_text_metrics.pdf'}")


if __name__ == "__main__":
    main()