import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


def relaunch_with_project_venv() -> None:
    """
    Relanza el script con el Python del entorno virtual del proyecto.

    Estructura esperada:
    Trabajo Fin de Grado/
    ├── .venv/
    └── experiments/
        └── scripts/
            └── evaluate_summary.py
    """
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


# Relanzar antes de importar librerías externas.
relaunch_with_project_venv()


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


FIGURES_DIR = Path("figures")
EXPORT_PDF = True
EXPORT_PNG = True

TOKEN_RE = re.compile(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ]+\b", re.UNICODE)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str):
    return TOKEN_RE.findall(normalize_text(text))


def save_figure(name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if EXPORT_PDF:
        plt.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")

    if EXPORT_PNG:
        plt.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")

    plt.close()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_selected_ids(path: Path):
    data = load_json(path)

    return {
        item["id"]
        for item in data["interventions"]
        if item.get("selected", False)
    }


def load_selected_text(path: Path):
    """
    Devuelve el texto concatenado de las intervenciones selected=true,
    ordenadas por ID.
    """
    data = load_json(path)

    selected_items = [
        item
        for item in data["interventions"]
        if item.get("selected", False)
    ]

    selected_items = sorted(selected_items, key=lambda x: x["id"])

    return " ".join(
        item.get("text", "").strip()
        for item in selected_items
        if item.get("text", "").strip()
    )


def evaluate_selection(reference_ids, prediction_ids):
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


def get_ngrams(tokens, n):
    if n <= 0:
        raise ValueError("n debe ser mayor que 0")

    if len(tokens) < n:
        return []

    return [
        tuple(tokens[i:i + n])
        for i in range(len(tokens) - n + 1)
    ]


def modified_ngram_precision(reference_tokens, prediction_tokens, n):
    pred_ngrams = Counter(get_ngrams(prediction_tokens, n))
    ref_ngrams = Counter(get_ngrams(reference_tokens, n))

    if not pred_ngrams:
        return 0.0

    overlap = 0
    total = sum(pred_ngrams.values())

    for ngram, count in pred_ngrams.items():
        overlap += min(count, ref_ngrams.get(ngram, 0))

    return overlap / total if total else 0.0


def compute_bleu(reference_text, prediction_text, max_n=4, smoothing=1e-9):
    """
    BLEU corpus-level simplificado para una única referencia y una única hipótesis.
    Usa precisión modificada de n-gramas y brevity penalty.
    """
    ref_tokens = tokenize(reference_text)
    pred_tokens = tokenize(prediction_text)

    if not ref_tokens or not pred_tokens:
        return 0.0

    precisions = []

    for n in range(1, max_n + 1):
        p_n = modified_ngram_precision(ref_tokens, pred_tokens, n)
        precisions.append(max(p_n, smoothing))

    log_precision = sum(math.log(p) for p in precisions) / max_n

    ref_len = len(ref_tokens)
    pred_len = len(pred_tokens)

    if pred_len > ref_len:
        brevity_penalty = 1.0
    else:
        brevity_penalty = math.exp(1 - ref_len / pred_len)

    return brevity_penalty * math.exp(log_precision)


def rouge_n(reference_tokens, prediction_tokens, n):
    ref_ngrams = Counter(get_ngrams(reference_tokens, n))
    pred_ngrams = Counter(get_ngrams(prediction_tokens, n))

    if not ref_ngrams or not pred_ngrams:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    overlap = 0

    for ngram, count in pred_ngrams.items():
        overlap += min(count, ref_ngrams.get(ngram, 0))

    precision = overlap / sum(pred_ngrams.values()) if pred_ngrams else 0.0
    recall = overlap / sum(ref_ngrams.values()) if ref_ngrams else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def lcs_length(a, b):
    """
    Longest Common Subsequence para ROUGE-L.
    """
    if not a or not b:
        return 0

    previous = [0] * (len(b) + 1)

    for token_a in a:
        current = [0] * (len(b) + 1)

        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(previous[j], current[j - 1])

        previous = current

    return previous[-1]


def rouge_l(reference_tokens, prediction_tokens):
    if not reference_tokens or not prediction_tokens:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    lcs = lcs_length(reference_tokens, prediction_tokens)

    precision = lcs / len(prediction_tokens)
    recall = lcs / len(reference_tokens)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def exact_unigram_alignment(reference_tokens, prediction_tokens):
    """
    Alineamiento léxico exacto para una versión ligera de METEOR.
    Devuelve posiciones alineadas en referencia y predicción.
    """
    ref_positions = {}
    used_ref = set()
    matches = []

    for idx, token in enumerate(reference_tokens):
        ref_positions.setdefault(token, []).append(idx)

    for pred_idx, token in enumerate(prediction_tokens):
        candidate_positions = ref_positions.get(token, [])

        chosen = None
        for ref_idx in candidate_positions:
            if ref_idx not in used_ref:
                chosen = ref_idx
                break

        if chosen is not None:
            used_ref.add(chosen)
            matches.append((chosen, pred_idx))

    matches.sort()

    return matches


def count_chunks(matches):
    """
    Cuenta fragmentos consecutivos alineados para penalización de fragmentación.
    """
    if not matches:
        return 0

    chunks = 1

    for i in range(1, len(matches)):
        prev_ref, prev_pred = matches[i - 1]
        curr_ref, curr_pred = matches[i]

        if curr_ref != prev_ref + 1 or curr_pred != prev_pred + 1:
            chunks += 1

    return chunks


def compute_meteor(reference_text, prediction_text):
    """
    Implementación ligera de METEOR basada en coincidencia léxica exacta,
    F-mean ponderada hacia recall y penalización por fragmentación.

    No usa sinónimos ni WordNet. Para este proyecto es razonable porque el
    resumen es extractivo: las frases candidatas proceden literalmente de la
    consulta.
    """
    ref_tokens = tokenize(reference_text)
    pred_tokens = tokenize(prediction_text)

    if not ref_tokens or not pred_tokens:
        return 0.0

    matches = exact_unigram_alignment(ref_tokens, pred_tokens)
    m = len(matches)

    if m == 0:
        return 0.0

    precision = m / len(pred_tokens)
    recall = m / len(ref_tokens)

    # Fórmula habitual de METEOR: recall pesa más que precision.
    f_mean = (10 * precision * recall) / (recall + 9 * precision) if (recall + 9 * precision) > 0 else 0.0

    chunks = count_chunks(matches)
    penalty = 0.5 * ((chunks / m) ** 3)

    return f_mean * (1 - penalty)


def evaluate_text_metrics(reference_text, prediction_text):
    ref_tokens = tokenize(reference_text)
    pred_tokens = tokenize(prediction_text)

    rouge1 = rouge_n(ref_tokens, pred_tokens, 1)
    rouge2 = rouge_n(ref_tokens, pred_tokens, 2)
    rougeL = rouge_l(ref_tokens, pred_tokens)

    return {
        "bleu": compute_bleu(reference_text, prediction_text),
        "meteor": compute_meteor(reference_text, prediction_text),

        "rouge1_precision": rouge1["precision"],
        "rouge1_recall": rouge1["recall"],
        "rouge1_f1": rouge1["f1"],

        "rouge2_precision": rouge2["precision"],
        "rouge2_recall": rouge2["recall"],
        "rouge2_f1": rouge2["f1"],

        "rougeL_precision": rougeL["precision"],
        "rougeL_recall": rougeL["recall"],
        "rougeL_f1": rougeL["f1"],

        "reference_word_count": len(ref_tokens),
        "prediction_word_count": len(pred_tokens),

        "text_metric_note": (
            "BLEU, ROUGE y METEOR se calcularon sobre el texto concatenado de "
            "las intervenciones seleccionadas. METEOR usa emparejamiento léxico "
            "exacto y penalización de fragmentación, sin expansión por sinónimos."
        ),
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
        "bleu": metrics["bleu"],
        "meteor": metrics["meteor"],
        "rouge1_f1": metrics["rouge1_f1"],
        "rouge2_f1": metrics["rouge2_f1"],
        "rougeL_f1": metrics["rougeL_f1"],
        "n_reference": metrics["n_reference"],
        "n_prediction": metrics["n_prediction"],
        "n_tp": metrics["n_tp"],
        "n_fp": metrics["n_fp"],
        "n_fn": metrics["n_fn"],
        "reference_word_count": metrics["reference_word_count"],
        "prediction_word_count": metrics["prediction_word_count"],
    }])

    df.to_csv(csv_path, index=False, encoding="utf-8")

    latex = rf"""
\begin{{table}}[htbp]
\centering
\small
\caption{{Evaluación del resumen extractivo frente al resumen de referencia.}}
\label{{tab:summary_eval}}
\begin{{tabular}}{{rrrrrrrr}}
\hline
\textbf{{Prec.}} & \textbf{{Recall}} & \textbf{{F1}} & \textbf{{BLEU}} & \textbf{{METEOR}} & \textbf{{ROUGE-1}} & \textbf{{ROUGE-2}} & \textbf{{ROUGE-L}} \\
\hline
{metrics["precision"]:.3f} & {metrics["recall"]:.3f} & {metrics["f1"]:.3f} & {metrics["bleu"]:.3f} & {metrics["meteor"]:.3f} & {metrics["rouge1_f1"]:.3f} & {metrics["rouge2_f1"]:.3f} & {metrics["rougeL_f1"]:.3f} \\
\hline
\end{{tabular}}

\begin{{flushleft}}
\footnotesize
\textit{{Nota:}} precisión, recall y F1 se calcularon sobre los identificadores de las intervenciones seleccionadas. BLEU, METEOR y ROUGE se calcularon sobre el texto concatenado de las intervenciones seleccionadas en la referencia y en la predicción. Las columnas ROUGE muestran el valor F1 correspondiente.
\end{{flushleft}}
\end{{table}}
""".strip()

    tex_path.write_text(latex, encoding="utf-8")

    return json_path, csv_path, tex_path


def plot_selection_metrics(metrics: dict, name: str):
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
    plt.title("Evaluación por selección de intervenciones")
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


def plot_text_metrics(metrics: dict, name: str):
    labels = ["BLEU", "METEOR", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
    values = [
        metrics["bleu"],
        metrics["meteor"],
        metrics["rouge1_f1"],
        metrics["rouge2_f1"],
        metrics["rougeL_f1"],
    ]

    plt.figure(figsize=(7, 4))
    bars = plt.bar(labels, values)
    plt.ylim(0, 1)
    plt.ylabel("Valor")
    plt.title("Métricas textuales del resumen extractivo")
    plt.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")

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
        help="Nombre base de la figura de precisión/recall/F1.",
    )

    args = parser.parse_args()

    reference_path = Path(args.reference)
    prediction_path = Path(args.prediction)
    out_dir = Path(args.out_dir)

    if not reference_path.exists():
        raise FileNotFoundError(f"No existe la referencia: {reference_path}")

    if not prediction_path.exists():
        raise FileNotFoundError(f"No existe la predicción: {prediction_path}")

    reference_ids = load_selected_ids(reference_path)
    prediction_ids = load_selected_ids(prediction_path)

    reference_text = load_selected_text(reference_path)
    prediction_text = load_selected_text(prediction_path)

    selection_metrics = evaluate_selection(
        reference_ids=reference_ids,
        prediction_ids=prediction_ids,
    )

    text_metrics = evaluate_text_metrics(
        reference_text=reference_text,
        prediction_text=prediction_text,
    )

    metrics = {
        **selection_metrics,
        **text_metrics,
        "reference_path": str(reference_path),
        "prediction_path": str(prediction_path),
        "evaluation_type": "extractive_summary",
        "selection_metric_unit": "intervention_ids",
        "text_metric_unit": "concatenated_selected_interventions",
    }

    json_path, csv_path, tex_path = save_outputs(metrics, out_dir)

    plot_selection_metrics(metrics, args.figure_name)
    plot_text_metrics(metrics, f"{args.figure_name}_text_metrics")

    print("\n=== EVALUACIÓN RESUMEN EXTRACTIVO ===\n")
    print(f"Referencia: {reference_path}")
    print(f"Predicción: {prediction_path}")
    print()
    print("Métricas por selección de intervenciones:")
    print(f"Precisión: {metrics['precision']:.3f}")
    print(f"Recall:    {metrics['recall']:.3f}")
    print(f"F1:        {metrics['f1']:.3f}")
    print()
    print("Métricas textuales:")
    print(f"BLEU:      {metrics['bleu']:.3f}")
    print(f"METEOR:    {metrics['meteor']:.3f}")
    print(f"ROUGE-1:   {metrics['rouge1_f1']:.3f}")
    print(f"ROUGE-2:   {metrics['rouge2_f1']:.3f}")
    print(f"ROUGE-L:   {metrics['rougeL_f1']:.3f}")
    print()
    print(f"Referencia seleccionada: {metrics['n_reference']}")
    print(f"Predicción seleccionada: {metrics['n_prediction']}")
    print(f"TP: {metrics['n_tp']} | FP: {metrics['n_fp']} | FN: {metrics['n_fn']}")
    print()
    print("Archivos generados:")
    print(f"- {json_path}")
    print(f"- {csv_path}")
    print(f"- {tex_path}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.png'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}.pdf'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}_text_metrics.png'}")
    print(f"- {FIGURES_DIR / f'{args.figure_name}_text_metrics.pdf'}")


if __name__ == "__main__":
    main()