import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from collections import defaultdict, Counter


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


# Importante: relanzar ANTES de importar librerías externas.
relaunch_with_project_venv()


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate


VALID_CLASSES = ["MEDICO", "PACIENTE", "DESCONOCIDO"]
FIGURES_DIR = Path("figures")


def normalize_gt_speaker(speaker: str) -> str:
    speaker = speaker.strip().upper()

    if speaker == "MEDICO":
        return "MEDICO"

    if speaker == "PACIENTE":
        return "PACIENTE"

    return "DESCONOCIDO"


def parse_gt_line(line: str):
    line = line.strip()

    if not line or "|" not in line:
        return None

    left, text = line.split("|", 1)
    parts = left.strip().split()

    if len(parts) < 3:
        return None

    start = float(parts[0])
    end = float(parts[1])
    speaker = normalize_gt_speaker(" ".join(parts[2:]).strip())

    if end <= start:
        return None

    return {
        "start": start,
        "end": end,
        "speaker": speaker,
        "text": text.strip(),
    }


def load_ground_truth(path: Path):
    segments = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_gt_line(line)
            if parsed:
                segments.append(parsed)

    return segments


def load_whisperx_diarization(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = []

    for seg in data.get("segments", []):
        speaker = seg.get("speaker")

        if speaker is None:
            continue

        start = float(seg["start"])
        end = float(seg["end"])

        if end <= start:
            continue

        segments.append({
            "start": start,
            "end": end,
            "speaker": speaker,
            "text": seg.get("text", "").strip(),
        })

    return segments


def overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def apply_collar_to_gt(gt_segments, collar):
    cleaned = []

    for seg in gt_segments:
        start = seg["start"] + collar
        end = seg["end"] - collar

        if end <= start:
            continue

        cleaned.append({
            **seg,
            "start": start,
            "end": end,
        })

    return cleaned


def build_speaker_mapping(gt_segments, pred_segments):
    overlap_table = defaultdict(lambda: defaultdict(float))

    for gt in gt_segments:
        for pred in pred_segments:
            ov = overlap(gt["start"], gt["end"], pred["start"], pred["end"])

            if ov > 0:
                overlap_table[pred["speaker"]][gt["speaker"]] += ov

    mapping = {}

    for pred_speaker, gt_scores in overlap_table.items():
        best_gt = max(gt_scores.items(), key=lambda x: x[1])[0]
        mapping[pred_speaker] = best_gt

    return mapping, overlap_table


def get_time_bounds(gt_segments, pred_segments):
    starts = [s["start"] for s in gt_segments + pred_segments]
    ends = [s["end"] for s in gt_segments + pred_segments]

    return min(starts), max(ends)


def label_at_time(segments, t):
    for seg in segments:
        if seg["start"] <= t < seg["end"]:
            return seg["speaker"]

    return None


def is_near_gt_boundary(gt_samples_raw, t, collar):
    if collar <= 0:
        return False

    for seg in gt_samples_raw:
        if abs(t - seg["start"]) <= collar or abs(t - seg["end"]) <= collar:
            return True

    return False


def build_temporal_samples(
    gt_samples_raw,
    pred_samples,
    mapping,
    collar=0.5,
    resolution=0.1,
):
    start_time, end_time = get_time_bounds(gt_samples_raw, pred_samples)

    rows = []
    t = start_time

    while t <= end_time:
        if is_near_gt_boundary(gt_samples_raw, t, collar):
            t += resolution
            continue

        gt_label = label_at_time(gt_samples_raw, t)
        pred_label_raw = label_at_time(pred_samples, t)

        if pred_label_raw:
            pred_label = mapping.get(pred_label_raw, pred_label_raw)
        else:
            pred_label = None

        if gt_label is None:
            t += resolution
            continue

        if pred_label is None:
            status = "no_detectado"
        elif pred_label == gt_label:
            status = "correcto"
        else:
            status = "confusion"

        rows.append({
            "time": round(t, 3),
            "gt_speaker": gt_label,
            "pred_speaker": pred_label_raw,
            "mapped_speaker": pred_label,
            "status": status,
        })

        t += resolution

    return rows


def evaluate_temporal_samples(samples, resolution):
    total = len(samples)
    correct = sum(1 for s in samples if s["status"] == "correcto")
    confused = sum(1 for s in samples if s["status"] == "confusion")
    missed = sum(1 for s in samples if s["status"] == "no_detectado")

    total_time = total * resolution

    return {
        "total_time_evaluated": total_time,
        "correct_time": correct * resolution,
        "confused_time": confused * resolution,
        "missed_time": missed * resolution,
        "temporal_accuracy": correct / total if total else 0.0,
        "confusion_rate": confused / total if total else 0.0,
        "missed_rate": missed / total if total else 0.0,
        "evaluated_samples": total,
        "resolution_seconds": resolution,
    }


def class_metrics(details):
    result = {}

    for cls in VALID_CLASSES:
        cls_rows = [d for d in details if d["gt_speaker"] == cls]
        total = len(cls_rows)

        if total == 0:
            result[cls] = {
                "samples": 0,
                "correct": 0,
                "accuracy": None,
            }
            continue

        correct = sum(1 for d in cls_rows if d["status"] == "correcto")

        result[cls] = {
            "samples": total,
            "correct": correct,
            "accuracy": correct / total,
        }

    return result


def confusion_matrix(details):
    matrix = {
        gt: {pred: 0 for pred in VALID_CLASSES}
        for gt in VALID_CLASSES
    }

    for d in details:
        gt = d["gt_speaker"]
        pred = d["mapped_speaker"]

        if gt not in VALID_CLASSES:
            gt = "DESCONOCIDO"

        if pred not in VALID_CLASSES:
            pred = "DESCONOCIDO"

        matrix[gt][pred] += 1

    return matrix


def segments_to_annotation(segments, uri="consulta"):
    annotation = Annotation(uri=uri)

    for idx, seg in enumerate(segments):
        start = float(seg["start"])
        end = float(seg["end"])
        speaker = seg["speaker"]

        if end <= start:
            continue

        annotation[Segment(start, end), idx] = speaker

    return annotation


def compute_official_metrics(gt_segments_raw, pred_segments, collar):
    reference = segments_to_annotation(gt_segments_raw, uri="consulta")
    hypothesis = segments_to_annotation(pred_segments, uri="consulta")

    der_metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    der = float(der_metric(reference, hypothesis))

    try:
        jer_metric = JaccardErrorRate(collar=collar, skip_overlap=False)
        jer = float(jer_metric(reference, hypothesis))
    except Exception:
        jer = None

    return {
        "DER": der,
        "DER_percent": der * 100,
        "JER": jer,
        "JER_percent": None if jer is None else jer * 100,
    }


def run_evaluation_for_collar(gt_segments_raw, pred_segments, collar, resolution):
    gt_segments_for_mapping = apply_collar_to_gt(gt_segments_raw, collar)
    mapping, _ = build_speaker_mapping(gt_segments_for_mapping, pred_segments)

    details = build_temporal_samples(
        gt_samples_raw=gt_segments_raw,
        pred_samples=pred_segments,
        mapping=mapping,
        collar=collar,
        resolution=resolution,
    )

    summary = evaluate_temporal_samples(details, resolution)
    metrics_by_class = class_metrics(details)
    official_metrics = compute_official_metrics(
        gt_segments_raw=gt_segments_raw,
        pred_segments=pred_segments,
        collar=collar,
    )

    return {
        "collar": collar,
        "evaluated_samples": summary["evaluated_samples"],
        "evaluated_time_seconds": summary["total_time_evaluated"],
        "temporal_accuracy": summary["temporal_accuracy"],
        "confusion_rate": summary["confusion_rate"],
        "missed_rate": summary["missed_rate"],
        "coverage": 1.0 - summary["missed_rate"],
        "medico_accuracy": metrics_by_class["MEDICO"]["accuracy"],
        "paciente_accuracy": metrics_by_class["PACIENTE"]["accuracy"],
        "desconocido_accuracy": metrics_by_class["DESCONOCIDO"]["accuracy"],
        "DER": official_metrics["DER"],
        "DER_percent": official_metrics["DER_percent"],
        "JER": official_metrics["JER"],
        "JER_percent": official_metrics["JER_percent"],
    }


def ensure_figures_dir():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(name: str):
    ensure_figures_dir()
    plt.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_collar_accuracy(sensitivity_df: pd.DataFrame):
    ensure_figures_dir()

    plt.figure(figsize=(8, 5))
    plt.plot(
        sensitivity_df["collar"],
        sensitivity_df["temporal_accuracy"],
        marker="o",
        label="Accuracy temporal",
    )
    plt.plot(
        sensitivity_df["collar"],
        sensitivity_df["confusion_rate"],
        marker="o",
        label="Confusión",
    )
    plt.plot(
        sensitivity_df["collar"],
        sensitivity_df["coverage"],
        marker="o",
        label="Cobertura",
    )

    plt.xlabel("Collar temporal (s)")
    plt.ylabel("Proporción")
    plt.title("Sensibilidad de la evaluación al collar temporal")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    save_figure("diarization_collar_accuracy")


def plot_collar_class_accuracy(sensitivity_df: pd.DataFrame):
    ensure_figures_dir()

    plt.figure(figsize=(8, 5))
    plt.plot(
        sensitivity_df["collar"],
        sensitivity_df["medico_accuracy"],
        marker="o",
        label="Médico",
    )
    plt.plot(
        sensitivity_df["collar"],
        sensitivity_df["paciente_accuracy"],
        marker="o",
        label="Paciente",
    )
    plt.plot(
        sensitivity_df["collar"],
        sensitivity_df["desconocido_accuracy"],
        marker="o",
        label="Desconocido",
    )

    plt.xlabel("Collar temporal (s)")
    plt.ylabel("Accuracy por clase")
    plt.title("Accuracy por clase según el collar temporal")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    save_figure("diarization_collar_classes")


def plot_der_jer_main(official_metrics: dict):
    ensure_figures_dir()

    labels = ["DER", "JER"]
    values = [
        official_metrics["DER_percent"],
        official_metrics["JER_percent"],
    ]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(labels, values)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.1f}%",
            ha="center",
            va="bottom",
        )

    plt.ylabel("Error (%)")
    plt.title("Métricas oficiales de diarización")
    plt.ylim(0, max(values) * 1.25 if max(values) > 0 else 1)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    save_figure("diarization_der_jer")


def plot_der_jer_by_collar(sensitivity_df: pd.DataFrame):
    ensure_figures_dir()

    plt.figure(figsize=(8, 5))
    plt.plot(
        sensitivity_df["collar"],
        sensitivity_df["DER_percent"],
        marker="o",
        label="DER",
    )
    plt.plot(
        sensitivity_df["collar"],
        sensitivity_df["JER_percent"],
        marker="o",
        label="JER",
    )

    plt.xlabel("Collar temporal (s)")
    plt.ylabel("Error (%)")
    plt.title("DER y JER según el collar temporal")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    save_figure("diarization_der_jer_by_collar")


def plot_confusion_matrix(conf_matrix: dict):
    ensure_figures_dir()

    labels = VALID_CLASSES
    matrix = [
        [conf_matrix[gt][pred] for pred in labels]
        for gt in labels
    ]

    plt.figure(figsize=(6, 5))
    image = plt.imshow(matrix, cmap="Blues")
    plt.colorbar(image, label="Número de muestras")

    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)

    plt.xlabel("Predicción mapeada")
    plt.ylabel("Ground truth")
    plt.title("Matriz de confusión temporal")

    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            plt.text(j, i, str(value), ha="center", va="center")

    plt.tight_layout()

    save_figure("diarization_confusion_matrix")


def plot_timeline(details):
    ensure_figures_dir()

    if not details:
        return

    label_colors = {
        "MEDICO": "#4C72B0",
        "PACIENTE": "#55A868",
        "DESCONOCIDO": "#999999",
        None: "#FFFFFF",
    }

    df = pd.DataFrame(details)

    fig, ax = plt.subplots(figsize=(14, 3.5))

    y_positions = {
        "Ground truth": 1,
        "WhisperX": 0,
    }

    for _, row in df.iterrows():
        start = row["time"]
        width = 0.1

        gt_color = label_colors.get(row["gt_speaker"], "#FFFFFF")
        pred_color = label_colors.get(row["mapped_speaker"], "#FFFFFF")

        ax.broken_barh(
            [(start, width)],
            (y_positions["Ground truth"] - 0.35, 0.3),
            facecolors=gt_color,
        )

        ax.broken_barh(
            [(start, width)],
            (y_positions["WhisperX"] - 0.35, 0.3),
            facecolors=pred_color,
        )

    ax.set_yticks([
        y_positions["WhisperX"] - 0.2,
        y_positions["Ground truth"] - 0.2,
    ])
    ax.set_yticklabels(["WhisperX", "Ground truth"])

    ax.set_xlabel("Tiempo (s)")
    ax.set_title("Comparación temporal de diarización: ground truth vs WhisperX")
    ax.set_ylim(-0.6, 1.3)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=label_colors["MEDICO"], label="Médico"),
        plt.Rectangle((0, 0), 1, 1, color=label_colors["PACIENTE"], label="Paciente"),
        plt.Rectangle((0, 0), 1, 1, color=label_colors["DESCONOCIDO"], label="Desconocido"),
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=3,
        frameon=False,
    )

    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    save_figure("diarization_timeline")


def format_float(value, decimals=3):
    if value is None:
        return "--"

    try:
        if pd.isna(value):
            return "--"
    except TypeError:
        pass

    return f"{float(value):.{decimals}f}"


def write_latex_summary(summary, out_path):
    latex = rf"""
\begin{{table}}[htbp]
\centering
\small
\caption{{Resumen de la evaluación de diarización frente al \textit{{ground truth}}.}}
\label{{tab:diarization_summary}}
\begin{{tabular}}{{lrrrrrr}}
\hline
\textbf{{Loc. GT}} & \textbf{{Loc. pred.}} & \textbf{{Acc. temp.}} & \textbf{{Conf.}} & \textbf{{No det.}} & \textbf{{DER}} & \textbf{{JER}} \\
\hline
{summary["gt_speakers"]} & {summary["predicted_speakers"]} & {format_float(summary["temporal_accuracy"])} & {format_float(summary["confusion_rate"])} & {format_float(summary["missed_rate"])} & {format_float(summary["official_metrics"]["DER"])} & {format_float(summary["official_metrics"]["JER"])} \\
\hline
\end{{tabular}}

\begin{{flushleft}}
\footnotesize
\textit{{Nota:}} ``Loc. GT'' indica el número de clases de locutor en la referencia manual, mientras que ``Loc. pred.'' indica el número de locutores detectados automáticamente. ``Acc. temp.'', ``Conf.'' y ``No det.'' corresponden a accuracy temporal, tasa de confusión y tasa de habla no detectada. DER y JER son métricas oficiales de diarización calculadas con \texttt{{pyannote.metrics}}.
\end{{flushleft}}
\end{{table}}
""".strip()

    out_path.write_text(latex, encoding="utf-8")


def write_latex_collar_sensitivity(sensitivity_df: pd.DataFrame, out_path: Path):
    cols = [
        "collar",
        "temporal_accuracy",
        "confusion_rate",
        "missed_rate",
        "DER",
        "JER",
    ]

    df = sensitivity_df[cols].copy()

    rows = []

    for _, row in df.iterrows():
        rows.append(
            f"{format_float(row['collar'], 2)} & "
            f"{format_float(row['temporal_accuracy'])} & "
            f"{format_float(row['confusion_rate'])} & "
            f"{format_float(row['missed_rate'])} & "
            f"{format_float(row['DER'])} & "
            f"{format_float(row['JER'])} \\\\"
        )

    latex = rf"""
\begin{{table}}[htbp]
\centering
\small
\caption{{Análisis de sensibilidad de la evaluación de diarización según el collar temporal.}}
\label{{tab:diarization_collar_sensitivity}}
\begin{{tabular}}{{rrrrrr}}
\hline
\textbf{{Collar (s)}} & \textbf{{Acc. temp.}} & \textbf{{Conf.}} & \textbf{{No det.}} & \textbf{{DER}} & \textbf{{JER}} \\
\hline
{chr(10).join(rows)}
\hline
\end{{tabular}}

\begin{{flushleft}}
\footnotesize
\textit{{Nota:}} el collar temporal excluye de la evaluación las regiones próximas a los cambios de turno de habla. Valores mayores de collar reducen la penalización por pequeños desajustes temporales entre la referencia manual y la salida automática.
\end{{flushleft}}
\end{{table}}
""".strip()

    out_path.write_text(latex, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluación de diarización frente a ground truth."
    )

    parser.add_argument(
        "--gt",
        default="ground_truth/consulta1_groundtruth.tsv",
        help="Archivo TSV de ground truth.",
    )
    parser.add_argument(
        "--pred",
        default="runs/whisperx_small_diarization/consulta1_16k_mono.json",
        help="JSON de salida de WhisperX con diarización.",
    )
    parser.add_argument(
        "--collar",
        type=float,
        default=0.5,
        help="Collar temporal principal en segundos.",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.1,
        help="Resolución temporal en segundos para evaluación por muestreo.",
    )
    parser.add_argument(
        "--collars",
        type=float,
        nargs="*",
        default=None,
        help="Lista de collars para análisis de sensibilidad.",
    )
    parser.add_argument(
        "--out_dir",
        default="runs/diarization_eval",
        help="Directorio de salida.",
    )

    args = parser.parse_args()

    gt_path = Path(args.gt)
    pred_path = Path(args.pred)
    out_dir = Path(args.out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not gt_path.exists():
        raise FileNotFoundError(f"No existe el ground truth: {gt_path}")

    if not pred_path.exists():
        raise FileNotFoundError(f"No existe la predicción: {pred_path}")

    gt_samples_raw = load_ground_truth(gt_path)
    pred_samples = load_whisperx_diarization(pred_path)

    collars = args.collars if args.collars is not None else [args.collar]

    sensitivity_rows = [
        run_evaluation_for_collar(
            gt_segments_raw=gt_samples_raw,
            pred_segments=pred_samples,
            collar=c,
            resolution=args.resolution,
        )
        for c in collars
    ]

    sensitivity_df = pd.DataFrame(sensitivity_rows)

    sensitivity_csv_path = out_dir / "diarization_collar_sensitivity.csv"
    sensitivity_tex_path = out_dir / "diarization_collar_sensitivity.tex"

    sensitivity_df.to_csv(
        sensitivity_csv_path,
        index=False,
        encoding="utf-8",
    )

    write_latex_collar_sensitivity(
        sensitivity_df=sensitivity_df,
        out_path=sensitivity_tex_path,
    )

    gt_segments_for_mapping = apply_collar_to_gt(gt_samples_raw, args.collar)
    mapping, overlap_table = build_speaker_mapping(gt_segments_for_mapping, pred_samples)

    details = build_temporal_samples(
        gt_samples_raw=gt_samples_raw,
        pred_samples=pred_samples,
        mapping=mapping,
        collar=args.collar,
        resolution=args.resolution,
    )

    summary = evaluate_temporal_samples(details, args.resolution)
    metrics_by_class = class_metrics(details)
    conf_matrix = confusion_matrix(details)
    official_metrics = compute_official_metrics(
        gt_segments_raw=gt_samples_raw,
        pred_segments=pred_samples,
        collar=args.collar,
    )

    gt_counter = Counter(seg["speaker"] for seg in gt_samples_raw)
    pred_counter = Counter(seg["speaker"] for seg in pred_samples)

    gt_speakers = len(set(seg["speaker"] for seg in gt_samples_raw))
    pred_speakers = len(set(seg["speaker"] for seg in pred_samples))

    summary.update({
        "evaluation_method": "temporal_sampling",
        "evaluation_version": "3.0",
        "collar_seconds": args.collar,
        "resolution_seconds": summary["resolution_seconds"],
        "gt_speakers": gt_speakers,
        "predicted_speakers": pred_speakers,
        "speaker_mapping": mapping,
        "overlap_table": {
            pred: dict(scores)
            for pred, scores in overlap_table.items()
        },
        "gt_segments": len(gt_samples_raw),
        "pred_segments": len(pred_samples),
        "gt_speaker_distribution": dict(gt_counter),
        "pred_speaker_distribution": dict(pred_counter),
        "metrics_by_class": metrics_by_class,
        "confusion_matrix": conf_matrix,
        "official_metrics": official_metrics,
    })

    details_csv_path = out_dir / "diarization_details.csv"
    summary_json_path = out_dir / "diarization_summary.json"
    summary_csv_path = out_dir / "diarization_summary.csv"
    summary_tex_path = out_dir / "diarization_summary.tex"

    pd.DataFrame(details).to_csv(
        details_csv_path,
        index=False,
        encoding="utf-8",
    )

    summary_json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pd.DataFrame([summary]).to_csv(
        summary_csv_path,
        index=False,
        encoding="utf-8",
    )

    write_latex_summary(
        summary=summary,
        out_path=summary_tex_path,
    )

    # Figuras
    plot_collar_accuracy(sensitivity_df)
    plot_collar_class_accuracy(sensitivity_df)
    plot_der_jer_main(official_metrics)
    plot_der_jer_by_collar(sensitivity_df)
    plot_confusion_matrix(conf_matrix)
    plot_timeline(details)

    print("\n=== LOCUTORES EN GROUND TRUTH ===")
    for speaker, n in gt_counter.most_common():
        print(f"{speaker:<15} {n:3d} segmentos")

    print(f"\nTotal locutores GT: {gt_speakers}")

    print("\n=== LOCUTORES DETECTADOS POR WHISPERX ===")
    for speaker, n in pred_counter.most_common():
        print(f"{speaker:<15} {n:3d} segmentos")

    print(f"\nTotal locutores detectados: {pred_speakers}")

    print("\n=== EVALUACIÓN DIARIZACIÓN TEMPORAL ===\n")
    print(f"GT: {gt_path}")
    print(f"Predicción: {pred_path}")
    print(f"Collar principal: {args.collar} s")
    print(f"Resolución temporal: {args.resolution} s")
    print(f"Segmentos GT: {len(gt_samples_raw)}")
    print(f"Segmentos predichos: {len(pred_samples)}")
    print(f"Muestras temporales evaluadas: {summary['evaluated_samples']}")
    print()

    print("Mapeo automático:")
    for pred, gt in mapping.items():
        print(f"  {pred} -> {gt}")

    print()
    print(f"Accuracy temporal: {summary['temporal_accuracy']:.3f}")
    print(f"Confusión: {summary['confusion_rate']:.3f}")
    print(f"No detectado: {summary['missed_rate']:.3f}")

    print("\nMétricas oficiales pyannote:")
    print(f"DER: {official_metrics['DER']:.3f}")
    print(f"DER (%): {official_metrics['DER_percent']:.2f}")

    if official_metrics["JER"] is not None:
        print(f"JER: {official_metrics['JER']:.3f}")
        print(f"JER (%): {official_metrics['JER_percent']:.2f}")
    else:
        print("JER: no disponible")

    print("\nMétricas por clase:")
    for cls, values in metrics_by_class.items():
        acc = values["accuracy"]
        acc_txt = "NA" if acc is None else f"{acc:.3f}"
        print(
            f"  {cls:<12} "
            f"muestras={values['samples']:5d} "
            f"correctas={values['correct']:5d} "
            f"accuracy={acc_txt}"
        )

    print("\nMatriz de confusión:")
    for gt, row in conf_matrix.items():
        print(f"  {gt}: {row}")

    print("\nArchivos generados:")
    print(f"- {summary_json_path}")
    print(f"- {summary_csv_path}")
    print(f"- {summary_tex_path}")
    print(f"- {details_csv_path}")
    print(f"- {sensitivity_csv_path}")
    print(f"- {sensitivity_tex_path}")
    print(f"- {FIGURES_DIR / 'diarization_der_jer.pdf'}")
    print(f"- {FIGURES_DIR / 'diarization_der_jer_by_collar.pdf'}")
    print(f"- {FIGURES_DIR / 'diarization_collar_accuracy.pdf'}")
    print(f"- {FIGURES_DIR / 'diarization_collar_classes.pdf'}")
    print(f"- {FIGURES_DIR / 'diarization_confusion_matrix.pdf'}")
    print(f"- {FIGURES_DIR / 'diarization_timeline.pdf'}")


if __name__ == "__main__":
    main()