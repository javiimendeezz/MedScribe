import argparse
import json
import re
from pathlib import Path
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import pandas as pd
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate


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

        segments.append({
            "start": float(seg["start"]),
            "end": float(seg["end"]),
            "speaker": speaker,
            "text": seg.get("text", "").strip(),
        })

    return segments

VALID_CLASSES = {"MEDICO", "PACIENTE", "DESCONOCIDO"}
FIGURES_DIR = Path("figures")


def normalize_gt_speaker(speaker: str) -> str:
    speaker = speaker.strip().upper()

    if speaker == "MEDICO":
        return "MEDICO"

    if speaker == "PACIENTE":
        return "PACIENTE"

    return "DESCONOCIDO"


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


def evaluate(gt_samples, pred_samples, mapping):
    total_time = 0.0
    correct_time = 0.0
    confused_time = 0.0
    missed_time = 0.0

    details = []

    for gt in gt_samples:
        gt_duration = gt["end"] - gt["start"]
        total_time += gt_duration

        best_overlap = 0.0
        best_pred_speaker = None
        best_mapped_speaker = None

        for pred in pred_samples:
            ov = overlap(gt["start"], gt["end"], pred["start"], pred["end"])

            if ov > best_overlap:
                best_overlap = ov
                best_pred_speaker = pred["speaker"]
                best_mapped_speaker = mapping.get(pred["speaker"], pred["speaker"])

        if best_overlap == 0:
            missed_time += gt_duration
            status = "no_detectado"
        elif best_mapped_speaker == gt["speaker"]:
            correct_time += best_overlap
            missed_time += max(0.0, gt_duration - best_overlap)
            status = "correcto"
        else:
            confused_time += best_overlap
            missed_time += max(0.0, gt_duration - best_overlap)
            status = "confusion"

        details.append({
            "gt_start": gt["start"],
            "gt_end": gt["end"],
            "gt_speaker": gt["speaker"],
            "pred_speaker": best_pred_speaker,
            "mapped_speaker": best_mapped_speaker,
            "overlap_seconds": best_overlap,
            "status": status,
            "text": gt["text"],
        })

    accuracy = correct_time / total_time if total_time > 0 else 0.0
    confusion_rate = confused_time / total_time if total_time > 0 else 0.0
    missed_rate = missed_time / total_time if total_time > 0 else 0.0

    summary = {
        "total_time_evaluated": total_time,
        "correct_time": correct_time,
        "confused_time": confused_time,
        "missed_time": missed_time,
        "temporal_accuracy": accuracy,
        "confusion_rate": confusion_rate,
        "missed_rate": missed_rate,
    }

    return summary, details

def class_metrics(details):
    classes = ["MEDICO", "PACIENTE", "DESCONOCIDO"]
    result = {}

    for cls in classes:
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
    labels = ["MEDICO", "PACIENTE", "DESCONOCIDO"]
    matrix = {gt: {pred: 0 for pred in labels} for gt in labels}

    for d in details:
        gt = d["gt_speaker"]
        pred = d["mapped_speaker"]

        if gt not in labels:
            gt = "DESCONOCIDO"

        if pred not in labels:
            pred = "DESCONOCIDO"

        matrix[gt][pred] += 1

    return matrix


def write_latex_summary(summary, gt_speakers, pred_speakers, out_path):
    df = pd.DataFrame([{
        "Locutores GT": gt_speakers,
        "Locutores pred.": pred_speakers,
        "Accuracy temporal": summary["temporal_accuracy"],
        "Confusión": summary["confusion_rate"],
        "No detectado": summary["missed_rate"],
        "Muestras evaluadas": summary["evaluated_samples"],
        "Resolución (s)": summary["resolution_seconds"],
    }])

    latex = df.to_latex(
        index=False,
        float_format="%.3f",
        caption="Evaluación inicial de diarización frente al ground truth.",
        label="tab:diarization_eval_v1",
        escape=True,
    )

    out_path.write_text(latex, encoding="utf-8")

def run_evaluation_for_collar(gt_segments_raw, pred_segments, collar, resolution):
    gt_segments = apply_collar_to_gt(gt_segments_raw, collar)

    mapping, _ = build_speaker_mapping(gt_segments, pred_segments)

    details = build_temporal_samples(
        gt_samples_raw=gt_segments_raw,
        pred_samples=pred_segments,
        mapping=mapping,
        collar=collar,
        resolution=resolution,
    )

    summary = evaluate_temporal_samples(details, resolution)
    metrics_by_class = class_metrics(details)

    return {
        "collar": collar,
        "evaluated_samples": summary["evaluated_samples"],
        "evaluated_time_seconds": summary["total_time_evaluated"],
        "temporal_accuracy": summary["temporal_accuracy"],
        "confusion_rate": summary["confusion_rate"],
        "missed_rate": summary["missed_rate"],
        "medico_accuracy": metrics_by_class["MEDICO"]["accuracy"],
        "paciente_accuracy": metrics_by_class["PACIENTE"]["accuracy"],
        "desconocido_accuracy": metrics_by_class["DESCONOCIDO"]["accuracy"],
    }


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


def build_temporal_samples(gt_samples_raw, pred_samples, mapping, collar=0.5, resolution=0.1):
    start_time, end_time = get_time_bounds(gt_samples_raw, pred_samples)

    rows = []
    t = start_time

    while t <= end_time:
        if is_near_gt_boundary(gt_samples_raw, t, collar):
            t += resolution
            continue

        gt_label = label_at_time(gt_samples_raw, t)
        pred_label_raw = label_at_time(pred_samples, t)
        pred_label = mapping.get(pred_label_raw, pred_label_raw) if pred_label_raw else None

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

def ensure_figures_dir():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(name: str):
    plt.savefig(FIGURES_DIR / f"{name}.png", dpi=300)
    plt.savefig(FIGURES_DIR / f"{name}.pdf")
    plt.close()


def plot_collar_accuracy(sensitivity_df: pd.DataFrame):
    ensure_figures_dir()

    coverage = 1 - sensitivity_df["missed_rate"]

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
        coverage,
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


def plot_confusion_matrix(conf_matrix: dict):
    ensure_figures_dir()

    labels = ["MEDICO", "PACIENTE", "DESCONOCIDO"]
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

    ax.set_yticks([y_positions["WhisperX"] - 0.2, y_positions["Ground truth"] - 0.2])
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


def main():
    parser = argparse.ArgumentParser(description="Evaluación inicial de diarización frente a ground truth.")
    parser.add_argument("--gt", default="ground_truth/consulta1_groundtruth.tsv")
    parser.add_argument("--pred", default="runs/whisperx_small_diarization/consulta1_16k_mono.json")
    parser.add_argument("--collar", type=float, default=0.5)
    parser.add_argument("--resolution", type=float,  default=0.1, help="Resolución temporal en segundos para evaluación por muestreo")
    parser.add_argument(
        "--collars",
        type=float,
        nargs="*",
        default=None,
        help="Lista de collars para análisis de sensibilidad. Ejemplo: --collars 0 0.25 0.5 0.75 1.0"
    )
    parser.add_argument("--out_dir", default="runs/diarization_eval")

    args = parser.parse_args()

    gt_path = Path(args.gt)
    pred_path = Path(args.pred)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_samples_raw = load_ground_truth(gt_path)
    gt_samples = apply_collar_to_gt(gt_samples_raw, args.collar)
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
    sensitivity_df.to_csv(
        out_dir / "diarization_collar_sensitivity.csv",
        index=False,
        encoding="utf-8"
    )

    sensitivity_latex = sensitivity_df.to_latex(
        index=False,
        float_format="%.3f",
        caption="Análisis de sensibilidad de la evaluación de diarización según el margen temporal.",
        label="tab:diarization_collar_sensitivity",
        escape=True,
    )

    Path(out_dir / "diarization_collar_sensitivity.tex").write_text(
        sensitivity_latex,
        encoding="utf-8"
    )

    # ==========================================================
    # Mostrar distribución de locutores
    # ==========================================================

    gt_counter = Counter(seg["speaker"] for seg in gt_samples_raw)
    pred_counter = Counter(seg["speaker"] for seg in pred_samples)

    print("\n=== LOCUTORES EN GROUND TRUTH ===")
    for speaker, n in gt_counter.most_common():
        print(f"{speaker:<45} {n:3d} segmentos")

    print(f"\nTotal locutores GT: {len(gt_counter)}")

    print("\n=== LOCUTORES DETECTADOS POR WHISPERX ===")
    for speaker, n in pred_counter.most_common():
        print(f"{speaker:<15} {n:3d} segmentos")

    print(f"\nTotal locutores detectados: {len(pred_counter)}")
    print()

    mapping, overlap_table = build_speaker_mapping(gt_samples, pred_samples)

    details = build_temporal_samples(
        gt_samples_raw=gt_samples_raw,
        pred_samples=pred_samples,
        mapping=mapping,
        collar=args.collar,
        resolution=args.resolution,
    )

    summary = evaluate_temporal_samples(
        details,
        args.resolution,
    )
    metrics_by_class = class_metrics(details)
    conf_matrix = confusion_matrix(details)
    official_metrics = compute_official_metrics(
        gt_segments_raw=gt_samples_raw,
        pred_segments=pred_samples,
        collar=args.collar,
    )
    plot_collar_accuracy(sensitivity_df)
    plot_collar_class_accuracy(sensitivity_df)
    plot_confusion_matrix(conf_matrix)
    plot_timeline(details)

    gt_speakers = len(set(seg["speaker"] for seg in gt_samples_raw))
    pred_speakers = len(set(seg["speaker"] for seg in pred_samples))
    summary.update({
        "evaluation_method": "temporal_sampling",
        "evaluation_version": "2.0",
        "collar_seconds": args.collar,
        "resolution_seconds": summary["resolution_seconds"],

        "gt_speakers": gt_speakers,
        "predicted_speakers": pred_speakers,
        "speaker_mapping": mapping,

        "gt_segments": len(gt_samples_raw),
        "pred_segments": len(pred_samples),
        "evaluated_samples": summary["evaluated_samples"],

        "metrics_by_class": metrics_by_class,
        "confusion_matrix": conf_matrix,
        "official_metrics": official_metrics,
    })

    pd.DataFrame(details).to_csv(out_dir / "diarization_details.csv", index=False, encoding="utf-8")
    Path(out_dir / "diarization_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    pd.DataFrame([summary]).to_csv(out_dir / "diarization_summary.csv", index=False, encoding="utf-8")

    write_latex_summary(
        summary,
        gt_speakers,
        pred_speakers,
        out_dir / "diarization_summary.tex"
    )

    print("\n=== EVALUACIÓN DIARIZACIÓN TEMPORAL ===\n")
    print(f"GT: {gt_path}")
    print(f"Predicción: {pred_path}")
    print(f"Collar: {args.collar} s")
    print(f"Resolución temporal: {args.resolution} s")
    print()
    print(f"Locutores GT: {gt_speakers}")
    print(f"Locutores predichos: {pred_speakers}")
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
    print()
    print("Métricas oficiales pyannote:")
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

    print()
    print("Archivos generados:")
    print(f"- {FIGURES_DIR / 'diarization_collar_accuracy.png'}")
    print(f"- {FIGURES_DIR / 'diarization_collar_accuracy.pdf'}")
    print(f"- {FIGURES_DIR / 'diarization_collar_classes.png'}")
    print(f"- {FIGURES_DIR / 'diarization_collar_classes.pdf'}")
    print(f"- {FIGURES_DIR / 'diarization_confusion_matrix.png'}")
    print(f"- {FIGURES_DIR / 'diarization_confusion_matrix.pdf'}")
    print(f"- {out_dir / 'diarization_summary.csv'}")
    print(f"- {out_dir / 'diarization_summary.json'}")
    print(f"- {out_dir / 'diarization_details.csv'}")
    print(f"- {out_dir / 'diarization_summary.tex'}")
    print(f"- {FIGURES_DIR / 'diarization_timeline.png'}")
    print(f"- {FIGURES_DIR / 'diarization_timeline.pdf'}")


if __name__ == "__main__":
    main()