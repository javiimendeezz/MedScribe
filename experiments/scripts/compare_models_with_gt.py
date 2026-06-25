import json
import re
import unicodedata
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
from jiwer import wer, cer


GT_PATH = Path("ground_truth/consulta1_groundtruth.tsv")
RESULTS_DIR = Path("runs/results")
FIGURES_DIR = Path("figures")
AUDIO_DURATION_SECONDS = 695.12  # duración de consulta1_16k_mono.wav

MODELS = [
    {
        "engine": "WhisperX",
        "model": "base",
        "txt": Path("runs/whisperx_base/consulta1_16k_mono.txt"),
        "meta": Path("runs/whisperx_base/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "WhisperX",
        "model": "small",
        "txt": Path("runs/whisperx_small/consulta1_16k_mono.txt"),
        "meta": Path("runs/whisperx_small/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "WhisperX",
        "model": "medium",
        "txt": Path("runs/whisperx_medium/consulta1_16k_mono.txt"),
        "meta": Path("runs/whisperx_medium/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "Vosk",
        "model": "small-es",
        "txt": Path("runs/vosk/consulta1_16k_mono.txt"),
        "meta": Path("runs/vosk/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "whisper.cpp",
        "model": "tiny-q5_1",
        "txt": Path("runs/whispercpp_tiny/consulta1_16k_mono.txt"),
        "meta": Path("runs/whispercpp_tiny/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "whisper.cpp",
        "model": "base-q5_1",
        "txt": Path("runs/whispercpp_base/consulta1_16k_mono.txt"),
        "meta": Path("runs/whispercpp_base/consulta1_16k_mono.meta.json"),
    },
    {
        "engine": "whisper.cpp",
        "model": "small-q5_1",
        "txt": Path("runs/whispercpp_small/consulta1_16k_mono.txt"),
        "meta": Path("runs/whispercpp_small/consulta1_16k_mono.meta.json"),
    },
]

PRETTY_NAMES = {
    ("WhisperX", "medium"): "WhisperX Medium",
    ("WhisperX", "small"): "WhisperX Small",
    ("WhisperX", "base"): "WhisperX Base",
    ("Vosk", "small-es"): "Vosk Small-ES",
    ("whisper.cpp", "small-q5_1"): "whisper.cpp Small",
    ("whisper.cpp", "base-q5_1"): "whisper.cpp Base",
    ("whisper.cpp", "tiny-q5_1"): "whisper.cpp Tiny",
}

FLAG_NAMES = {
    "sin_evidencia": "Sin evidencia",
    "baja": "Baja",
    "media": "Media",
    "alta": "Alta",
}


def pretty_model_name(engine: str, model: str) -> str:
    return PRETTY_NAMES.get((engine, model), f"{engine} {model}".replace("_", "-"))


def pretty_flag(flag: str) -> str:
    return FLAG_NAMES.get(flag, flag.replace("_", " ").capitalize())


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("[inaudible]", " ")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-zñ0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_ground_truth(path: Path) -> str:
    texts = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if "|" not in line:
                continue

            _, text = line.split("|", 1)
            text = text.strip()

            if text:
                texts.append(text)

    return " ".join(texts)


def load_prediction(path: Path) -> str:
    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8", errors="ignore")


def load_execution_time(meta_path: Path):
    if not meta_path.exists():
        return None

    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))

        possible_keys = [
            "execution_time_seconds",
            "execution_seconds",
            "elapsed_seconds",
            "runtime_seconds",
            "time_seconds",
        ]

        for key in possible_keys:
            if key in data:
                return data[key]

        meta = data.get("meta", {})
        if isinstance(meta, dict):
            for key in possible_keys:
                if key in meta:
                    return meta[key]

        return None

    except Exception:
        return None

def get_ngrams(words, n):
    return [" ".join(words[i:i+n]) for i in range(len(words) - n + 1)]


def consecutive_repetition_metrics(text: str, min_n: int = 5, max_n: int = 10) -> dict:
    words = text.split()

    if len(words) < min_n:
        return {
            "max_repeated_phrase": "",
            "max_repeated_count": 0,
            "max_consecutive_repetitions": 0,
            "hallucination_index": 0,
            "hallucination_flag": "sin_evidencia"
        }

    best_phrase = ""
    best_total_count = 0
    best_consecutive = 0
    best_n = 0

    for n in range(min_n, max_n + 1):
        ngrams = get_ngrams(words, n)

        counts = Counter(ngrams)
        phrase, count = counts.most_common(1)[0]

        if count > best_total_count:
            best_phrase = phrase
            best_total_count = count
            best_n = n

        current_run = 1
        local_best_run = 1

        for i in range(1, len(ngrams)):
            if ngrams[i] == ngrams[i - 1]:
                current_run += 1
                local_best_run = max(local_best_run, current_run)
            else:
                current_run = 1

        if local_best_run > best_consecutive:
            best_consecutive = local_best_run

    hallucination_index = best_consecutive * best_n

    if best_consecutive >= 20 or hallucination_index >= 120:
        flag = "alta"
    elif best_consecutive >= 8 or hallucination_index >= 50:
        flag = "media"
    elif best_consecutive >= 4 or hallucination_index >= 25:
        flag = "baja"
    else:
        flag = "sin_evidencia"

    return {
        "max_repeated_phrase": best_phrase,
        "max_repeated_count": best_total_count,
        "max_consecutive_repetitions": best_consecutive,
        "hallucination_index": hallucination_index,
        "hallucination_flag": flag
    }


def write_main_latex_table(df: pd.DataFrame, out_path: Path):
    cols = ["Modelo_mostrar", "WER", "CER", "Tiempo_s", "RTF"]
    main_df = df[cols].copy()

    main_df = main_df.rename(columns={
        "Modelo_mostrar": "Modelo",
        "Tiempo_s": "Tiempo (s)",
    })

    latex = main_df.to_latex(
        index=False,
        float_format="%.3f",
        caption="Comparación principal de modelos ASR frente al ground truth.",
        label="tab:asr_comparison_main",
        escape=True,
    )

    out_path.write_text(latex, encoding="utf-8")


def write_hallucination_latex_table(df: pd.DataFrame, out_path: Path):
    cols = [
    "Modelo_mostrar",
    "Diferencia_palabras",
    "Max_consecutive_repetitions",
    "Hallucination_index",
    "Hallucination_flag",
    ]

    hall_df = df[cols].copy()

    hall_df = hall_df.rename(columns={
        "Modelo_mostrar": "Modelo",
        "Diferencia_palabras": "Δ palabras",
        "Max_consecutive_repetitions": "Rep. consec.",
        "Hallucination_index": "Índice",
        "Hallucination_flag": "Nivel",
    })

    latex = hall_df.to_latex(
        index=False,
        float_format="%.3f",
        caption="Análisis de estabilidad textual y repeticiones anómalas.",
        label="tab:asr_hallucination_analysis",
        escape=False,
    )

    out_path.write_text(latex, encoding="utf-8")


def plot_error_metrics(df: pd.DataFrame):
    plot_df = df.copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(10, 5))
    x = range(len(plot_df))
    width = 0.35

    plt.bar([i - width/2 for i in x], plot_df["WER"], width, label="WER")
    plt.bar([i + width/2 for i in x], plot_df["CER"], width, label="CER")

    plt.xticks(x, plot_df["Modelo_plot"], rotation=45, ha="right")
    plt.ylabel("Error")
    plt.title("WER y CER por modelo")
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "asr_error_metrics.png", dpi=300)
    plt.close()


def plot_execution_time(df: pd.DataFrame):
    plot_df = df.dropna(subset=["Tiempo_s"]).copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(10, 5))
    plt.bar(plot_df["Modelo_plot"], plot_df["Tiempo_s"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Tiempo de ejecución (s)")
    plt.title("Tiempo de ejecución por modelo")
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "asr_execution_time.png", dpi=300)
    plt.close()


def plot_tradeoff(df: pd.DataFrame):
    plot_df = df.dropna(subset=["Tiempo_s"]).copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(8, 5))
    plt.scatter(plot_df["Tiempo_s"], plot_df["WER"])

    for _, row in plot_df.iterrows():
        plt.annotate(row["Modelo_plot"], (row["Tiempo_s"], row["WER"]), fontsize=8)

    plt.xlabel("Tiempo de ejecución (s)")
    plt.ylabel("WER")
    plt.title("Compromiso entre tiempo de ejecución y WER")
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "asr_time_vs_wer.png", dpi=300)
    plt.close()



def plot_rtf(df: pd.DataFrame):
    plot_df = df.dropna(subset=["RTF"]).copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(10, 5))
    plt.bar(plot_df["Modelo_plot"], plot_df["RTF"])
    plt.axhline(1.0, linestyle="--", linewidth=1)

    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RTF")
    plt.title("Factor de tiempo real (RTF) por modelo")
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "asr_rtf.png", dpi=300)
    plt.close()

def plot_rtf_vs_wer(df: pd.DataFrame):
    plot_df = df.dropna(subset=["RTF"]).copy()
    plot_df["Modelo_plot"] = plot_df["Modelo_mostrar"]

    plt.figure(figsize=(9, 6))
    plt.scatter(plot_df["RTF"], plot_df["WER"])

    for _, row in plot_df.iterrows():
        plt.annotate(row["Modelo_plot"], (row["RTF"], row["WER"]), fontsize=8)

    plt.axvline(1.0, linestyle="--", linewidth=1)

    plt.xlabel("RTF")
    plt.ylabel("WER")
    plt.title("Compromiso entre RTF y WER")
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "asr_rtf_vs_wer.png", dpi=300)
    plt.close()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not GT_PATH.exists():
        raise FileNotFoundError(f"No existe el ground truth: {GT_PATH}")

    gt_raw = load_ground_truth(GT_PATH)
    gt_norm = normalize_text(gt_raw)

    rows = []

    for item in MODELS:
        pred_raw = load_prediction(item["txt"])

        if not pred_raw:
            print(f"AVISO: No se encontró transcripción para {item['engine']} {item['model']}: {item['txt']}")
            continue

        pred_norm = normalize_text(pred_raw)

        model_wer = wer(gt_norm, pred_norm)
        model_cer = cer(gt_norm, pred_norm)

        gt_words = len(gt_norm.split())
        pred_words = len(pred_norm.split())

        exec_time = load_execution_time(item["meta"])
        rtf = exec_time / AUDIO_DURATION_SECONDS if exec_time is not None else None
        rep = consecutive_repetition_metrics(pred_norm)

        rows.append({
            "Motor": item["engine"],
            "Modelo": item["model"],
            "Modelo_mostrar": pretty_model_name(item["engine"], item["model"]),
            "WER": model_wer,
            "CER": model_cer,
            "Tiempo_s": exec_time,
            "RTF": rtf,
            "Palabras_GT": gt_words,
            "Palabras_pred": pred_words,
            "Diferencia_palabras": pred_words - gt_words,
            "Max_repeated_phrase": rep["max_repeated_phrase"],
            "Max_repeated_count": rep["max_repeated_count"],
            "Max_consecutive_repetitions": rep["max_consecutive_repetitions"],
            "Hallucination_index": rep["hallucination_index"],
            "Hallucination_flag": pretty_flag(rep["hallucination_flag"]),
        })

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("No se pudo evaluar ningún modelo. Revisa las rutas de runs/.")

    df = df.sort_values(["WER", "CER", "Tiempo_s"], ascending=[True, True, True])

    csv_path = RESULTS_DIR / "comparison.csv"
    json_path = RESULTS_DIR / "comparison.json"
    main_tex_path = RESULTS_DIR / "comparison_main.tex"
    hall_tex_path = RESULTS_DIR / "comparison_hallucinations.tex"

    df.to_csv(csv_path, index=False, encoding="utf-8")
    df.to_json(json_path, orient="records", force_ascii=False, indent=2)
    write_main_latex_table(df, main_tex_path)
    write_hallucination_latex_table(df, hall_tex_path)

    plot_error_metrics(df)
    plot_execution_time(df)
    plot_tradeoff(df)
    plot_rtf(df)
    plot_rtf_vs_wer(df)

    print("\n=== COMPARACIÓN ASR FRENTE A GROUND TRUTH ===\n")
    print(df.to_string(index=False))

    print("\nArchivos generados:")
    print(f"- {csv_path}")
    print(f"- {json_path}")
    print(f"- {FIGURES_DIR / 'asr_error_metrics.png'}")
    print(f"- {FIGURES_DIR / 'asr_execution_time.png'}")
    print(f"- {FIGURES_DIR / 'asr_time_vs_wer.png'}")
    print(f"- {main_tex_path}")
    print(f"- {hall_tex_path}")
    print(f"- {FIGURES_DIR / 'asr_rtf.png'}")
    print(f"- {FIGURES_DIR / 'asr_rtf_vs_wer.png'}")


if __name__ == "__main__":
    main()