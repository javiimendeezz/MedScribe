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
        return data.get("execution_time_seconds")
    except Exception:
        return None

def repetition_metrics(text: str, min_n: int = 3, max_n: int = 8) -> dict:
    words = text.split()

    if len(words) < min_n:
        return {
            "repetition_score": 0.0,
            "max_repeated_phrase": "",
            "max_repeated_count": 0,
            "repeated_token_ratio": 0.0,
            "repetition_flag": "sin_repetición"
        }

    best_phrase = ""
    best_count = 0
    repeated_token_estimate = 0

    for n in range(min_n, max_n + 1):
        ngrams = [" ".join(words[i:i+n]) for i in range(len(words) - n + 1)]
        counts = Counter(ngrams)

        for phrase, count in counts.items():
            if count > best_count:
                best_phrase = phrase
                best_count = count

            if count >= 3:
                repeated_token_estimate += (count - 1) * n

    repeated_token_ratio = min(repeated_token_estimate / len(words), 1.0)

    # Score interpretable: porcentaje aproximado de texto afectado por repeticiones
    repetition_score = repeated_token_ratio

    if best_count >= 20 or repeated_token_ratio >= 0.30:
        flag = "alta"
    elif best_count >= 8 or repeated_token_ratio >= 0.10:
        flag = "media"
    elif best_count >= 3:
        flag = "baja"
    else:
        flag = "sin_repetición"

    return {
        "repetition_score": repetition_score,
        "max_repeated_phrase": best_phrase,
        "max_repeated_count": best_count,
        "repeated_token_ratio": repeated_token_ratio,
        "repetition_flag": flag
    }


def write_latex_table(df: pd.DataFrame, out_path: Path):
    latex = df.to_latex(
        index=False,
        float_format="%.3f",
        caption="Comparación de modelos ASR frente al ground truth.",
        label="tab:asr_comparison",
        escape=True,
    )

    out_path.write_text(latex, encoding="utf-8")


def plot_error_metrics(df: pd.DataFrame):
    plot_df = df.copy()
    plot_df["Modelo"] = plot_df["Motor"] + " " + plot_df["Modelo"]

    plt.figure(figsize=(10, 5))
    x = range(len(plot_df))
    width = 0.35

    plt.bar([i - width/2 for i in x], plot_df["WER"], width, label="WER")
    plt.bar([i + width/2 for i in x], plot_df["CER"], width, label="CER")

    plt.xticks(x, plot_df["Modelo"], rotation=45, ha="right")
    plt.ylabel("Error")
    plt.title("WER y CER por modelo")
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "asr_error_metrics.png", dpi=300)
    plt.close()


def plot_execution_time(df: pd.DataFrame):
    plot_df = df.dropna(subset=["Tiempo_s"]).copy()
    plot_df["Modelo"] = plot_df["Motor"] + " " + plot_df["Modelo"]

    plt.figure(figsize=(10, 5))
    plt.bar(plot_df["Modelo"], plot_df["Tiempo_s"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Tiempo de ejecución (s)")
    plt.title("Tiempo de ejecución por modelo")
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "asr_execution_time.png", dpi=300)
    plt.close()


def plot_tradeoff(df: pd.DataFrame):
    plot_df = df.dropna(subset=["Tiempo_s"]).copy()
    plot_df["Modelo"] = plot_df["Motor"] + " " + plot_df["Modelo"]

    plt.figure(figsize=(8, 5))
    plt.scatter(plot_df["Tiempo_s"], plot_df["WER"])

    for _, row in plot_df.iterrows():
        plt.annotate(row["Modelo"], (row["Tiempo_s"], row["WER"]), fontsize=8)

    plt.xlabel("Tiempo de ejecución (s)")
    plt.ylabel("WER")
    plt.title("Compromiso entre tiempo de ejecución y WER")
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "asr_time_vs_wer.png", dpi=300)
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
        rep = repetition_metrics(pred_norm)

        rows.append({
            "Motor": item["engine"],
            "Modelo": item["model"],
            "WER": model_wer,
            "CER": model_cer,
            "Tiempo_s": exec_time,
            "Palabras_GT": gt_words,
            "Palabras_pred": pred_words,
            "Diferencia_palabras": pred_words - gt_words,
            "Repetition_score": rep["repetition_score"],
	    "Repeated_token_ratio": rep["repeated_token_ratio"],
	    "Max_repeated_phrase": rep["max_repeated_phrase"],
	    "Max_repeated_count": rep["max_repeated_count"],
	    "Repetition_flag": rep["repetition_flag"],
        })

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("No se pudo evaluar ningún modelo. Revisa las rutas de runs/.")

    df = df.sort_values(["WER", "CER", "Tiempo_s"], ascending=[True, True, True])

    csv_path = RESULTS_DIR / "comparison.csv"
    json_path = RESULTS_DIR / "comparison.json"
    tex_path = RESULTS_DIR / "comparison.tex"

    df.to_csv(csv_path, index=False, encoding="utf-8")
    df.to_json(json_path, orient="records", force_ascii=False, indent=2)
    write_latex_table(df, tex_path)

    plot_error_metrics(df)
    plot_execution_time(df)
    plot_tradeoff(df)

    print("\n=== COMPARACIÓN ASR FRENTE A GROUND TRUTH ===\n")
    print(df.to_string(index=False))

    print("\nArchivos generados:")
    print(f"- {csv_path}")
    print(f"- {json_path}")
    print(f"- {tex_path}")
    print(f"- {FIGURES_DIR / 'asr_error_metrics.png'}")
    print(f"- {FIGURES_DIR / 'asr_execution_time.png'}")
    print(f"- {FIGURES_DIR / 'asr_time_vs_wer.png'}")


if __name__ == "__main__":
    main()