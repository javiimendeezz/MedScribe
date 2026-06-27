import argparse, json
from pathlib import Path

def load_whisperx_json(p: Path):
    data = json.loads(p.read_text(encoding="utf-8"))
    segs = data.get("segments", []) or []
    # algunos campos vienen por segmento
    avg_logprob = [s.get("avg_logprob") for s in segs if s.get("avg_logprob") is not None]
    comp_ratio  = [s.get("compression_ratio") for s in segs if s.get("compression_ratio") is not None]
    no_speech   = [s.get("no_speech_prob") for s in segs if s.get("no_speech_prob") is not None]

    def mean(x):
        return sum(x)/len(x) if x else None

    # texto total (por si quieres comparar longitud)
    text = " ".join([(s.get("text") or "").strip() for s in segs]).strip()

    return {
        "file": str(p),
        "n_segments": len(segs),
        "mean_avg_logprob": mean(avg_logprob),
        "mean_compression_ratio": mean(comp_ratio),
        "mean_no_speech_prob": mean(no_speech),
        "text_chars": len(text),
        "text_preview": text[:160].replace("\n", " "),
    }

def load_meta(p: Path):
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Carpeta runs/<modelo> (p.ej. runs/small)")
    ap.add_argument("--a", required=True, help="stem del audio A (p.ej. prueba1_16k_mono)")
    ap.add_argument("--b", required=True, help="stem del audio B (p.ej. prueba2_16k_mono)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    a_json = run_dir / f"{args.a}.json"
    b_json = run_dir / f"{args.b}.json"
    a_meta = run_dir / f"{args.a}.meta.json"
    b_meta = run_dir / f"{args.b}.meta.json"

    A = load_whisperx_json(a_json)
    B = load_whisperx_json(b_json)
    Am = load_meta(a_meta)
    Bm = load_meta(b_meta)

    # añade tiempo si está
    A["execution_time_seconds"] = Am.get("execution_time_seconds")
    B["execution_time_seconds"] = Bm.get("execution_time_seconds")

    def score(x):
        # Heurística simple:
        # - avg_logprob más alto mejor
        # - compression_ratio más bajo mejor (evita repetición)
        # - no_speech_prob más bajo mejor (más habla detectada)
        s = 0.0
        if x["mean_avg_logprob"] is not None:
            s += x["mean_avg_logprob"] * 10.0
        if x["mean_compression_ratio"] is not None:
            s -= x["mean_compression_ratio"] * 2.0
        if x["mean_no_speech_prob"] is not None:
            s -= x["mean_no_speech_prob"] * 5.0
        return s

    A_score = score(A)
    B_score = score(B)

    print("\n=== RESUMEN (WhisperX JSON) ===")
    for name, X in [("A", A), ("B", B)]:
        print(f"\n[{name}] {X['file']}")
        print(f"  segments: {X['n_segments']}")
        print(f"  mean avg_logprob       : {X['mean_avg_logprob']}")
        print(f"  mean compression_ratio : {X['mean_compression_ratio']}")
        print(f"  mean no_speech_prob    : {X['mean_no_speech_prob']}")
        print(f"  exec_time_seconds      : {X.get('execution_time_seconds')}")
        print(f"  text_chars             : {X['text_chars']}")
        print(f"  preview                : {X['text_preview']}")

    print("\n=== PUNTUACIÓN HEURÍSTICA (más alto = mejor) ===")
    print(f"A: {A_score:.3f}")
    print(f"B: {B_score:.3f}")
    winner = "A" if A_score >= B_score else "B"
    print(f"\nGanador sugerido por heurística: {winner}")

if __name__ == "__main__":
    main()
