import argparse
import json
from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer

WORD_RE = re.compile(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ]+\b", re.UNICODE)

CLINICAL_TERM_GROUPS = {
    "symptoms": {
        "dolor", "duele", "molestia", "molestias", "cansancio", "canso",
        "fatiga", "mareo", "mareos", "nausea", "náusea", "fiebre",
        "tos", "ahogo", "asfixia", "asfixio", "sangrado", "inflamacion",
        "inflamación", "hinchazon", "hinchazón", "picor", "ardor",
        "debilidad", "perdida", "pérdida", "inestabilidad",
    },
    "neurological": {
        "dormido", "dormida", "dormidos", "dormidas", "hormigueo",
        "calambre", "calambres", "temblor", "temblores", "sensibilidad",
        "fuerza", "equilibrio", "memoria", "vision", "visión",
        "oido", "oído",
    },
    "functional_limitation": {
        "puedo", "andar", "ando", "caminar", "subir", "bajar",
        "mover", "levantar", "apoyar", "apoyo", "caigo", "caida",
        "caída", "suelo", "ayuda", "ayudeme", "ayúdeme",
    },
    "treatment": {
        "tratamiento", "medicacion", "medicación", "pastilla",
        "pastillas", "inyeccion", "inyección", "cortisona",
        "antibiotico", "antibiótico", "operacion", "operación",
        "cirugia", "cirugía", "rehabilitacion", "rehabilitación",
        "ejercicio",
    },
    "body_region": {
        "cabeza", "cara", "ojo", "ojos", "oído", "oido", "oreja", "orejas",
        "boca", "garganta", "cuello", "hombro", "hombros", "brazo", "brazos",
        "antebrazo", "antebrazos", "codo", "codos", "muñeca", "muñecas",
        "mano", "manos", "dedo", "dedos", "pecho", "espalda", "lumbar",
        "abdomen", "barriga", "cadera", "ingle", "pierna", "piernas",
        "rodilla", "rodillas", "tobillo", "tobillos", "pie", "pies",
    },
    "time_evolution": {
        "desde", "antes", "despues", "después", "ayer", "semana",
        "semanas", "mes", "meses", "empeora", "mejora", "sigue",
        "continua", "continúa",
    },
}

FIRST_PERSON_TERMS = {
    "me", "mi", "yo", "tengo", "estoy", "siento", "llevo",
    "puedo", "ando", "caigo", "apoyo", "dejé", "duele",
}

FILLER_TERMS = {
    "si", "sí", "vale", "bueno", "aja", "ajá", "mmh", "mmm",
    "no", "verdad",
}


def load_summary_reference(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))

    interventions = data["interventions"]

    return [
        {
            "id": item["id"],
            "start": item["start"],
            "end": item["end"],
            "speaker": item["speaker"],
            "text": item["text"],

            # Gold standard
            "reference_selected": item.get("selected", False),

            # Predicción del resumidor
            "score": None,
            "selected": False,
            "summary_method": None,

            # Información adicional específica del algoritmo
            "features": {},
        }
        for item in interventions
    ]


def save_normalized_interventions(interventions, out_path: Path, source: str, speaker: str, method: str, top_k: int):
    output = {
        "metadata": {
            "source": source,
            "speaker": speaker,
            "type": "normalized_interventions",
            "summary_type": "extractive",
            "summary_method": method,
            "top_k": top_k,
        },
        "interventions": interventions,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

def tokenize(text: str):
    return [w.lower() for w in WORD_RE.findall(text)]

def clinical_hits_by_group(tokens):
    hits = {}

    for group, terms in CLINICAL_TERM_GROUPS.items():
        group_hits = sorted({token for token in tokens if token in terms})
        if group_hits:
            hits[group] = group_hits

    return hits


def is_mostly_filler(tokens):
    if not tokens:
        return True

    if len(tokens) <= 3 and all(t in FILLER_TERMS for t in tokens):
        return True

    filler_count = sum(1 for t in tokens if t in FILLER_TERMS)
    return len(tokens) <= 5 and filler_count / len(tokens) >= 0.6


def compute_heuristic_score(intervention):
    text = intervention["text"]
    tokens = tokenize(text)

    clinical_hits = clinical_hits_by_group(tokens)
    n_clinical_groups = len(clinical_hits)
    n_clinical_terms = sum(len(values) for values in clinical_hits.values())
    first_person_hits = [t for t in tokens if t in FIRST_PERSON_TERMS]

    word_count = len(tokens)
    duration = float(intervention["end"]) - float(intervention["start"])

    length_score = 0.0
    if 6 <= word_count <= 35:
        length_score = 1.0
    elif word_count > 35:
        length_score = 0.5

    clinical_score = 1.5 * n_clinical_groups + 0.5 * n_clinical_terms
    first_person_score = 0.75 * len(set(first_person_hits))

    duration_score = 0.5 if duration >= 2.0 else 0.0

    filler_penalty = -3.0 if is_mostly_filler(tokens) else 0.0
    inaudible_penalty = -1.0 if "[inaudible]" in text.lower() else 0.0

    score = (
        length_score
        + clinical_score
        + first_person_score
        + duration_score
        + filler_penalty
        + inaudible_penalty
    )

    return score, {
        "word_count": word_count,
        "duration_seconds": duration,
        "clinical_hits": clinical_hits,
        "clinical_groups": sorted(clinical_hits.keys()),
        "first_person_hits": sorted(set(first_person_hits)),
        "length_score": length_score,
        "clinical_score": clinical_score,
        "first_person_score": first_person_score,
        "duration_score": duration_score,
        "filler_penalty": filler_penalty,
        "inaudible_penalty": inaudible_penalty,
    }


def select_top_interventions(interventions, top_k):
    ranked = sorted(
        interventions,
        key=lambda x: (x["score"], x["start"]),
        reverse=True,
    )

    selected_ids = {item["id"] for item in ranked[:top_k]}

    for item in interventions:
        item["selected"] = item["id"] in selected_ids

    return interventions


def run_heuristic(interventions, top_k):
    scored = []

    for item in interventions:
        item = item.copy()
        score, features = compute_heuristic_score(item)

        item["score"] = score
        item["summary_method"] = "heuristic"
        item["features"] = features

        scored.append(item)

    return select_top_interventions(scored, top_k)


def run_tfidf(interventions, top_k):
    texts = [item["text"] for item in interventions]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[\wáéíóúüñÁÉÍÓÚÜÑ]{2,}\b",
        stop_words=None,
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    scored = []

    for idx, item in enumerate(interventions):
        item = item.copy()

        row = tfidf_matrix[idx]
        score = float(row.sum())
        nonzero_terms = int(row.count_nonzero())
        max_tfidf = float(row.max()) if nonzero_terms > 0 else 0.0
        mean_tfidf = score / nonzero_terms if nonzero_terms > 0 else 0.0

        item["score"] = score
        item["summary_method"] = "tfidf"
        item["features"] = {
            "tfidf_score": score,
            "nonzero_terms": nonzero_terms,
            "max_tfidf": max_tfidf,
            "mean_tfidf": mean_tfidf,
        }

        scored.append(item)

    return select_top_interventions(scored, top_k)


def main():
    parser = argparse.ArgumentParser(
        description="Prepara intervenciones normalizadas para resumen extractivo."
    )
    parser.add_argument(
        "--source",
        choices=["gt"],
        default="gt",
        help="Fuente de las intervenciones. Por ahora solo ground truth.",
    )
    parser.add_argument(
        "--input",
        default="ground_truth/consulta1_patient_summary_reference.json",
        help="JSON de referencia con intervenciones anotadas.",
    )
    parser.add_argument(
        "--speaker",
        default="PACIENTE",
        help="Locutor objetivo.",
    )
    parser.add_argument(
        "--method",
        choices=["none", "heuristic", "tfidf"],
        default="none",
        help="Método de resumen extractivo.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=19,
        help="Número de intervenciones seleccionadas por el método.",
    )
    parser.add_argument(
        "--out_dir",
        default="runs/summaries/normalized_gt",
        help="Carpeta de salida.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    if args.method == "none":
        out_path = out_dir / "normalized_interventions.json"
    else:
        out_path = out_dir / f"{args.method}_summary.json"

    if args.source == "gt":
        interventions = load_summary_reference(input_path)
    else:
        raise ValueError(f"Fuente no soportada: {args.source}")

    if args.method == "heuristic":
        interventions = run_heuristic(
            interventions=interventions,
            top_k=args.top_k,
        )
    elif args.method == "tfidf":
        interventions = run_tfidf(
            interventions=interventions,
            top_k=args.top_k,
        )

    save_normalized_interventions(
        interventions=interventions,
        out_path=out_path,
        source=args.source,
        speaker=args.speaker,
        method=args.method,
        top_k=args.top_k,
    )

    selected = [
    i for i in interventions
    if i["reference_selected"]
    ]

    print("\n=== INTERVENCIONES NORMALIZADAS ===")
    print(f"Fuente: {args.source}")
    print(f"Locutor: {args.speaker}")
    print(f"Intervenciones totales: {len(interventions)}")
    print(f"Intervenciones marcadas como referencia: {len(selected)}")
    print(f"Archivo generado: {out_path}")


if __name__ == "__main__":
    main()