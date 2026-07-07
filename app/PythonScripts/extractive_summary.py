import argparse
import json
from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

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


def save_normalized_interventions(interventions, out_path,source, speaker,method,top_k,top_k_mode,summary_ratio,min_k,max_k,):
    output = {
        "metadata": {
            "source": source,
            "speaker": speaker,
            "type": "normalized_interventions",
            "summary_type": "extractive",
            "summary_method": method,
            "top_k": top_k,
            "top_k_mode": top_k_mode,
            "summary_ratio": summary_ratio,
            "min_k": min_k,
            "max_k": max_k,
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

def run_textrank(interventions, top_k):
    texts = [item["text"] for item in interventions]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[\wáéíóúüñÁÉÍÓÚÜÑ]{2,}\b",
        stop_words=None,
    )

    tfidf_matrix = vectorizer.fit_transform(texts)
    similarity_matrix = cosine_similarity(tfidf_matrix)

    graph = nx.from_numpy_array(similarity_matrix)

    pagerank_scores = nx.pagerank(graph, weight="weight")

    scored = []

    for idx, item in enumerate(interventions):
        item = item.copy()

        score = float(pagerank_scores[idx])

        item["score"] = score
        item["summary_method"] = "textrank"
        item["features"] = {
            "pagerank_score": score,
            "mean_similarity": float(similarity_matrix[idx].mean()),
            "max_similarity": float(similarity_matrix[idx].max()),
        }

        scored.append(item)

    return select_top_interventions(scored, top_k)

def compute_embeddings(texts, model_name=DEFAULT_EMBEDDING_MODEL):
    model = SentenceTransformer(model_name)
    return model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

def run_embedding_centroid(interventions, top_k):
    texts = [item["text"] for item in interventions]
    embeddings = compute_embeddings(texts)

    centroid = embeddings.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)

    similarities = embeddings @ centroid

    scored = []

    for idx, item in enumerate(interventions):
        item = item.copy()
        score = float(similarities[idx])

        item["score"] = score
        item["summary_method"] = "embedding_centroid"
        item["features"] = {
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
            "centroid_similarity": score,
        }

        scored.append(item)

    return select_top_interventions(scored, top_k)


def run_embedding_textrank(interventions, top_k):
    texts = [item["text"] for item in interventions]
    embeddings = compute_embeddings(texts)

    similarity_matrix = embeddings @ embeddings.T
    np.fill_diagonal(similarity_matrix, 0.0)

    graph = nx.from_numpy_array(similarity_matrix)
    pagerank_scores = nx.pagerank(graph, weight="weight")

    scored = []

    for idx, item in enumerate(interventions):
        item = item.copy()
        score = float(pagerank_scores[idx])

        item["score"] = score
        item["summary_method"] = "embedding_textrank"
        item["features"] = {
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
            "pagerank_score": score,
            "mean_similarity": float(similarity_matrix[idx].mean()),
            "max_similarity": float(similarity_matrix[idx].max()),
        }

        scored.append(item)

    return select_top_interventions(scored, top_k)

def run_embedding_queries(interventions, top_k, queries_path):
    texts = [item["text"] for item in interventions]
    queries = load_clinical_queries(Path(queries_path))

    query_names = list(queries.keys())
    query_texts = [queries[name] for name in query_names]

    all_texts = texts + query_texts
    all_embeddings = compute_embeddings(all_texts)

    intervention_embeddings = all_embeddings[:len(texts)]
    query_embeddings = all_embeddings[len(texts):]

    similarity_matrix = intervention_embeddings @ query_embeddings.T

    scored = []

    for idx, item in enumerate(interventions):
        item = item.copy()

        similarities = {
            query_names[j]: float(similarity_matrix[idx, j])
            for j in range(len(query_names))
        }

        best_query = max(similarities, key=similarities.get)
        score = similarities[best_query]

        item["score"] = score
        item["summary_method"] = "embedding_queries"
        item["features"] = {
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
            "queries_path": str(queries_path),
            "best_query": best_query,
            "best_query_similarity": score,
            "query_similarities": similarities,
        }

        scored.append(item)

    return select_top_interventions(scored, top_k)

def load_clinical_queries(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, dict) or not data:
        raise ValueError(f"El archivo de queries clínicas no es válido: {path}")

    return data

def run_hybrid(interventions, top_k, alpha, queries_path):
    heuristic_items = []

    for item in interventions:
        item_copy = item.copy()
        score, features = compute_heuristic_score(item_copy)
        heuristic_items.append({
            "id": item["id"],
            "score": score,
            "features": features,
        })

    texts = [item["text"] for item in interventions]
    queries = load_clinical_queries(Path(queries_path))

    query_names = list(queries.keys())
    query_texts = [queries[name] for name in query_names]

    all_embeddings = compute_embeddings(texts + query_texts)

    intervention_embeddings = all_embeddings[:len(texts)]
    query_embeddings = all_embeddings[len(texts):]

    similarity_matrix = intervention_embeddings @ query_embeddings.T

    embedding_scores = []
    embedding_features = []

    for idx in range(len(interventions)):
        similarities = {
            query_names[j]: float(similarity_matrix[idx, j])
            for j in range(len(query_names))
        }

        best_query = max(similarities, key=similarities.get)
        best_score = similarities[best_query]

        embedding_scores.append(best_score)
        embedding_features.append({
            "best_query": best_query,
            "best_query_similarity": best_score,
            "query_similarities": similarities,
        })

    heuristic_scores = [item["score"] for item in heuristic_items]

    heuristic_norm = minmax_normalize(heuristic_scores)
    embedding_norm = minmax_normalize(embedding_scores)

    scored = []

    for idx, item in enumerate(interventions):
        item = item.copy()

        final_score = (
            (1.0 - alpha) * heuristic_norm[idx]
            + alpha * embedding_norm[idx]
        )

        item["score"] = float(final_score)
        item["summary_method"] = "hybrid"
        item["features"] = {
            "alpha": alpha,
            "heuristic_score_raw": heuristic_scores[idx],
            "heuristic_score_norm": heuristic_norm[idx],
            "embedding_score_raw": embedding_scores[idx],
            "embedding_score_norm": embedding_norm[idx],
            "heuristic_features": heuristic_items[idx]["features"],
            "embedding_features": embedding_features[idx],
        }

        scored.append(item)

    return select_top_interventions(scored, top_k)


def minmax_normalize(values):
    min_v = min(values)
    max_v = max(values)

    if max_v == min_v:
        return [0.0 for _ in values]

    return [
        (value - min_v) / (max_v - min_v)
        for value in values
    ]


def resolve_top_k(n_interventions, args):
    if args.top_k_mode == "fixed":
        return args.top_k

    top_k = round(args.summary_ratio * n_interventions)
    top_k = max(args.min_k, top_k)
    top_k = min(args.max_k, top_k)
    top_k = min(top_k, n_interventions)

    return top_k


def load_whisperx_interventions(path: Path, target_speaker: str):
    data = json.loads(path.read_text(encoding="utf-8"))

    interventions = []

    for seg in data.get("segments", []):
        if seg.get("speaker") != target_speaker:
            continue

        text = (seg.get("text") or "").strip()
        if not text:
            continue

        interventions.append({
            "id": len(interventions) + 1,
            "start": float(seg.get("start", 0.0)),
            "end": float(seg.get("end", 0.0)),
            "speaker": target_speaker,
            "text": text,
            "reference_selected": False,
            "score": None,
            "selected": False,
            "summary_method": None,
            "features": {},
        })

    return interventions


def main():
    parser = argparse.ArgumentParser(
        description="Prepara intervenciones normalizadas para resumen extractivo."
    )
    parser.add_argument(
         "--source",
         choices=["gt", "whisperx"],
         default="gt",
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
        choices=[
            "none",
            "heuristic",
            "tfidf",
            "textrank",
            "embedding_centroid",
            "embedding_textrank",
            "embedding_queries",
            "hybrid",
        ],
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
        "--top_k_mode",
        choices=["fixed", "ratio"],
        default="fixed",
        help="Modo de selección del número de intervenciones.",
    )
    parser.add_argument(
        "--summary_ratio",
        type=float,
        default=0.16,
        help="Proporción de intervenciones seleccionadas si top_k_mode=ratio.",
    )
    parser.add_argument(
        "--min_k",
        type=int,
        default=5,
        help="Número mínimo de intervenciones si top_k_mode=ratio.",
    )

    parser.add_argument(
        "--max_k",
        type=int,
        default=25,
        help="Número máximo de intervenciones si top_k_mode=ratio.",
    )
    parser.add_argument(
        "--queries",
        default=str(SCRIPT_DIR / "resources" / "clinical_queries_es.json"),
        help="Archivo JSON con queries clínicas para métodos basados en embeddings.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Peso del componente semántico en el método híbrido.",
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
    elif args.source == "whisperx":
        interventions = load_whisperx_interventions(input_path, args.speaker)
    else:
        raise ValueError(f"Fuente no soportada: {args.source}")

    effective_top_k = resolve_top_k(len(interventions), args)

    if args.method == "heuristic":
        interventions = run_heuristic(
            interventions=interventions,
            top_k=effective_top_k,
        )
    elif args.method == "tfidf":
        interventions = run_tfidf(
            interventions=interventions,
            top_k=effective_top_k,
        )
    elif args.method == "textrank":
        interventions = run_textrank(
            interventions=interventions,
            top_k=effective_top_k,
        )
    elif args.method == "embedding_centroid":
        interventions = run_embedding_centroid(
            interventions=interventions,
            top_k=effective_top_k,
        )
    elif args.method == "embedding_textrank":
        interventions = run_embedding_textrank(
            interventions=interventions,
            top_k=effective_top_k,
        )
    elif args.method == "embedding_queries":
        interventions = run_embedding_queries(
            interventions=interventions,
            top_k=effective_top_k,
            queries_path=args.queries,
        )
    elif args.method == "hybrid":
        interventions = run_hybrid(
            interventions=interventions,
            top_k=effective_top_k,
            alpha=args.alpha,
            queries_path=args.queries,
        )

    save_normalized_interventions(
        interventions=interventions,
        out_path=out_path,
        source=args.source,
        speaker=args.speaker,
        method=args.method,
        top_k=effective_top_k,
        top_k_mode=args.top_k_mode,
        summary_ratio=args.summary_ratio,
        min_k=args.min_k,
        max_k=args.max_k,
    )

    selected = [i for i in interventions if i["selected"]]

    print(f"Intervenciones seleccionadas para el resumen: {len(selected)}")

    print("\n=== INTERVENCIONES NORMALIZADAS ===")
    print(f"Fuente: {args.source}")
    print(f"Locutor: {args.speaker}")
    print(f"Intervenciones totales: {len(interventions)}")
    print(f"Intervenciones marcadas como referencia: {len(selected)}")
    print(f"Archivo generado: {out_path}")


if __name__ == "__main__":
    main()