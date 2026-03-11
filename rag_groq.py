import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


@dataclass
class Chunk:
    idx: int
    text: str
    metadata: Dict[str, Any]


def load_records(json_path: str) -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        # Common fallback if dataset is wrapped in a key.
        for key in ("data", "items", "records", "questions"):
            if key in data and isinstance(data[key], list):
                return data[key]

    raise ValueError("Unsupported JSON format. Expected a list of records.")


def record_to_text(record: Dict[str, Any]) -> str:
    title = str(record.get("Title", "")).strip()
    subtitle = str(record.get("Subtitle", "")).strip()
    chapter = str(record.get("chapter", "")).strip()
    example = str(record.get("Example", "")).strip()
    solution = str(record.get("Solution", "")).strip()
    final_answer = record.get("Final_answer", "")

    if isinstance(final_answer, dict):
        final_answer_text = json.dumps(final_answer, ensure_ascii=True)
    else:
        final_answer_text = str(final_answer).strip()

    parts = [
        f"Title: {title}",
        f"Subtitle: {subtitle}",
        f"Chapter: {chapter}",
        f"Problem: {example}",
        f"Solution: {solution}",
        f"Final Answer: {final_answer_text}",
    ]
    return "\n".join(parts)


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def build_chunks(records: List[Dict[str, Any]]) -> List[Chunk]:
    chunks: List[Chunk] = []
    counter = 0

    for rec_idx, rec in enumerate(records):
        full_text = record_to_text(rec)
        for piece in chunk_text(full_text):
            chunks.append(
                Chunk(
                    idx=counter,
                    text=piece,
                    metadata={
                        "record_index": rec_idx,
                        "title": rec.get("Title", ""),
                        "chapter": rec.get("chapter", ""),
                    },
                )
            )
            counter += 1

    return chunks


def embed_chunks(chunks: List[Chunk], model_name: str) -> np.ndarray:
    embedder = SentenceTransformer(model_name)
    vectors = embedder.encode([c.text for c in chunks], normalize_embeddings=True)
    return np.asarray(vectors, dtype="float32")


def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(
    query: str,
    chunks: List[Chunk],
    index: faiss.IndexFlatIP,
    embed_model_name: str,
    top_k: int,
) -> List[Tuple[Chunk, float]]:
    embedder = SentenceTransformer(embed_model_name)
    q_vec = embedder.encode([query], normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype="float32")

    scores, indices = index.search(q_vec, top_k)

    results: List[Tuple[Chunk, float]] = []
    for pos, score in zip(indices[0], scores[0]):
        if pos == -1:
            continue
        results.append((chunks[int(pos)], float(score)))

    return results


def ask_groq(query: str, contexts: List[Tuple[Chunk, float]], model: str) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY environment variable.")

    context_text = "\n\n".join(
        [
            f"[Score: {score:.4f}] [Chapter: {chunk.metadata.get('chapter', '')}]\n{chunk.text}"
            for chunk, score in contexts
        ]
    )

    system_prompt = (
        "You are a Math tutor assistant. Use ONLY the provided context. "
        "If the context is insufficient, say: 'I do not have enough context.' "
        "Show concise reasoning and a final answer in plain mathematical text. "
        "Do not use LaTeX formatting such as \\( \\), $$ $$, \\frac, \\sqrt, ^{ }, or _{ }."
    )

    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question:\n{query}\n\n"
        "Return in this exact format:\n"
        "Reasoning: <short plain-text steps>\n"
        "Final answer: <plain mathematical form, no LaTeX>"
    )

    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    raw = resp.choices[0].message.content or ""
    return latex_to_plain_text(raw)


def latex_to_plain_text(text: str) -> str:
    """Convert common LaTeX fragments into readable plain mathematical text."""
    out = text
    out = re.sub(r"\\\\\((.*?)\\\\\)", r"\1", out)
    out = re.sub(r"\\\\\[(.*?)\\\\\]", r"\1", out)
    out = out.replace("$$", "")
    out = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", out)
    out = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", out)
    out = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", out)
    out = re.sub(r"_\{([^{}]+)\}", r"_(\1)", out)
    out = out.replace("\\times", "*")
    out = out.replace("\\cdot", "*")
    out = out.replace("\\int", "integral")
    out = out.replace("\\", "")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def main() -> None:
    # Load environment variables from .env next to this script.
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    load_dotenv(dotenv_path=env_path)

    parser = argparse.ArgumentParser(description="RAG over MathQuest.json using Groq 70B model")
    parser.add_argument("--json", default="MathQuest.json", help="Path to dataset JSON")
    parser.add_argument(
        "--embed-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Free Hugging Face embedding model",
    )
    parser.add_argument(
        "--model",
        default="llama-3.3-70b-versatile",
        help="Groq chat model",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Number of retrieved chunks")
    parser.add_argument("--query", required=True, help="User question")
    args = parser.parse_args()

    records = load_records(args.json)
    chunks = build_chunks(records)

    vectors = embed_chunks(chunks, args.embed_model)
    index = build_index(vectors)

    retrieved = retrieve(
        query=args.query,
        chunks=chunks,
        index=index,
        embed_model_name=args.embed_model,
        top_k=args.top_k,
    )

    print("\nTop retrieved chunks:")
    for i, (chunk, score) in enumerate(retrieved, start=1):
        meta = chunk.metadata
        print(
            f"{i}. score={score:.4f} | chapter={meta.get('chapter', '')} | title={meta.get('title', '')}"
        )

    answer = ask_groq(args.query, retrieved, args.model)

    print("\nRAG Answer:\n")
    print(answer)


if __name__ == "__main__":
    main()
