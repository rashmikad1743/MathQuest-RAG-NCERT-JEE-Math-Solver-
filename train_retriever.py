import argparse
import json
import os
import random
from typing import Any, Dict, List, Tuple

from torch.utils.data import DataLoader
from sentence_transformers import InputExample, SentenceTransformer, losses

from rag_groq import load_records


def to_text(value: Any) -> str:
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=True)
    return str(value or "").strip()


def build_pairs(records: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []

    for rec in records:
        title = to_text(rec.get("Title", ""))
        chapter = to_text(rec.get("chapter", ""))
        example = to_text(rec.get("Example", ""))
        solution = to_text(rec.get("Solution", ""))
        final_answer = to_text(rec.get("Final_answer", ""))

        if not example or not solution:
            continue

        query = (
            f"Title: {title}\n"
            f"Chapter: {chapter}\n"
            f"Question: {example}"
        ).strip()

        positive = (
            f"Solution: {solution}\n"
            f"Final Answer: {final_answer}"
        ).strip()

        pairs.append((query, positive))

    return pairs


def train_model(
    pairs: List[Tuple[str, str]],
    base_model: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    random.seed(seed)
    random.shuffle(pairs)

    train_examples = [InputExample(texts=[q, p]) for q, p in pairs]

    model = SentenceTransformer(base_model)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    warmup_steps = max(1, int(len(train_dataloader) * epochs * 0.1))

    # Use old_fit to avoid Trainer/TensorBoard integration issues in mixed local environments.
    model.old_fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": learning_rate},
        output_path=output_dir,
        show_progress_bar=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a sentence-transformers retriever on MathQuest.json for RAG"
    )
    parser.add_argument("--json", default="MathQuest.json", help="Path to dataset JSON")
    parser.add_argument(
        "--base-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Base embedding model from Hugging Face",
    )
    parser.add_argument(
        "--output-dir",
        default="models/mathquest-retriever",
        help="Directory where trained embedding model will be saved",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    records = load_records(args.json)
    pairs = build_pairs(records)

    if len(pairs) < 10:
        raise ValueError("Not enough training pairs. Need at least 10 valid question-solution pairs.")

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loaded {len(records)} records")
    print(f"Training pairs: {len(pairs)}")
    print(f"Base model: {args.base_model}")
    print(f"Output dir: {args.output_dir}")

    train_model(
        pairs=pairs,
        base_model=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )

    print("\nTraining complete.")
    print(f"Saved retriever model at: {args.output_dir}")
    print("Use this model path in Streamlit sidebar -> Embedding Model.")


if __name__ == "__main__":
    main()
