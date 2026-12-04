"""Embed a query and two passages and print real token counts and cosine scores.

    python scripts/demo_similarity.py
    python scripts/demo_similarity.py "your query" "relevant passage" "unrelated passage"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from app.embedding import EmbeddingModel  # noqa: E402

DEFAULTS = (
    "How many days do I have to return an item for a refund?",
    "Refunds are allowed within thirty days of purchase when the original receipt is provided.",
    "The office cafeteria serves vegetarian lunch every Tuesday and Thursday.",
)


def main() -> None:
    query, relevant, unrelated = sys.argv[1:4] if len(sys.argv) == 4 else DEFAULTS
    model = EmbeddingModel.load()
    ident = model.identity

    q = model.embed_query(query)
    docs = model.embed_documents([relevant, unrelated])
    q_vec = q.vectors[0]
    # Vectors are unit length, so the dot product is the cosine similarity.
    scores = docs.vectors @ q_vec

    print(f"model     {ident.name} @ {ident.revision} (verified={ident.revision_verified}, source={ident.source})")
    print(f"vectors   shape={docs.vectors.shape} dtype={docs.vectors.dtype} "
          f"norms={np.round(np.linalg.norm(np.vstack([q.vectors, docs.vectors]), axis=1), 6).tolist()}")
    print()
    print(f"query     [{q.token_counts[0]:>3} tokens incl. [CLS]/[SEP] + instruction] {query}")
    print(f"relevant  [{docs.token_counts[0]:>3} tokens incl. [CLS]/[SEP]]  cosine={scores[0]:.4f}  {relevant}")
    print(f"unrelated [{docs.token_counts[1]:>3} tokens incl. [CLS]/[SEP]]  cosine={scores[1]:.4f}  {unrelated}")
    print(f"\nmargin    {scores[0] - scores[1]:.4f}")

    no_instruction = model.embed_documents([query]).vectors[0]
    print(f"\nsame query embedded WITHOUT the instruction: relevant={docs.vectors[0] @ no_instruction:.4f} "
          f"unrelated={docs.vectors[1] @ no_instruction:.4f}")


if __name__ == "__main__":
    main()
