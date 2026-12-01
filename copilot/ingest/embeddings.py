"""Turn text into vectors.

The model runs locally. all-MiniLM-L6-v2 is 90MB, produces 384-dimension
vectors and needs no API key, which means uploading a document costs
nothing in model spend and works with no network. A hosted embedding API
would be marginally more accurate and would put a per-upload cost and an
outage on the critical path of the one feature that has to work offline.

The model is loaded ONCE, lazily, and kept. Loading takes about two
seconds; doing it per upload would make that the dominant cost of
ingestion, and doing it at import time would slow every management command
and every test that never embeds anything.
"""

import threading

from django.conf import settings

_model = None
_lock = threading.Lock()


def get_model():
    """Return the shared SentenceTransformer, loading it on first use.

    The lock matters: two uploads land on two pool threads at once, and
    without it both would load their own copy of the model into memory.
    """
    global _model
    if _model is None:
        with _lock:
            if _model is None:  # re-check: another thread may have won
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed document chunks, in order."""
    if not texts:
        return []
    vectors = get_model().encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        # Normalised vectors mean cosine distance is a plain dot product,
        # and that the distance threshold in settings has a stable meaning
        # rather than drifting with text length.
        normalize_embeddings=True,
    )
    return [v.tolist() for v in vectors]


def embed_query(text: str) -> list[float]:
    """Embed a user's question, for comparison against stored chunks."""
    return embed_texts([text])[0]
