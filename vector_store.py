"""
vector_store.py – Endee client initialisation and index management.
"""

import logging
from functools import lru_cache

from endee import Endee, Precision

from backend.config import (
    ENDEE_BASE_URL,
    ENDEE_AUTH_TOKEN,
    ENDEE_INDEX_NAME,
    EMBEDDING_DIM,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_endee_client() -> Endee:
    """Return a singleton Endee client."""
    token = ENDEE_AUTH_TOKEN or None
    client = Endee(token)
    client.set_base_url(ENDEE_BASE_URL)
    logger.info(f"Endee client connected → {ENDEE_BASE_URL}")
    return client


def ensure_index_exists(client: Endee) -> None:
    """Create the Endee index if it does not already exist."""
    try:
        existing = [idx.name for idx in client.list_indexes()]
        if ENDEE_INDEX_NAME not in existing:
            client.create_index(
                name=ENDEE_INDEX_NAME,
                dimension=EMBEDDING_DIM,
                space_type="cosine",
                precision=Precision.INT8,
            )
            logger.info(f"Created Endee index '{ENDEE_INDEX_NAME}' (dim={EMBEDDING_DIM})")
        else:
            logger.info(f"Endee index '{ENDEE_INDEX_NAME}' already exists.")
    except Exception as e:
        logger.error(f"Error ensuring index exists: {e}")
        raise
