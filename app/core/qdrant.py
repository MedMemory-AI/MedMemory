import os
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv(override=False)


def _blank_to_none(value: str | None) -> str | None:
    """Treat a missing or whitespace-only env value as no API key."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse boolean environment flags safely."""
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_qdrant_endpoint() -> tuple[str | None, str, int, bool]:
    """
    Resolve Qdrant connection details from MEDMEMORY_QDRANT_URL or
    MEDMEMORY_QDRANT_HOST + MEDMEMORY_QDRANT_PORT + MEDMEMORY_QDRANT_HTTPS.

    Returns:
        (full_url_if_cloud_or_explicit, host, port, https)
    """
    raw_url = _blank_to_none(os.getenv("MEDMEMORY_QDRANT_URL"))
    raw_host = (os.getenv("MEDMEMORY_QDRANT_HOST") or "localhost").strip()
    raw_port = _blank_to_none(os.getenv("MEDMEMORY_QDRANT_PORT"))
    https_env = _blank_to_none(os.getenv("MEDMEMORY_QDRANT_HTTPS"))

    # Allow passing a full URL either in MEDMEMORY_QDRANT_URL or MEDMEMORY_QDRANT_HOST
    candidate = raw_url or raw_host
    if "://" in candidate:
        parsed = urlparse(candidate)
        scheme = (parsed.scheme or "http").lower()
        host = parsed.hostname or "localhost"
        https = _parse_bool(https_env, default=(scheme == "https"))
        port = int(raw_port) if raw_port else (parsed.port or (443 if https else 6333))
        full_url = f"{'https' if https else 'http'}://{host}:{port}"
        return full_url, host, port, https

    host = raw_host
    https = _parse_bool(https_env, default=False)
    port = int(raw_port) if raw_port else (443 if https else 6333)
    # Use full URL when TLS is enabled (e.g., Qdrant Cloud)
    full_url = f"https://{host}:{port}" if https else None
    return full_url, host, port, https


_URL, _HOST, _PORT, _HTTPS = _resolve_qdrant_endpoint()


class QdrantSettings:
    """Configuration class for resolving local or Qdrant Cloud endpoints."""

    URL: str | None = _URL
    HOST: str = _HOST
    PORT: int = _PORT
    API_KEY: str | None = _blank_to_none(os.getenv("MEDMEMORY_QDRANT_API_KEY"))
    HTTPS: bool = _HTTPS

    # Collection & vector settings (configurable per environment)
    COLLECTION_NAME: str = (
        _blank_to_none(os.getenv("MEDMEMORY_QDRANT_COLLECTION")) or "clinical_documents"
    )
    EMBEDDING_DIMENSION: int = int(
        _blank_to_none(os.getenv("MEDMEMORY_QDRANT_EMBEDDING_DIM")) or "1024"
    )

    # Ollama embedding reference
    OLLAMA_EMBED_MODEL: str = (
        _blank_to_none(os.getenv("OLLAMA_EMBED_MODEL")) or "mxbai-embed-large:latest"
    )


qdrant_settings = QdrantSettings()
