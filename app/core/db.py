from prisma import Prisma
from qdrant_client import AsyncQdrantClient
from app.core.qdrant import qdrant_settings
from app.core.logger import logger


# Instantiate the globally shared database clients
db = Prisma(auto_register=True)
qdrant_client: AsyncQdrantClient | None = None


async def connect_db():
    """
    Evaluates connection states. If inactive, establishes connections
    to both PostgreSQL and Qdrant.
    """
    global qdrant_client

    # 1. PostgreSQL/Prisma Pool Initialization
    if not db.is_connected():
        await db.connect()
        logger.info("[Lifecycle] Connected to PostgreSQL via Prisma Client.")

    # 2. Qdrant Connection Pool Initialization
    if qdrant_client is None:
        client_kwargs: dict[str, object] = {
            "api_key": qdrant_settings.API_KEY,
            "timeout": 10.0,
            "check_compatibility": False,
        }

        if qdrant_settings.URL:
            client_kwargs["url"] = qdrant_settings.URL
            target_label = qdrant_settings.URL
        else:
            client_kwargs["host"] = qdrant_settings.HOST
            client_kwargs["port"] = qdrant_settings.PORT
            client_kwargs["https"] = qdrant_settings.HTTPS
            target_label = f"{qdrant_settings.HOST}:{qdrant_settings.PORT}"

        qdrant_client = AsyncQdrantClient(**client_kwargs)
        logger.info(f"[Lifecycle] AsyncQdrantClient connected successfully to {target_label}")

        # Self-healing index orchestration check
        await init_qdrant_collections()


async def disconnect_db():
    """Tears down all shared container socket links gracefully on process kill."""
    global qdrant_client
    if db.is_connected():
        await db.disconnect()
        logger.info("[Lifecycle] PostgreSQL disconnected cleanly.")

    if qdrant_client is not None:
        await qdrant_client.close()
        qdrant_client = None
        logger.info("[Lifecycle] Qdrant Async Connection Pool closed cleanly.")


async def init_qdrant_collections():
    """Creates collection if missing, setting up Cosine metric indexes."""
    from qdrant_client.http.models import Distance, PayloadSchemaType, VectorParams
    global qdrant_client

    try:
        exists = await qdrant_client.collection_exists(qdrant_settings.COLLECTION_NAME)
        if not exists:
            logger.info(f"[Qdrant Init] Creating collection '{qdrant_settings.COLLECTION_NAME}'...")
            await qdrant_client.create_collection(
                collection_name=qdrant_settings.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=qdrant_settings.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE,
                ),
            )
            await qdrant_client.create_payload_index(
                collection_name=qdrant_settings.COLLECTION_NAME,
                field_name="patient_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            logger.info(f"[Qdrant Init] Collection '{qdrant_settings.COLLECTION_NAME}' initialized successfully.")
    except Exception:
        logger.exception(
            "[Qdrant Init] Failed while initializing collection."
        )
        raise


def get_qdrant_client() -> AsyncQdrantClient:
    """Returns the globally active and initialized Qdrant client."""
    global qdrant_client
    if qdrant_client is None:
        raise RuntimeError("Qdrant database client context uninitialized. Call connect_db() first.")
    return qdrant_client
