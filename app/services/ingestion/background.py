# app/services/ingestion/background.py

import asyncio
from typing import Dict, Any

from app.core.logger import logger
from app.services.ingestion.main import execute_ingestion_pipeline

# Keep a strong reference so the event loop cannot garbage-collect the task.
_background_tasks: set[asyncio.Task] = set()


async def process_document_background(
    initial_state: Dict[str, Any],
) -> None:
    """
    Runs the complete ingestion pipeline asynchronously.
    Never propagates exceptions to FastAPI.
    """

    try:
        logger.info(
            f"[Background] Started processing: {initial_state['file'].filename}"
        )

        await execute_ingestion_pipeline(initial_state)

        logger.info(
            f"[Background] Finished processing: {initial_state['file'].filename}"
        )

    except Exception as exc:
        logger.exception(
            f"[Background] Processing failed: {exc}"
        )


def active_background_tasks() -> int:
    """Return the number of ingestion tasks currently running."""
    return len(_background_tasks)


def start_background_processing(
    initial_state: Dict[str, Any],
) -> None:
    """
    Fire-and-forget background task.
    """

    task = asyncio.create_task(
        process_document_background(initial_state)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
