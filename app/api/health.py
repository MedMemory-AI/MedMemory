"""Readiness checks for the API and its backing services."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(tags=["System Health"])

Probe = Callable[[], Awaitable[dict[str, Any] | bool]]


async def build_health_report(
    probes: dict[str, Probe],
) -> tuple[dict[str, Any], bool]:
    """Run each probe and return the service report plus overall readiness."""
    report: dict[str, Any] = {"api": {"status": "ok"}}
    critical_ok = True

    for name in ("postgres", "qdrant", "queue"):
        probe = probes.get(name)
        try:
            value = await probe() if probe is not None else False
        except Exception:
            value = False

        if isinstance(value, dict):
            report[name] = value
            ok = value.get("status") == "ok"
        else:
            report[name] = {"status": "ok" if value else "down"}
            ok = bool(value)

        if name in ("postgres", "qdrant") and not ok:
            critical_ok = False

    report["status"] = "healthy" if critical_ok else "unhealthy"
    return report, critical_ok


@router.get("/health")
async def health_check() -> JSONResponse:
    """Report whether the API, PostgreSQL, Qdrant and background queue are reachable."""

    async def postgres_probe() -> bool:
        from app.core.db import db

        return db.is_connected()

    async def qdrant_probe() -> bool:
        from app.core.db import get_qdrant_client

        client = get_qdrant_client()
        await client.get_collections()
        return True

    async def queue_probe() -> dict[str, Any]:
        from app.services.ingestion.background import active_background_tasks

        return {"status": "ok", "active_tasks": active_background_tasks()}

    report, healthy = await build_health_report(
        {
            "postgres": postgres_probe,
            "qdrant": qdrant_probe,
            "queue": queue_probe,
        }
    )
    return JSONResponse(status_code=200 if healthy else 503, content=report)