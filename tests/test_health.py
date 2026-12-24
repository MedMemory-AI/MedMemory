"""Tests for the /health readiness report."""

import unittest

from app.api.health import build_health_report


async def _ok() -> bool:
    return True


async def _down() -> bool:
    return False


class HealthReportTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_services_healthy(self) -> None:
        report, healthy = await build_health_report(
            {"postgres": _ok, "qdrant": _ok, "queue": _ok}
        )

        self.assertTrue(healthy)
        self.assertEqual(report["status"], "healthy")
        self.assertEqual(report["postgres"], {"status": "ok"})
        self.assertEqual(report["qdrant"], {"status": "ok"})
        self.assertEqual(report["queue"], {"status": "ok"})

    async def test_postgres_down_is_unhealthy(self) -> None:
        report, healthy = await build_health_report(
            {"postgres": _down, "qdrant": _ok, "queue": _ok}
        )

        self.assertFalse(healthy)
        self.assertEqual(report["status"], "unhealthy")
        self.assertEqual(report["postgres"], {"status": "down"})

    async def test_qdrant_error_is_unhealthy(self) -> None:
        async def failing_probe() -> bool:
            raise RuntimeError("qdrant unavailable")

        report, healthy = await build_health_report(
            {"postgres": _ok, "qdrant": failing_probe, "queue": _ok}
        )

        self.assertFalse(healthy)
        self.assertEqual(report["qdrant"], {"status": "down"})

    async def test_queue_down_does_not_block_readiness(self) -> None:
        report, healthy = await build_health_report(
            {"postgres": _ok, "qdrant": _ok, "queue": _down}
        )

        self.assertTrue(healthy)
        self.assertEqual(report["queue"], {"status": "down"})