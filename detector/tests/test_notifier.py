import asyncio
import json
import unittest

import websockets

from congyin_detector.notifier import NotificationServer


class ImmediateClient:
    def __init__(self) -> None:
        self.sent: list[str | bytes] = []

    async def send(self, payload: str | bytes) -> None:
        self.sent.append(payload)


class NeverSendingClient:
    def __init__(self) -> None:
        self.cancelled = asyncio.Event()

    async def send(self, _payload: str | bytes) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            self.cancelled.set()


class NotificationServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_binary_broadcast_times_out_only_the_slow_client(self) -> None:
        server = NotificationServer(
            "127.0.0.1",
            0,
            60,
            lambda _message: None,
            send_timeout_sec=0.01,
        )
        immediate = ImmediateClient()
        never = NeverSendingClient()
        server._clients.update((immediate, never))
        started = asyncio.get_running_loop().time()

        await asyncio.wait_for(server.broadcast_binary(b"frame"), timeout=0.5)

        self.assertLess(asyncio.get_running_loop().time() - started, 0.2)
        self.assertEqual([b"frame"], immediate.sent)
        self.assertTrue(never.cancelled.is_set())
        self.assertEqual({immediate}, server._clients)

    async def test_text_broadcast_uses_the_same_per_client_timeout(self) -> None:
        server = NotificationServer(
            "127.0.0.1",
            0,
            60,
            lambda _message: None,
            send_timeout_sec=0.01,
        )
        immediate = ImmediateClient()
        never = NeverSendingClient()
        server._clients.update((immediate, never))

        await asyncio.wait_for(
            server.broadcast({"type": "heartbeat"}),
            timeout=0.5,
        )

        self.assertEqual({"type": "heartbeat"}, json.loads(immediate.sent[0]))
        self.assertTrue(never.cancelled.is_set())
        self.assertEqual({immediate}, server._clients)

    def test_send_timeout_defaults_and_validation(self) -> None:
        default_server = NotificationServer(
            "127.0.0.1", 0, 60, lambda _message: None
        )
        self.assertEqual(1.0, default_server.send_timeout_sec)

        for invalid_timeout in (
            0,
            -1,
            float("nan"),
            float("inf"),
            float("-inf"),
        ):
            with self.subTest(send_timeout_sec=invalid_timeout):
                with self.assertRaises(ValueError):
                    NotificationServer(
                        "127.0.0.1",
                        0,
                        60,
                        lambda _message: None,
                        send_timeout_sec=invalid_timeout,
                    )

    async def test_new_client_receives_current_status(self) -> None:
        server = NotificationServer(
            "127.0.0.1",
            0,
            60,
            lambda _message: None,
            lambda: {
                "camera_ready": True,
                "camera_indexes": [0, 2],
                "state": "rest",
            },
        )

        async with server:
            port = server._server.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as client:
                raw = await asyncio.wait_for(client.recv(), timeout=1)

        message = json.loads(raw)
        self.assertEqual("heartbeat", message["type"])
        self.assertEqual("rest", message["state"])
        self.assertEqual([0, 2], message["camera_indexes"])


if __name__ == "__main__":
    unittest.main()
