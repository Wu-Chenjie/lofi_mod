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
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def send(self, _payload: str | bytes) -> None:
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.cancelled.set()


class RecordingTransport:
    def __init__(self, connection_closed: asyncio.Event) -> None:
        self.connection_closed = connection_closed
        self.abort_called = False

    def abort(self) -> None:
        self.abort_called = True
        self.connection_closed.set()


class NeverSendingWebSocket:
    def __init__(self, close_hangs: bool = False) -> None:
        self.close_hangs = close_hangs
        self.send_started = asyncio.Event()
        self.receive_started = asyncio.Event()
        self.connection_closed = asyncio.Event()
        self.close_calls: list[tuple[int, str]] = []
        self.transport = RecordingTransport(self.connection_closed)

    async def send(self, _payload: str | bytes) -> None:
        self.send_started.set()
        await asyncio.Event().wait()

    def __aiter__(self) -> "NeverSendingWebSocket":
        return self

    async def __anext__(self) -> str:
        self.receive_started.set()
        await self.connection_closed.wait()
        raise StopAsyncIteration

    async def close(self, code: int, reason: str) -> None:
        self.close_calls.append((code, reason))
        if self.close_hangs:
            await asyncio.Event().wait()
        self.connection_closed.set()


class NotificationServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_timed_out_websocket_is_closed_and_handler_exits(self) -> None:
        server = NotificationServer(
            "127.0.0.1",
            0,
            60,
            lambda _message: None,
            send_timeout_sec=0.01,
        )
        websocket = NeverSendingWebSocket()
        handler = asyncio.create_task(server._handle(websocket))
        try:
            await asyncio.wait_for(websocket.receive_started.wait(), timeout=0.2)

            await asyncio.wait_for(server.broadcast_binary(b"frame"), timeout=0.2)
            await asyncio.wait_for(handler, timeout=0.2)

            self.assertEqual([(1011, "send failed")], websocket.close_calls)
            self.assertFalse(websocket.transport.abort_called)
            self.assertFalse(server.has_clients)
        finally:
            if not handler.done():
                handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)

    async def test_stuck_close_aborts_transport_within_broadcast_deadline(
        self,
    ) -> None:
        server = NotificationServer(
            "127.0.0.1",
            0,
            60,
            lambda _message: None,
            send_timeout_sec=0.01,
        )
        websocket = NeverSendingWebSocket(close_hangs=True)
        handler = asyncio.create_task(server._handle(websocket))
        try:
            await asyncio.wait_for(websocket.receive_started.wait(), timeout=0.2)
            started = asyncio.get_running_loop().time()

            await asyncio.wait_for(server.broadcast_binary(b"frame"), timeout=0.2)
            elapsed = asyncio.get_running_loop().time() - started
            await asyncio.wait_for(handler, timeout=0.2)

            self.assertLess(elapsed, 0.1)
            self.assertEqual([(1011, "send failed")], websocket.close_calls)
            self.assertTrue(websocket.transport.abort_called)
            self.assertFalse(server.has_clients)
        finally:
            if not handler.done():
                handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)

    async def test_cancelling_broadcast_is_not_swallowed(self) -> None:
        server = NotificationServer(
            "127.0.0.1",
            0,
            60,
            lambda _message: None,
            send_timeout_sec=10,
        )
        never = NeverSendingClient()
        server._clients.add(never)
        broadcast = asyncio.create_task(server.broadcast_binary(b"frame"))
        await asyncio.wait_for(never.started.wait(), timeout=0.2)

        broadcast.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await broadcast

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
