import asyncio
import json
import unittest

import websockets

from congyin_detector.notifier import NotificationServer


class NotificationServerTests(unittest.IsolatedAsyncioTestCase):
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
