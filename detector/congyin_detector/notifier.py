from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import websockets

from .protocol import heartbeat_message


log = logging.getLogger(__name__)
ControlHandler = Callable[[dict[str, Any]], dict[str, Any] | None]
StatusProvider = Callable[[], dict[str, Any]]


class NotificationServer:
    def __init__(
        self,
        host: str,
        port: int,
        heartbeat_sec: float,
        control_handler: ControlHandler,
        status_provider: StatusProvider | None = None,
        send_timeout_sec: float = 1.0,
    ) -> None:
        if not math.isfinite(send_timeout_sec) or send_timeout_sec <= 0:
            raise ValueError("send_timeout_sec must be finite and greater than zero")
        self.host = host
        self.port = port
        self.heartbeat_sec = heartbeat_sec
        self.control_handler = control_handler
        self.status_provider = status_provider
        self.send_timeout_sec = send_timeout_sec
        self._clients: set[Any] = set()
        self._heartbeat_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "NotificationServer":
        self._server = await websockets.serve(
            self._handle, self.host, self.port, compression=None
        )
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        log.info("WebSocket 已监听 ws://%s:%s", self.host, self.port)
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._heartbeat_task
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, websocket: Any, _path: str | None = None) -> None:
        self._clients.add(websocket)
        log.info("Mod/调试客户端已连接，当前 %s 个客户端", len(self._clients))
        try:
            if self.status_provider:
                await websocket.send(
                    json.dumps(
                        heartbeat_message(self.status_provider()),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            async for raw in websocket:
                try:
                    message = json.loads(raw)
                    if not isinstance(message, dict):
                        raise ValueError("消息必须是 JSON 对象")
                    response = self.control_handler(message)
                    if response is not None:
                        await websocket.send(json.dumps(response, ensure_ascii=False))
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    await websocket.send(
                        json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
                    )
        except websockets.ConnectionClosed:
            pass
        finally:
            self._clients.discard(websocket)
            log.info("客户端断开，当前 %s 个客户端", len(self._clients))

    async def broadcast(self, message: dict[str, Any]) -> None:
        payload = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        await self._broadcast_payload(payload)

    async def broadcast_binary(self, payload: bytes) -> None:
        await self._broadcast_payload(payload)

    async def _broadcast_payload(self, payload: str | bytes) -> None:
        if not self._clients:
            return
        clients = list(self._clients)
        results = await asyncio.gather(
            *(
                asyncio.wait_for(
                    client.send(payload),
                    timeout=self.send_timeout_sec,
                )
                for client in clients
            ),
            return_exceptions=True,
        )
        failed_clients: list[Any] = []
        for client, result in zip(clients, results, strict=True):
            if isinstance(result, BaseException):
                self._clients.discard(client)
                failed_clients.append(client)
        if failed_clients:
            await asyncio.gather(
                *(self._close_failed_client(client) for client in failed_clients)
            )

    async def _close_failed_client(self, client: Any) -> None:
        try:
            await asyncio.wait_for(
                client.close(code=1011, reason="send failed"),
                timeout=self.send_timeout_sec,
            )
        except asyncio.CancelledError:
            self._abort_client_transport(client)
            raise
        except Exception:
            self._abort_client_transport(client)

    @staticmethod
    def _abort_client_transport(client: Any) -> None:
        transport = getattr(client, "transport", None)
        abort = getattr(transport, "abort", None)
        if callable(abort):
            with suppress(Exception):
                abort()

    @property
    def has_clients(self) -> bool:
        return bool(self._clients)

    async def _heartbeat_loop(self) -> None:
        while True:
            status = self.status_provider() if self.status_provider else None
            await self.broadcast(heartbeat_message(status))
            await asyncio.sleep(self.heartbeat_sec)
