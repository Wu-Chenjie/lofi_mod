from __future__ import annotations

import argparse
import asyncio
import json
import time

import websockets


async def receive_type(websocket: object, expected_type: str) -> str:
    while True:
        raw = await websocket.recv()
        if isinstance(raw, bytes):
            continue
        message = json.loads(raw)
        if message.get("type") == expected_type:
            return raw


async def send(url: str, behavior: str) -> None:
    # 检测端是服务端；此工具连接 Mod 的场景改用 Mod 内置测试热键。
    # 这里连接检测端并验证控制消息/心跳，便于先排查 WS 链路。
    async with websockets.connect(url) as websocket:
        await websocket.send(json.dumps({"type": "ping", "timestamp": int(time.time())}))
        print("检测端响应:", await receive_type(websocket, "pong"))
        await websocket.send(
            json.dumps({"type": "config", "enabled": [behavior], "thresholds": {}})
        )
        print("配置响应:", await receive_type(websocket, "config_ack"))


def main() -> None:
    parser = argparse.ArgumentParser(description="测试检测端 WebSocket 控制链路（不注入提醒事件）")
    parser.add_argument("behavior", choices=["phone", "lying", "away", "sit_too_long"])
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    args = parser.parse_args()
    asyncio.run(send(args.url, args.behavior))


if __name__ == "__main__":
    main()
