"""Optional websocket routes placeholder for streaming progress updates."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket


ws_router = APIRouter()


@ws_router.websocket("/ws/progress")
async def progress_ws(websocket: WebSocket) -> None:
    """Simple websocket endpoint placeholder.

    Args:
        websocket: Active websocket connection.
    """
    await websocket.accept()
    await websocket.send_json({"message": "Progress streaming placeholder"})
    await websocket.close()
