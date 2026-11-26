"""Frames -> bytes of an SSE response."""

from __future__ import annotations

import json

from serve.core.gateway.frames import Data, Failed, Frame, Status


class SseWriter:
    @staticmethod
    def render(frame: Frame) -> bytes:
        if isinstance(frame, Data):
            return frame.chunk
        if isinstance(frame, Status):
            return f"event: status\ndata: {json.dumps({'status': frame.name})}\n\n".encode()
        if isinstance(frame, Failed):
            body = {"error": {"message": frame.reason}, "choices": [{"finish_reason": "error"}]}
            return f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n".encode()
        raise TypeError(frame)
