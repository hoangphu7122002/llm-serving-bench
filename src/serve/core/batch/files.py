"""Files of the Batch API on a BlobStore: content at `files/<id>`, owner and name at `files/<id>.meta`."""

from __future__ import annotations

import json
import uuid

from serve.core.errors import NotFound
from serve.core.ports.blobs import BlobStore
from serve.core.ports.clock import Clock


class BatchFiles:
    def __init__(self, blobs: BlobStore, clock: Clock):
        self.blobs, self.clock = blobs, clock

    async def save(self, owner: str, filename: str, data: bytes) -> dict:
        file_id = f"file-{uuid.uuid4().hex[:24]}"
        meta = {"owner": owner, "filename": filename, "bytes": len(data), "created_at": self.clock.now()}
        await self.blobs.put(f"files/{file_id}", data)
        await self.blobs.put(f"files/{file_id}.meta", json.dumps(meta).encode())
        return {"id": file_id, "object": "file", "purpose": "batch", **meta}

    async def read(self, owner: str, file_id: str) -> bytes:
        """NotFound for a missing file and for another department's file: the same answer on purpose."""
        try:
            meta = json.loads(await self.blobs.get(f"files/{file_id}.meta"))
            if meta["owner"] != owner:
                raise NotFound(file_id)
            return await self.blobs.get(f"files/{file_id}")
        except KeyError:
            raise NotFound(file_id) from None
