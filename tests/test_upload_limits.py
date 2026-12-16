import pytest
from fastapi import HTTPException

from app.api.routes import _read_upload_limited


class FakeUpload:
    def __init__(self, content: bytes):
        self.content = content
        self.offset = 0
        self.bytes_read = 0

    async def read(self, size: int) -> bytes:
        chunk = self.content[self.offset:self.offset + size]
        self.offset += len(chunk)
        self.bytes_read += len(chunk)
        return chunk


@pytest.mark.asyncio
async def test_upload_reader_accepts_file_at_limit():
    upload = FakeUpload(b"12345678")

    result = await _read_upload_limited(upload, max_bytes=8)

    assert result == b"12345678"
    assert upload.bytes_read == 8


@pytest.mark.asyncio
async def test_upload_reader_stops_after_first_byte_over_limit():
    upload = FakeUpload(b"123456789-more-data")

    with pytest.raises(HTTPException) as error:
        await _read_upload_limited(upload, max_bytes=8)

    assert error.value.status_code == 413
    assert upload.bytes_read == 9
