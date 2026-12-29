"""
Integration test for multimodal file upload functionality
"""

from uuid import uuid4

import pytest


class MockStorage:
    """Mock storage for testing"""

    def __init__(self):
        self.files = {}

    async def upload_file(self, content: bytes, path: str) -> str:
        self.files[path] = content
        return path

    async def delete_file(self, path: str) -> bool:
        if path in self.files:
            del self.files[path]
            return True
        return False


class MockDB:
    """Mock database session"""

    def __init__(self):
        self.files = []
        self.committed = False

    def add(self, obj):
        self.files.append(obj)

    async def commit(self):
        self.committed = True

    async def refresh(self, obj):
        pass

    async def execute(self, stmt):
        class Result:
            def scalar_one_or_none(self):
                return None

        return Result()


@pytest.mark.asyncio
async def test_audio_file_upload_sets_correct_modality():
    """Test that audio files are uploaded with correct modality"""
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from services.file_service import FileService

    storage = MockStorage()
    db = MockDB()
    service = FileService(db, storage)

    # Upload an audio file
    audio_content = b"fake audio content"
    filename = "test_audio.mp3"
    database_id = str(uuid4())

    file_record = await service.upload_file(audio_content, filename, database_id)

    assert file_record.modality == "audio"
    assert file_record.file_type == "mp3"
    assert file_record.filename == filename
    assert db.committed


@pytest.mark.asyncio
async def test_video_file_upload_sets_correct_modality():
    """Test that video files are uploaded with correct modality"""
    from services.file_service import FileService

    storage = MockStorage()
    db = MockDB()
    service = FileService(db, storage)

    # Upload a video file
    video_content = b"fake video content"
    filename = "test_video.mp4"
    database_id = str(uuid4())

    file_record = await service.upload_file(video_content, filename, database_id)

    assert file_record.modality == "video"
    assert file_record.file_type == "mp4"
    assert file_record.filename == filename
    assert db.committed


@pytest.mark.asyncio
async def test_text_file_upload_sets_correct_modality():
    """Test that text files are uploaded with correct modality"""
    from services.file_service import FileService

    storage = MockStorage()
    db = MockDB()
    service = FileService(db, storage)

    # Upload a text file
    text_content = b"fake pdf content"
    filename = "test_document.pdf"
    database_id = str(uuid4())

    file_record = await service.upload_file(text_content, filename, database_id)

    assert file_record.modality == "text"
    assert file_record.file_type == "pdf"
    assert file_record.filename == filename
    assert db.committed


@pytest.mark.asyncio
async def test_image_file_upload_sets_correct_modality():
    """Test that image files are uploaded with correct modality"""
    from services.file_service import FileService

    storage = MockStorage()
    db = MockDB()
    service = FileService(db, storage)

    # Upload an image file
    image_content = b"fake image content"
    filename = "test_image.jpg"
    database_id = str(uuid4())

    file_record = await service.upload_file(image_content, filename, database_id)

    assert file_record.modality == "image"
    assert file_record.file_type == "jpg"
    assert file_record.filename == filename
    assert db.committed


@pytest.mark.asyncio
async def test_unsupported_audio_format_raises_error():
    """Test that unsupported audio formats are rejected"""
    from services.file_service import FileService, UnsupportedFileTypeError

    storage = MockStorage()
    db = MockDB()
    service = FileService(db, storage)

    # Try to upload unsupported audio format
    audio_content = b"fake audio content"
    filename = "test_audio.xyz"
    database_id = str(uuid4())

    with pytest.raises(UnsupportedFileTypeError):
        await service.upload_file(audio_content, filename, database_id)


@pytest.mark.asyncio
async def test_all_supported_audio_formats():
    """Test that all supported audio formats are accepted"""
    from config.settings import settings
    from services.file_service import FileService

    storage = MockStorage()
    db = MockDB()
    service = FileService(db, storage)

    audio_content = b"fake audio content"
    database_id = str(uuid4())

    for audio_format in settings.SUPPORTED_AUDIO_FORMATS:
        filename = f"test_audio.{audio_format}"

        file_record = await service.upload_file(audio_content, filename, database_id)

        assert file_record.modality == "audio"
        assert file_record.file_type == audio_format


@pytest.mark.asyncio
async def test_all_supported_video_formats():
    """Test that all supported video formats are accepted"""
    from config.settings import settings
    from services.file_service import FileService

    storage = MockStorage()
    db = MockDB()
    service = FileService(db, storage)

    video_content = b"fake video content"
    database_id = str(uuid4())

    for video_format in settings.SUPPORTED_VIDEO_FORMATS:
        filename = f"test_video.{video_format}"

        file_record = await service.upload_file(video_content, filename, database_id)

        assert file_record.modality == "video"
        assert file_record.file_type == video_format
