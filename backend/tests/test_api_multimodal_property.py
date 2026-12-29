"""
Property-Based Tests for Multimodal API Endpoints

Tests:
- Property 13: API Response Format Consistency
- Property 14: Unsupported Format Rejection

Requirements: 10.1-10.7, 12.3
"""

import sys
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from io import BytesIO
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from backend.main import app

# ==================== Test Fixtures ====================

# Note: Database is initialized by the FastAPI app lifespan, no need for separate fixture


# ==================== Property 13: API Response Format Consistency ====================


@given(
    query=st.text(min_size=1, max_size=100),
    database_id=st.uuids().map(str),
    top_k=st.integers(min_value=1, max_value=100),
)
@settings(max_examples=100, deadline=None)
def test_multimodal_search_response_format(query: str, database_id: str, top_k: int):
    """
    Property 13: API Response Format Consistency

    For any valid multimodal search request, the response should conform to the defined schema
    with all required fields present.

    Validates: Requirements 10.4, 5.1, 5.2, 5.3
    Feature: multimodal-fusion-system, Property 13: API Response Format Consistency
    """
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/media/search/multimodal",
            data={"query": query, "database_id": database_id, "top_k": top_k},
        )

        # Response should be successful or have validation error
        assert response.status_code in [200, 400, 422]

        if response.status_code == 200:
            data = response.json()

            # Check required fields
            assert "results" in data
            assert "total" in data
            assert "query" in data

            # Check types
            assert isinstance(data["results"], list)
            assert isinstance(data["total"], int)
            assert isinstance(data["query"], str)

            # Check each result item has required fields
            for result in data["results"]:
                assert "chunk_id" in result
                assert "file_id" in result
                assert "content" in result
                assert "score" in result
                assert "modality" in result

                # Check modality is valid
                assert result["modality"] in ["text", "audio", "video", "image"]

                # Check score is a number between 0 and 1
                assert isinstance(result["score"], (int, float))
                assert 0 <= result["score"] <= 1

                # If modality is audio or video, should have temporal metadata
                if result["modality"] in ["audio", "video"]:
                    # May have start_time and end_time
                    if "start_time" in result:
                        assert isinstance(result["start_time"], (int, float))
                        assert result["start_time"] >= 0
                    if "end_time" in result:
                        assert isinstance(result["end_time"], (int, float))
                        assert result["end_time"] >= 0

                    # If both present, end_time should be >= start_time
                    if "start_time" in result and "end_time" in result:
                        assert result["end_time"] >= result["start_time"]


@given(
    file_id=st.uuids().map(str),
    start_time=st.floats(min_value=0, max_value=3600),
    end_time=st.floats(min_value=0, max_value=3600),
)
@settings(max_examples=100, deadline=None)
def test_temporal_segment_response_format(
    file_id: str, start_time: float, end_time: float
):
    """
    Property 13: API Response Format Consistency

    For any temporal segment request, the response should conform to the defined schema
    with all required fields present.

    Validates: Requirements 10.5, 6.1, 6.2, 6.3
    Feature: multimodal-fusion-system, Property 13: API Response Format Consistency
    """
    # Ensure end_time > start_time
    if end_time <= start_time:
        end_time = start_time + 1.0

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/media/segment",
            params={"file_id": file_id, "start_time": start_time, "end_time": end_time},
        )

        # Response should be successful, not found, or validation error
        assert response.status_code in [200, 400, 404, 422]

        if response.status_code == 200:
            data = response.json()

            # Check required fields
            assert "file_id" in data
            assert "modality" in data
            assert "segment_url" in data
            assert "transcript" in data
            assert "duration" in data

            # Check types
            assert isinstance(data["file_id"], str)
            assert isinstance(data["modality"], str)
            assert isinstance(data["segment_url"], str)
            assert isinstance(data["transcript"], str)
            assert isinstance(data["duration"], (int, float))

            # Check modality is valid
            assert data["modality"] in ["audio", "video"]

            # Check duration is positive
            assert data["duration"] >= 0


@given(file_id=st.uuids().map(str))
@settings(max_examples=100, deadline=None)
def test_transcript_response_format(file_id: str):
    """
    Property 13: API Response Format Consistency

    For any transcript request, the response should conform to the defined schema
    with all required fields present.

    Validates: Requirements 10.6
    Feature: multimodal-fusion-system, Property 13: API Response Format Consistency
    """
    with TestClient(app) as client:
        response = client.get(f"/api/v1/media/transcript/{file_id}")

        # Response should be successful, not found, or validation error
        assert response.status_code in [200, 400, 404, 422]

        if response.status_code == 200:
            data = response.json()

            # Check required fields
            assert "file_id" in data
            assert "modality" in data
            assert "segments" in data
            assert "total_duration" in data
            assert "language" in data

            # Check types
            assert isinstance(data["file_id"], str)
            assert isinstance(data["modality"], str)
            assert isinstance(data["segments"], list)
            assert isinstance(data["total_duration"], (int, float))
            assert isinstance(data["language"], str)

            # Check modality is valid
            assert data["modality"] in ["audio", "video"]

            # Check each segment has required fields
            for segment in data["segments"]:
                assert "segment_id" in segment
                assert "start_time" in segment
                assert "end_time" in segment
                assert "text" in segment

                # Check types
                assert isinstance(segment["segment_id"], str)
                assert isinstance(segment["start_time"], (int, float))
                assert isinstance(segment["end_time"], (int, float))
                assert isinstance(segment["text"], str)

                # Check temporal validity
                assert segment["start_time"] >= 0
                assert segment["end_time"] >= segment["start_time"]


# ==================== Property 14: Unsupported Format Rejection ====================


@given(
    filename=st.text(min_size=1, max_size=50),
    extension=st.sampled_from(
        ["exe", "bat", "sh", "dll", "so", "bin", "zip", "tar", "rar"]
    ),
)
@settings(max_examples=100, deadline=None)
def test_audio_upload_rejects_unsupported_formats(filename: str, extension: str):
    """
    Property 14: Unsupported Format Rejection

    For any file with an unsupported audio format, the upload attempt should be rejected
    with a clear error message listing supported formats.

    Validates: Requirements 10.1, 1.1, 12.3
    Feature: multimodal-fusion-system, Property 14: Unsupported Format Rejection
    """
    # Create a fake file with unsupported extension
    file_content = b"fake audio content"
    full_filename = f"{filename}.{extension}"

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/media/audio/upload",
            data={"database_id": "test-db-id"},
            files={
                "file": (
                    full_filename,
                    BytesIO(file_content),
                    "application/octet-stream",
                )
            },
        )

        # Should be rejected with validation error
        assert response.status_code in [400, 422]

        data = response.json()

        # Should have error information
        assert "message" in data or "detail" in data

        # Error message should mention unsupported format
        error_text = str(data).lower()
        assert (
            "unsupported" in error_text
            or "不支持" in error_text
            or "format" in error_text
            or "格式" in error_text
        )


@given(
    filename=st.text(min_size=1, max_size=50),
    extension=st.sampled_from(
        ["exe", "bat", "sh", "dll", "so", "bin", "zip", "tar", "rar"]
    ),
)
@settings(max_examples=100, deadline=None)
def test_video_upload_rejects_unsupported_formats(filename: str, extension: str):
    """
    Property 14: Unsupported Format Rejection

    For any file with an unsupported video format, the upload attempt should be rejected
    with a clear error message listing supported formats.

    Validates: Requirements 10.2, 2.1, 12.3
    Feature: multimodal-fusion-system, Property 14: Unsupported Format Rejection
    """
    # Create a fake file with unsupported extension
    file_content = b"fake video content"
    full_filename = f"{filename}.{extension}"

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/media/video/upload",
            data={"database_id": "test-db-id"},
            files={
                "file": (
                    full_filename,
                    BytesIO(file_content),
                    "application/octet-stream",
                )
            },
        )

        # Should be rejected with validation error
        assert response.status_code in [400, 422]

        data = response.json()

        # Should have error information
        assert "message" in data or "detail" in data

        # Error message should mention unsupported format
        error_text = str(data).lower()
        assert (
            "unsupported" in error_text
            or "不支持" in error_text
            or "format" in error_text
            or "格式" in error_text
        )


@given(
    supported_audio_format=st.sampled_from(["mp3", "wav", "m4a", "flac", "ogg", "aac"])
)
@settings(max_examples=50, deadline=None)
def test_audio_upload_accepts_supported_formats(supported_audio_format: str):
    """
    Property 14: Supported Format Acceptance (Inverse)

    For any file with a supported audio format, the upload should not be rejected
    due to format validation (may fail for other reasons like missing database).

    Validates: Requirements 10.1, 1.1
    Feature: multimodal-fusion-system, Property 14: Unsupported Format Rejection
    """
    # Create a fake file with supported extension
    file_content = b"fake audio content"
    filename = f"test_audio.{supported_audio_format}"

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/media/audio/upload",
            data={"database_id": "test-db-id"},
            files={
                "file": (filename, BytesIO(file_content), "application/octet-stream")
            },
        )

        # Should not be rejected due to format (may fail for other reasons)
        # If it fails, error should not be about unsupported format
        if response.status_code in [400, 422]:
            data = response.json()
            error_text = str(data).lower()

            # Should not mention unsupported format for supported formats
            if "unsupported" in error_text or "不支持" in error_text:
                # Make sure it's not about the audio format
                assert supported_audio_format not in error_text


@given(
    supported_video_format=st.sampled_from(["mp4", "avi", "mov", "mkv", "webm", "flv"])
)
@settings(max_examples=50, deadline=None)
@pytest.mark.asyncio
async def test_video_upload_accepts_supported_formats(supported_video_format: str):
    """
    Property 14: Supported Format Acceptance (Inverse)

    For any file with a supported video format, the upload should not be rejected
    due to format validation (may fail for other reasons like missing database).

    Validates: Requirements 10.2, 2.1
    Feature: multimodal-fusion-system, Property 14: Unsupported Format Rejection
    """
    # Create a fake file with supported extension
    file_content = b"fake video content"
    filename = f"test_video.{supported_video_format}"

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/media/video/upload",
            data={"database_id": "test-db-id"},
            files={
                "file": (filename, BytesIO(file_content), "application/octet-stream")
            },
        )

        # Should not be rejected due to format (may fail for other reasons)
        # If it fails, error should not be about unsupported format
        if response.status_code in [400, 422]:
            data = response.json()
            error_text = str(data).lower()

            # Should not mention unsupported format for supported formats
            if "unsupported" in error_text or "不支持" in error_text:
                # Make sure it's not about the video format
                assert supported_video_format not in error_text
