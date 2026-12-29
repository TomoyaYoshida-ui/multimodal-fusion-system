# Multimodal Fusion System - API Documentation

## Overview

This document provides comprehensive API documentation for the Multimodal Fusion System, which extends the RAG platform to support audio and video content processing, storage, and retrieval.

## Base URL

```
http://localhost:8000/api/v1
```

## Authentication

All API endpoints require authentication. Include the authentication token in the request headers:

```
Authorization: Bearer <your_token>
```

---

## Audio Endpoints

### Upload Audio File

Upload an audio file for processing and indexing.

**Endpoint:** `POST /audio/upload`

**Content-Type:** `multipart/form-data`

**Request Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| file | File | Yes | Audio file (MP3, WAV, M4A, FLAC, OGG, AAC) |
| database_id | string | Yes | Target database ID for indexing |
| metadata | JSON | No | Additional metadata (optional) |

**Supported Audio Formats:**
- MP3 (audio/mpeg)
- WAV (audio/wav)
- M4A (audio/mp4)
- FLAC (audio/flac)
- OGG (audio/ogg)
- AAC (audio/aac)

**Size Limits:**
- Maximum file size: 500 MB
- Maximum duration: 2 hours

**Example Request (curl):**

```bash
curl -X POST "http://localhost:8000/api/v1/audio/upload" \
  -H "Authorization: Bearer <your_token>" \
  -F "file=@interview.mp3" \
  -F "database_id=db-uuid-123" \
  -F 'metadata={"title":"Interview with Expert","date":"2025-01-27"}'
```

**Example Request (Python):**

```python
import requests

url = "http://localhost:8000/api/v1/audio/upload"
headers = {"Authorization": "Bearer <your_token>"}

files = {
    "file": open("interview.mp3", "rb")
}
data = {
    "database_id": "db-uuid-123",
    "metadata": '{"title":"Interview with Expert"}'
}

response = requests.post(url, headers=headers, files=files, data=data)
print(response.json())
```

**Success Response (200 OK):**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "interview.mp3",
  "file_type": "audio",
  "modality": "audio",
  "status": "pending",
  "task_id": "task-uuid-456",
  "created_at": "2025-01-27T10:30:00Z",
  "metadata": {
    "duration": 1800.5,
    "format": "mp3",
    "sample_rate": 44100,
    "bit_rate": 128000
  }
}
```

**Error Responses:**

| Status Code | Error Code | Description |
|-------------|------------|-------------|
| 400 | INVALID_FORMAT | Unsupported audio format |
| 400 | FILE_TOO_LARGE | File exceeds size limit |
| 400 | DURATION_TOO_LONG | Audio duration exceeds limit |
| 413 | PAYLOAD_TOO_LARGE | Request body too large |
| 500 | UPLOAD_FAILED | Internal server error during upload |

**Example Error Response:**

```json
{
  "error": {
    "code": "INVALID_FORMAT",
    "message": "Unsupported audio format. Supported formats: MP3, WAV, M4A, FLAC, OGG, AAC",
    "details": {
      "provided_format": "wma",
      "supported_formats": ["mp3", "wav", "m4a", "flac", "ogg", "aac"]
    },
    "timestamp": "2025-01-27T10:30:00Z"
  }
}
```

---

## Video Endpoints

### Upload Video File

Upload a video file for processing and indexing.

**Endpoint:** `POST /video/upload`

**Content-Type:** `multipart/form-data`

**Request Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| file | File | Yes | Video file (MP4, AVI, MOV, MKV, WEBM, FLV) |
| database_id | string | Yes | Target database ID for indexing |
| frame_interval | float | No | Frame extraction interval in seconds (default: 1.0) |
| metadata | JSON | No | Additional metadata (optional) |

**Supported Video Formats:**
- MP4 (video/mp4)
- AVI (video/x-msvideo)
- MOV (video/quicktime)
- MKV (video/x-matroska)
- WEBM (video/webm)
- FLV (video/x-flv)

**Size Limits:**
- Maximum file size: 2 GB
- Maximum duration: 1 hour

**Frame Interval Guidelines:**
- **High detail (0.5s)**: For content with rapid changes, detailed analysis
- **Standard (1.0s)**: Default, good balance of detail and processing time
- **Low detail (2.0s)**: For static content, faster processing

**Example Request (curl):**

```bash
curl -X POST "http://localhost:8000/api/v1/video/upload" \
  -H "Authorization: Bearer <your_token>" \
  -F "file=@lecture.mp4" \
  -F "database_id=db-uuid-123" \
  -F "frame_interval=1.0" \
  -F 'metadata={"title":"Machine Learning Lecture","speaker":"Dr. Smith"}'
```

**Example Request (Python):**

```python
import requests

url = "http://localhost:8000/api/v1/video/upload"
headers = {"Authorization": "Bearer <your_token>"}

files = {
    "file": open("lecture.mp4", "rb")
}
data = {
    "database_id": "db-uuid-123",
    "frame_interval": 1.0,
    "metadata": '{"title":"Machine Learning Lecture"}'
}

response = requests.post(url, headers=headers, files=files, data=data)
print(response.json())
```

**Success Response (200 OK):**

```json
{
  "file_id": "660e8400-e29b-41d4-a716-446655440001",
  "filename": "lecture.mp4",
  "file_type": "video",
  "modality": "video",
  "status": "pending",
  "task_id": "task-uuid-789",
  "created_at": "2025-01-27T10:35:00Z",
  "metadata": {
    "duration": 3600.0,
    "resolution": "1920x1080",
    "frame_rate": 30.0,
    "codec": "h264",
    "has_audio": true,
    "frame_interval": 1.0
  }
}
```

**Error Responses:**

| Status Code | Error Code | Description |
|-------------|------------|-------------|
| 400 | INVALID_FORMAT | Unsupported video format |
| 400 | FILE_TOO_LARGE | File exceeds size limit |
| 400 | DURATION_TOO_LONG | Video duration exceeds limit |
| 400 | INVALID_FRAME_INTERVAL | Frame interval out of valid range |
| 413 | PAYLOAD_TOO_LARGE | Request body too large |
| 500 | UPLOAD_FAILED | Internal server error during upload |

---

## Media Processing Status

### Get Processing Status

Check the processing status of an uploaded media file.

**Endpoint:** `GET /media/status/{file_id}`

**Path Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| file_id | string | Yes | UUID of the uploaded file |

**Example Request (curl):**

```bash
curl -X GET "http://localhost:8000/api/v1/media/status/550e8400-e29b-41d4-a716-446655440000" \
  -H "Authorization: Bearer <your_token>"
```

**Success Response (200 OK) - Processing:**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "progress": 0.65,
  "stage": "transcription",
  "stages_completed": ["downloading", "metadata_extraction"],
  "current_stage": "transcription",
  "estimated_completion": "2025-01-27T10:40:00Z",
  "started_at": "2025-01-27T10:30:00Z",
  "error": null
}
```

**Success Response (200 OK) - Completed:**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "progress": 1.0,
  "stage": "completed",
  "stages_completed": [
    "downloading",
    "metadata_extraction",
    "transcription",
    "embedding",
    "storage"
  ],
  "completed_at": "2025-01-27T10:38:00Z",
  "started_at": "2025-01-27T10:30:00Z",
  "processing_time": 480.5,
  "error": null,
  "results": {
    "segments_created": 120,
    "embeddings_stored": 120,
    "total_duration": 1800.5
  }
}
```

**Success Response (200 OK) - Failed:**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "failed",
  "progress": 0.35,
  "stage": "transcription",
  "error": {
    "code": "ASR_API_TIMEOUT",
    "message": "ASR API request timed out after 60 seconds",
    "details": {
      "api_provider": "qwen",
      "retry_count": 3,
      "last_error": "Connection timeout"
    }
  },
  "failed_at": "2025-01-27T10:35:00Z",
  "started_at": "2025-01-27T10:30:00Z"
}
```

**Processing Stages:**

1. **downloading**: Downloading file from storage
2. **metadata_extraction**: Extracting file metadata
3. **transcription**: Transcribing audio (audio/video)
4. **frame_extraction**: Extracting video frames (video only)
5. **vision_processing**: Processing frames with vision model (video only)
6. **embedding**: Generating embeddings
7. **storage**: Storing embeddings in vector database
8. **completed**: Processing complete

**Error Responses:**

| Status Code | Error Code | Description |
|-------------|------------|-------------|
| 404 | FILE_NOT_FOUND | File ID not found |
| 500 | STATUS_CHECK_FAILED | Error retrieving status |

---

## Search Endpoints

### Cross-Modal Search

Search across all content types (text, audio, video) using natural language queries.

**Endpoint:** `POST /search/multimodal`

**Content-Type:** `application/json`

**Request Body:**

```json
{
  "query": "explain the concept of neural networks",
  "database_id": "db-uuid-123",
  "modalities": ["text", "audio", "video"],
  "top_k": 10,
  "include_timestamps": true,
  "filters": {
    "date_range": {
      "start": "2025-01-01",
      "end": "2025-01-31"
    }
  }
}
```

**Request Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| query | string | Yes | Natural language search query |
| database_id | string | Yes | Database ID to search in |
| modalities | array | No | Filter by modality types (default: all) |
| top_k | integer | No | Number of results to return (default: 10, max: 100) |
| include_timestamps | boolean | No | Include temporal information (default: true) |
| filters | object | No | Additional filters (date range, etc.) |

**Example Request (curl):**

```bash
curl -X POST "http://localhost:8000/api/v1/search/multimodal" \
  -H "Authorization: Bearer <your_token>" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "explain the concept of neural networks",
    "database_id": "db-uuid-123",
    "modalities": ["audio", "video"],
    "top_k": 10
  }'
```

**Success Response (200 OK):**

```json
{
  "results": [
    {
      "chunk_id": "chunk-uuid-001",
      "file_id": "video-uuid-001",
      "modality": "video",
      "content": "Neural networks are computational models inspired by biological neural networks...",
      "score": 0.92,
      "start_time": 125.5,
      "end_time": 138.2,
      "frame_index": 3762,
      "thumbnail_url": "https://storage.example.com/thumbnails/video-uuid-001_frame_3762.jpg",
      "metadata": {
        "filename": "lecture.mp4",
        "title": "Machine Learning Lecture",
        "created_at": "2025-01-27T10:00:00Z"
      }
    },
    {
      "chunk_id": "chunk-uuid-002",
      "file_id": "audio-uuid-001",
      "modality": "audio",
      "content": "In this lecture, we discuss the fundamentals of neural networks...",
      "score": 0.88,
      "start_time": 45.0,
      "end_time": 52.3,
      "speaker_id": "speaker_01",
      "metadata": {
        "filename": "interview.mp3",
        "title": "Interview with Expert",
        "created_at": "2025-01-26T15:00:00Z"
      }
    },
    {
      "chunk_id": "chunk-uuid-003",
      "file_id": "text-uuid-001",
      "modality": "text",
      "content": "Neural networks consist of layers of interconnected nodes...",
      "score": 0.85,
      "metadata": {
        "filename": "ml_textbook.pdf",
        "page": 42,
        "created_at": "2025-01-25T12:00:00Z"
      }
    }
  ],
  "total": 25,
  "query": "explain the concept of neural networks",
  "modalities_searched": ["text", "audio", "video"],
  "search_time_ms": 245
}
```

**Error Responses:**

| Status Code | Error Code | Description |
|-------------|------------|-------------|
| 400 | INVALID_QUERY | Query is empty or invalid |
| 400 | INVALID_MODALITY | Invalid modality type specified |
| 404 | DATABASE_NOT_FOUND | Database ID not found |
| 500 | SEARCH_FAILED | Internal search error |

---

## Temporal Segment Endpoints

### Retrieve Temporal Segment

Retrieve a specific temporal segment from an audio or video file.

**Endpoint:** `GET /media/segment`

**Query Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| file_id | string | Yes | UUID of the media file |
| start_time | float | Yes | Segment start time in seconds |
| end_time | float | Yes | Segment end time in seconds |

**Example Request (curl):**

```bash
curl -X GET "http://localhost:8000/api/v1/media/segment?file_id=550e8400-e29b-41d4-a716-446655440000&start_time=45.0&end_time=52.3" \
  -H "Authorization: Bearer <your_token>"
```

**Success Response (200 OK) - Audio:**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "modality": "audio",
  "segment_url": "https://storage.example.com/audio/550e8400-e29b-41d4-a716-446655440000?start=45.0&end=52.3",
  "transcript": "In this lecture, we discuss the fundamentals of neural networks and their applications in modern AI systems.",
  "duration": 7.3,
  "metadata": {
    "speaker_id": "speaker_01",
    "confidence": 0.95,
    "language": "en-US"
  }
}
```

**Success Response (200 OK) - Video:**

```json
{
  "file_id": "660e8400-e29b-41d4-a716-446655440001",
  "modality": "video",
  "segment_url": "https://storage.example.com/video/660e8400-e29b-41d4-a716-446655440001?start=125.5&end=138.2",
  "transcript": "Neural networks are computational models inspired by biological neural networks...",
  "description": "Lecturer pointing at a diagram of a neural network on the whiteboard",
  "duration": 12.7,
  "thumbnail_url": "https://storage.example.com/thumbnails/660e8400-e29b-41d4-a716-446655440001_frame_3762.jpg",
  "metadata": {
    "frame_indices": [3762, 3763, 3764, 3765],
    "speaker_id": "speaker_01",
    "confidence": 0.92
  }
}
```

**Temporal Segment Playback:**

The `segment_url` includes timestamp parameters that most media players support:
- HTML5 video/audio: `<video src="url#t=45.0,52.3">`
- Direct playback: Most players will start at `start_time` and stop at `end_time`

**Error Responses:**

| Status Code | Error Code | Description |
|-------------|------------|-------------|
| 400 | INVALID_TIME_RANGE | start_time >= end_time or negative values |
| 404 | FILE_NOT_FOUND | File ID not found |
| 404 | SEGMENT_NOT_FOUND | No segment found in specified time range |
| 500 | RETRIEVAL_FAILED | Error retrieving segment |

---

## Transcript Endpoints

### Get Full Transcript

Retrieve the complete transcript for an audio or video file.

**Endpoint:** `GET /media/transcript/{file_id}`

**Path Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| file_id | string | Yes | UUID of the media file |

**Query Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| format | string | No | Response format: "json" or "srt" (default: "json") |
| include_timestamps | boolean | No | Include timestamps (default: true) |

**Example Request (curl):**

```bash
curl -X GET "http://localhost:8000/api/v1/media/transcript/550e8400-e29b-41d4-a716-446655440000" \
  -H "Authorization: Bearer <your_token>"
```

**Success Response (200 OK) - JSON Format:**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "modality": "audio",
  "segments": [
    {
      "segment_id": "seg-uuid-001",
      "start_time": 0.0,
      "end_time": 5.2,
      "text": "Welcome to this lecture on machine learning.",
      "speaker_id": "speaker_01",
      "confidence": 0.95
    },
    {
      "segment_id": "seg-uuid-002",
      "start_time": 5.2,
      "end_time": 12.8,
      "text": "Today we will discuss neural networks and deep learning.",
      "speaker_id": "speaker_01",
      "confidence": 0.93
    },
    {
      "segment_id": "seg-uuid-003",
      "start_time": 12.8,
      "end_time": 18.5,
      "text": "Let's start with the basics of how neural networks work.",
      "speaker_id": "speaker_01",
      "confidence": 0.96
    }
  ],
  "total_segments": 120,
  "total_duration": 1800.5,
  "language": "en-US",
  "speakers": [
    {
      "speaker_id": "speaker_01",
      "segment_count": 120,
      "total_duration": 1800.5
    }
  ]
}
```

**Success Response (200 OK) - SRT Format:**

```
1
00:00:00,000 --> 00:00:05,200
Welcome to this lecture on machine learning.

2
00:00:05,200 --> 00:00:12,800
Today we will discuss neural networks and deep learning.

3
00:00:12,800 --> 00:00:18,500
Let's start with the basics of how neural networks work.
```

**Error Responses:**

| Status Code | Error Code | Description |
|-------------|------------|-------------|
| 404 | FILE_NOT_FOUND | File ID not found |
| 404 | TRANSCRIPT_NOT_FOUND | No transcript available for this file |
| 400 | INVALID_FORMAT | Invalid format parameter |
| 500 | RETRIEVAL_FAILED | Error retrieving transcript |

---

## Error Codes Reference

### Common Error Codes

| Error Code | HTTP Status | Description | Resolution |
|------------|-------------|-------------|------------|
| INVALID_FORMAT | 400 | Unsupported file format | Use supported formats (see format lists) |
| FILE_TOO_LARGE | 400 | File exceeds size limit | Reduce file size or split into smaller files |
| DURATION_TOO_LONG | 400 | Media duration exceeds limit | Trim media to acceptable duration |
| INVALID_TIME_RANGE | 400 | Invalid temporal range | Ensure start_time < end_time |
| FILE_NOT_FOUND | 404 | File ID not found | Verify file_id is correct |
| DATABASE_NOT_FOUND | 404 | Database ID not found | Verify database_id exists |
| UPLOAD_FAILED | 500 | Upload error | Retry upload or contact support |
| PROCESSING_FAILED | 500 | Processing error | Check processing status for details |
| ASR_API_TIMEOUT | 500 | ASR API timeout | Retry or check API service status |
| VISION_API_TIMEOUT | 500 | Vision API timeout | Retry or check API service status |

### Processing Error Codes

| Error Code | Description | Resolution |
|------------|-------------|------------|
| DOWNLOAD_FAILED | Failed to download file from storage | Check storage connectivity |
| METADATA_EXTRACTION_FAILED | Failed to extract file metadata | Verify file is not corrupted |
| TRANSCRIPTION_FAILED | ASR transcription failed | Check audio quality and API status |
| FRAME_EXTRACTION_FAILED | Video frame extraction failed | Verify video codec is supported |
| VISION_PROCESSING_FAILED | Vision model processing failed | Check API status and frame quality |
| EMBEDDING_FAILED | Embedding generation failed | Check embedding service status |
| STORAGE_FAILED | Failed to store embeddings | Check vector database connectivity |

---

## Rate Limits

| Endpoint | Rate Limit | Window |
|----------|------------|--------|
| /audio/upload | 10 requests | per minute |
| /video/upload | 5 requests | per minute |
| /search/multimodal | 60 requests | per minute |
| /media/status | 120 requests | per minute |
| /media/segment | 60 requests | per minute |
| /media/transcript | 30 requests | per minute |

**Rate Limit Headers:**

```
X-RateLimit-Limit: 10
X-RateLimit-Remaining: 7
X-RateLimit-Reset: 1706356800
```

**Rate Limit Exceeded Response (429):**

```json
{
  "error": {
    "code": "RATE_LIMIT_EXCEEDED",
    "message": "Rate limit exceeded. Please try again later.",
    "details": {
      "limit": 10,
      "window": "1 minute",
      "reset_at": "2025-01-27T10:31:00Z"
    }
  }
}
```

---

## Best Practices

### File Upload

1. **Check file format** before uploading to avoid errors
2. **Use appropriate frame intervals** for videos:
   - 0.5s for detailed content
   - 1.0s for standard content
   - 2.0s for static content
3. **Include meaningful metadata** to improve searchability
4. **Monitor processing status** after upload
5. **Handle upload errors** gracefully with retry logic

### Search

1. **Use specific queries** for better results
2. **Filter by modality** when you know the content type
3. **Adjust top_k** based on your needs (higher = more results but slower)
4. **Cache search results** when appropriate
5. **Use temporal segments** to provide precise playback links

### Error Handling

1. **Implement exponential backoff** for retries
2. **Log error details** for debugging
3. **Provide user-friendly error messages**
4. **Monitor API status** and handle timeouts gracefully
5. **Validate inputs** before making API calls

---

## Support

For additional support or questions:
- Check the [Deployment Guide](DEPLOYMENT_GUIDE.md)
- Check the [User Guide](USER_GUIDE.md)
- Review error codes and resolutions above
- Contact technical support with error details and file_id

---

## Changelog

### Version 1.0.0 (2025-01-27)
- Initial release of multimodal fusion system
- Audio upload and processing
- Video upload and processing
- Cross-modal search
- Temporal segment retrieval
- Transcript retrieval
