# 多模态融合系统 - API 文档

## 概述

本文档提供多模态融合系统的完整 API 文档，该系统扩展了 RAG 平台以支持音频和视频内容的处理、存储和检索。

## 基础 URL

```
http://localhost:8000/api/v1
```

## 身份验证

所有 API 端点都需要身份验证。在请求头中包含身份验证令牌：

```
Authorization: Bearer <your_token>
```

---

## 音频端点

### 上传音频文件

上传音频文件进行处理和索引。

**端点：** `POST /audio/upload`

**Content-Type：** `multipart/form-data`

**请求参数：**

| 参数 | 类型 | 必需 | 描述 |
|------|------|------|------|
| file | File | 是 | 音频文件（MP3、WAV、M4A、FLAC、OGG、AAC）|
| database_id | string | 是 | 用于索引的目标数据库 ID |
| metadata | JSON | 否 | 附加元数据（可选）|

**支持的音频格式：**
- MP3 (audio/mpeg)
- WAV (audio/wav)
- M4A (audio/mp4)
- FLAC (audio/flac)
- OGG (audio/ogg)
- AAC (audio/aac)

**大小限制：**
- 最大文件大小：500 MB
- 最大时长：2 小时

**示例请求（curl）：**

```bash
curl -X POST "http://localhost:8000/api/v1/audio/upload" \
  -H "Authorization: Bearer <your_token>" \
  -F "file=@interview.mp3" \
  -F "database_id=db-uuid-123" \
  -F 'metadata={"title":"专家访谈","date":"2025-01-27"}'
```

**示例请求（Python）：**

```python
import requests

url = "http://localhost:8000/api/v1/audio/upload"
headers = {"Authorization": "Bearer <your_token>"}

files = {
    "file": open("interview.mp3", "rb")
}
data = {
    "database_id": "db-uuid-123",
    "metadata": '{"title":"专家访谈"}'
}

response = requests.post(url, headers=headers, files=files, data=data)
print(response.json())
```

**成功响应（200 OK）：**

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

**错误响应：**

| 状态码 | 错误代码 | 描述 |
|--------|----------|------|
| 400 | INVALID_FORMAT | 不支持的音频格式 |
| 400 | FILE_TOO_LARGE | 文件超过大小限制 |
| 400 | DURATION_TOO_LONG | 音频时长超过限制 |
| 413 | PAYLOAD_TOO_LARGE | 请求体过大 |
| 500 | UPLOAD_FAILED | 上传时内部服务器错误 |

**示例错误响应：**

```json
{
  "error": {
    "code": "INVALID_FORMAT",
    "message": "不支持的音频格式。支持的格式：MP3、WAV、M4A、FLAC、OGG、AAC",
    "details": {
      "provided_format": "wma",
      "supported_formats": ["mp3", "wav", "m4a", "flac", "ogg", "aac"]
    },
    "timestamp": "2025-01-27T10:30:00Z"
  }
}
```

---

## 视频端点

### 上传视频文件

上传视频文件进行处理和索引。

**端点：** `POST /video/upload`

**Content-Type：** `multipart/form-data`

**请求参数：**

| 参数 | 类型 | 必需 | 描述 |
|------|------|------|------|
| file | File | 是 | 视频文件（MP4、AVI、MOV、MKV、WEBM、FLV）|
| database_id | string | 是 | 用于索引的目标数据库 ID |
| frame_interval | float | 否 | 帧提取间隔（秒），默认：1.0 |
| metadata | JSON | 否 | 附加元数据（可选）|

**支持的视频格式：**
- MP4 (video/mp4)
- AVI (video/x-msvideo)
- MOV (video/quicktime)
- MKV (video/x-matroska)
- WEBM (video/webm)
- FLV (video/x-flv)

**大小限制：**
- 最大文件大小：2 GB
- 最大时长：1 小时

**帧间隔指南：**
- **高细节（0.5秒）**：用于快速变化的内容，详细分析
- **标准（1.0秒）**：默认值，细节和处理时间的良好平衡
- **低细节（2.0秒）**：用于静态内容，处理更快

**示例请求（curl）：**

```bash
curl -X POST "http://localhost:8000/api/v1/video/upload" \
  -H "Authorization: Bearer <your_token>" \
  -F "file=@lecture.mp4" \
  -F "database_id=db-uuid-123" \
  -F "frame_interval=1.0" \
  -F 'metadata={"title":"机器学习讲座","speaker":"张教授"}'
```

**成功响应（200 OK）：**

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

---

## 媒体处理状态

### 获取处理状态

检查已上传媒体文件的处理状态。

**端点：** `GET /media/status/{file_id}`

**路径参数：**

| 参数 | 类型 | 必需 | 描述 |
|------|------|------|------|
| file_id | string | 是 | 已上传文件的 UUID |

**示例请求（curl）：**

```bash
curl -X GET "http://localhost:8000/api/v1/media/status/550e8400-e29b-41d4-a716-446655440000" \
  -H "Authorization: Bearer <your_token>"
```

**成功响应（200 OK）- 处理中：**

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

**处理阶段：**

1. **downloading**：从存储下载文件
2. **metadata_extraction**：提取文件元数据
3. **transcription**：转录音频（音频/视频）
4. **frame_extraction**：提取视频帧（仅视频）
5. **vision_processing**：使用视觉模型处理帧（仅视频）
6. **embedding**：生成嵌入向量
7. **storage**：在向量数据库中存储嵌入
8. **completed**：处理完成

---

## 搜索端点

### 跨模态搜索

使用自然语言查询搜索所有内容类型（文本、音频、视频）。

**端点：** `POST /search/multimodal`

**Content-Type：** `application/json`

**请求体：**

```json
{
  "query": "解释神经网络的概念",
  "database_id": "db-uuid-123",
  "modalities": ["text", "audio", "video"],
  "top_k": 10,
  "include_timestamps": true
}
```

**请求参数：**

| 参数 | 类型 | 必需 | 描述 |
|------|------|------|------|
| query | string | 是 | 自然语言搜索查询 |
| database_id | string | 是 | 要搜索的数据库 ID |
| modalities | array | 否 | 按模态类型过滤（默认：全部）|
| top_k | integer | 否 | 返回结果数量（默认：10，最大：100）|
| include_timestamps | boolean | 否 | 包含时间信息（默认：true）|

**示例请求（curl）：**

```bash
curl -X POST "http://localhost:8000/api/v1/search/multimodal" \
  -H "Authorization: Bearer <your_token>" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "解释神经网络的概念",
    "database_id": "db-uuid-123",
    "modalities": ["audio", "video"],
    "top_k": 10
  }'
```

**成功响应（200 OK）：**

```json
{
  "results": [
    {
      "chunk_id": "chunk-uuid-001",
      "file_id": "video-uuid-001",
      "modality": "video",
      "content": "神经网络是受生物神经网络启发的计算模型...",
      "score": 0.92,
      "start_time": 125.5,
      "end_time": 138.2,
      "frame_index": 3762,
      "thumbnail_url": "https://storage.example.com/thumbnails/video-uuid-001_frame_3762.jpg",
      "metadata": {
        "filename": "lecture.mp4",
        "title": "机器学习讲座",
        "created_at": "2025-01-27T10:00:00Z"
      }
    },
    {
      "chunk_id": "chunk-uuid-002",
      "file_id": "audio-uuid-001",
      "modality": "audio",
      "content": "在本讲座中，我们讨论神经网络的基础知识...",
      "score": 0.88,
      "start_time": 45.0,
      "end_time": 52.3,
      "speaker_id": "speaker_01",
      "metadata": {
        "filename": "interview.mp3",
        "title": "专家访谈",
        "created_at": "2025-01-26T15:00:00Z"
      }
    }
  ],
  "total": 25,
  "query": "解释神经网络的概念",
  "modalities_searched": ["text", "audio", "video"],
  "search_time_ms": 245
}
```

---

## 时间段端点

### 检索时间段

从音频或视频文件中检索特定时间段。

**端点：** `GET /media/segment`

**查询参数：**

| 参数 | 类型 | 必需 | 描述 |
|------|------|------|------|
| file_id | string | 是 | 媒体文件的 UUID |
| start_time | float | 是 | 段开始时间（秒）|
| end_time | float | 是 | 段结束时间（秒）|

**示例请求（curl）：**

```bash
curl -X GET "http://localhost:8000/api/v1/media/segment?file_id=550e8400-e29b-41d4-a716-446655440000&start_time=45.0&end_time=52.3" \
  -H "Authorization: Bearer <your_token>"
```

**成功响应（200 OK）- 音频：**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "modality": "audio",
  "segment_url": "https://storage.example.com/audio/550e8400-e29b-41d4-a716-446655440000?start=45.0&end=52.3",
  "transcript": "在本讲座中，我们讨论神经网络的基础知识及其在现代人工智能系统中的应用。",
  "duration": 7.3,
  "metadata": {
    "speaker_id": "speaker_01",
    "confidence": 0.95,
    "language": "zh-CN"
  }
}
```

---

## 转录端点

### 获取完整转录

检索音频或视频文件的完整转录。

**端点：** `GET /media/transcript/{file_id}`

**路径参数：**

| 参数 | 类型 | 必需 | 描述 |
|------|------|------|------|
| file_id | string | 是 | 媒体文件的 UUID |

**查询参数：**

| 参数 | 类型 | 必需 | 描述 |
|------|------|------|------|
| format | string | 否 | 响应格式："json" 或 "srt"（默认："json"）|

**示例请求（curl）：**

```bash
curl -X GET "http://localhost:8000/api/v1/media/transcript/550e8400-e29b-41d4-a716-446655440000" \
  -H "Authorization: Bearer <your_token>"
```

**成功响应（200 OK）- JSON 格式：**

```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "modality": "audio",
  "segments": [
    {
      "segment_id": "seg-uuid-001",
      "start_time": 0.0,
      "end_time": 5.2,
      "text": "欢迎来到这个关于机器学习的讲座。",
      "speaker_id": "speaker_01",
      "confidence": 0.95
    },
    {
      "segment_id": "seg-uuid-002",
      "start_time": 5.2,
      "end_time": 12.8,
      "text": "今天我们将讨论神经网络和深度学习。",
      "speaker_id": "speaker_01",
      "confidence": 0.93
    }
  ],
  "total_segments": 120,
  "total_duration": 1800.5,
  "language": "zh-CN",
  "speakers": [
    {
      "speaker_id": "speaker_01",
      "segment_count": 120,
      "total_duration": 1800.5
    }
  ]
}
```

---

## 错误代码参考

### 常见错误代码

| 错误代码 | HTTP 状态 | 描述 | 解决方案 |
|----------|-----------|------|----------|
| INVALID_FORMAT | 400 | 不支持的文件格式 | 使用支持的格式（见格式列表）|
| FILE_TOO_LARGE | 400 | 文件超过大小限制 | 减小文件大小或分割成较小的文件 |
| DURATION_TOO_LONG | 400 | 媒体时长超过限制 | 将媒体修剪到可接受的时长 |
| INVALID_TIME_RANGE | 400 | 无效的时间范围 | 确保 start_time < end_time |
| FILE_NOT_FOUND | 404 | 未找到文件 ID | 验证 file_id 是否正确 |
| DATABASE_NOT_FOUND | 404 | 未找到数据库 ID | 验证 database_id 是否存在 |
| UPLOAD_FAILED | 500 | 上传错误 | 重试上传或联系支持 |
| PROCESSING_FAILED | 500 | 处理错误 | 检查处理状态以获取详细信息 |
| ASR_API_TIMEOUT | 500 | ASR API 超时 | 重试或检查 API 服务状态 |
| VISION_API_TIMEOUT | 500 | 视觉 API 超时 | 重试或检查 API 服务状态 |

---

## 速率限制

| 端点 | 速率限制 | 时间窗口 |
|------|----------|----------|
| /audio/upload | 10 次请求 | 每分钟 |
| /video/upload | 5 次请求 | 每分钟 |
| /search/multimodal | 60 次请求 | 每分钟 |
| /media/status | 120 次请求 | 每分钟 |
| /media/segment | 60 次请求 | 每分钟 |
| /media/transcript | 30 次请求 | 每分钟 |

**速率限制响应头：**

```
X-RateLimit-Limit: 10
X-RateLimit-Remaining: 7
X-RateLimit-Reset: 1706356800
```

---

## 最佳实践

### 文件上传

1. **上传前检查文件格式**以避免错误
2. **为视频使用适当的帧间隔**：
   - 详细内容使用 0.5 秒
   - 标准内容使用 1.0 秒
   - 静态内容使用 2.0 秒
3. **包含有意义的元数据**以提高可搜索性
4. **上传后监控处理状态**
5. **使用重试逻辑优雅地处理上传错误**

### 搜索

1. **使用具体查询**以获得更好的结果
2. **当您知道内容类型时按模态过滤**
3. **根据需要调整 top_k**（更高 = 更多结果但更慢）
4. **适当时缓存搜索结果**
5. **使用时间段**提供精确的播放链接

---

## 支持

如需其他支持或问题：
- 查看[部署指南](部署指南.md)
- 查看[用户指南](用户指南.md)
- 查看上面的错误代码和解决方案
- 联系技术支持并提供错误详细信息和 file_id

---

**版本**：1.0.0  
**最后更新**：2025年1月27日
