# Multimodal Fusion System - Deployment Guide

## Overview

This guide provides step-by-step instructions for deploying the Multimodal Fusion System, including API key setup, configuration, dependencies, and troubleshooting.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [API Key Setup](#api-key-setup)
5. [Configuration](#configuration)
6. [Database Setup](#database-setup)
7. [Storage Configuration](#storage-configuration)
8. [Running the Application](#running-the-application)
9. [Troubleshooting](#troubleshooting)
10. [Production Deployment](#production-deployment)

---

## Prerequisites

### Required Software

- **Python**: 3.9 or higher
- **Node.js**: 16.x or higher (for frontend)
- **FFmpeg**: 4.4 or higher (for audio/video processing)
- **MySQL**: 8.0 or higher
- **Redis**: 6.x or higher (optional, for caching)

### Optional Software

- **Docker**: 20.x or higher (for containerized deployment)
- **Nginx**: For reverse proxy in production
- **MinIO**: For object storage (alternative to local storage)

---

## System Requirements

### Minimum Requirements

- **CPU**: 4 cores
- **RAM**: 8 GB
- **Storage**: 100 GB free space
- **Network**: Stable internet connection for API calls

### Recommended Requirements

- **CPU**: 8+ cores
- **RAM**: 16+ GB
- **Storage**: 500+ GB SSD
- **Network**: High-bandwidth connection (100+ Mbps)

### Storage Considerations

**Media File Storage:**
- Audio files: ~1-5 MB per minute
- Video files: ~10-50 MB per minute (depending on quality)
- Extracted frames: ~100-500 KB per frame
- Embeddings: ~4 KB per segment

**Example Storage Calculation:**
- 100 hours of audio: ~30 GB
- 50 hours of video: ~150 GB
- Total with processing artifacts: ~200 GB

---

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/your-org/multimodal-fusion-system.git
cd multimodal-fusion-system
```

### 2. Install FFmpeg

FFmpeg is required for audio and video processing.

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
1. Download from https://ffmpeg.org/download.html
2. Extract to `C:\ffmpeg`
3. Add `C:\ffmpeg\bin` to PATH

**Verify Installation:**
```bash
ffmpeg -version
```

Expected output should show version 4.4 or higher.

### 3. Install Python Dependencies

```bash
cd backend
pip install -r requirements.txt
```

**Key Dependencies:**
- `fastapi`: Web framework
- `ffmpeg-python`: FFmpeg Python bindings
- `opencv-python`: Video frame extraction
- `pydub`: Audio processing
- `httpx`: HTTP client for API calls
- `chromadb`: Vector database
- `sqlalchemy`: Database ORM

### 4. Install Frontend Dependencies

```bash
cd frontend
npm install
```

---

## API Key Setup

The system integrates with multiple Chinese domestic AI services. You'll need to obtain API keys from the following providers.

### 1. Alibaba Cloud (Qwen Services)

**Services Used:**
- Qwen Speech Recognition (ASR)
- Qwen-VL (Vision-Language Model)

**Setup Steps:**

1. **Create Alibaba Cloud Account**
   - Visit: https://www.aliyun.com/
   - Register and verify your account

2. **Enable Model Studio**
   - Navigate to: https://help.aliyun.com/zh/model-studio/
   - Enable "Model Studio" service

3. **Get API Key**
   - Go to: https://dashscope.console.aliyun.com/apiKey
   - Click "Create API Key"
   - Copy the API key (format: `sk-xxxxxxxxxxxxxxxxxxxxxxxx`)

4. **Set Environment Variable**
   ```bash
   export QWEN_AUDIO_API_KEY="sk-your-api-key-here"
   export QWEN_VL_API_KEY="sk-your-api-key-here"
   ```

**API Documentation:**
- Qwen Speech Recognition: https://help.aliyun.com/zh/model-studio/qwen-speech-recognition
- Qwen-VL: https://help.aliyun.com/zh/model-studio/qwen-vl

### 2. iFlytek (讯飞开放平台)

**Services Used:**
- iFlytek ASR (Automatic Speech Recognition)

**Setup Steps:**

1. **Create iFlytek Account**
   - Visit: https://www.xfyun.cn/
   - Register and verify your account

2. **Create Application**
   - Go to: https://console.xfyun.cn/app/myapp
   - Click "Create Application"
   - Select "Speech Recognition" service

3. **Get Credentials**
   - Copy the following from your application:
     - `APPID`: Application ID
     - `APIKey`: API Key
     - `APISecret`: API Secret

4. **Set Environment Variables**
   ```bash
   export IFLYTEK_APP_ID="your-app-id"
   export IFLYTEK_API_KEY="your-api-key"
   export IFLYTEK_API_SECRET="your-api-secret"
   ```

**API Documentation:**
- iFlytek ASR: https://www.xfyun.cn/doc/asr/

### 3. Zhipu AI (智谱AI)

**Services Used:**
- GLM-4V (Vision Model)

**Setup Steps:**

1. **Create Zhipu AI Account**
   - Visit: https://open.bigmodel.cn/
   - Register and verify your account

2. **Get API Key**
   - Go to: https://open.bigmodel.cn/usercenter/apikeys
   - Click "Create API Key"
   - Copy the API key

3. **Set Environment Variable**
   ```bash
   export GLM4V_API_KEY="your-api-key-here"
   ```

**API Documentation:**
- GLM-4V: https://open.bigmodel.cn/dev/api

### 4. OpenAI (for Embeddings)

**Services Used:**
- Text embeddings for semantic search

**Setup Steps:**

1. **Get API Key**
   - Visit: https://platform.openai.com/api-keys
   - Create an API key

2. **Set Environment Variable**
   ```bash
   export OPENAI_API_KEY="sk-your-openai-key-here"
   ```

### API Key Security

**Best Practices:**
1. **Never commit API keys** to version control
2. **Use environment variables** or secret management systems
3. **Rotate keys regularly** (every 90 days recommended)
4. **Set up billing alerts** to monitor usage
5. **Use separate keys** for development and production

---

## Configuration

### 1. Create Environment File

Copy the example environment file:

```bash
cp .env.example .env
```

### 2. Configure Environment Variables

Edit `.env` file with your settings:

```bash
# ============================================
# API Keys - Chinese Domestic AI Services
# ============================================

# Alibaba Cloud Qwen Services
QWEN_AUDIO_API_KEY=sk-your-qwen-audio-key
QWEN_AUDIO_API_URL=https://dashscope.aliyuncs.com/api/v1/services/audio/asr
QWEN_VL_API_KEY=sk-your-qwen-vl-key
QWEN_VL_API_URL=https://dashscope.aliyuncs.com/api/v1/services/vision/multimodal-generation

# iFlytek ASR
IFLYTEK_APP_ID=your-iflytek-app-id
IFLYTEK_API_KEY=your-iflytek-api-key
IFLYTEK_API_SECRET=your-iflytek-api-secret

# Zhipu AI GLM-4V
GLM4V_API_KEY=your-glm4v-api-key
GLM4V_API_URL=https://open.bigmodel.cn/api/paas/v4/

# OpenAI (for embeddings)
OPENAI_API_KEY=sk-your-openai-key

# ============================================
# Provider Selection
# ============================================

# ASR Provider: "qwen" or "iflytek"
ASR_PROVIDER=qwen

# Vision Provider: "qwen" or "glm4v"
VISION_PROVIDER=qwen

# ============================================
# Processing Configuration
# ============================================

# Audio Processing
AUDIO_CHUNK_DURATION=30  # seconds per chunk
MAX_AUDIO_DURATION=7200  # 2 hours max
ENABLE_SPEAKER_DIARIZATION=true

# Video Processing
VIDEO_FRAME_INTERVAL=1.0  # seconds between frames
MAX_VIDEO_DURATION=3600  # 1 hour max
ENABLE_SUBTITLE_EXTRACTION=true

# ============================================
# Supported Formats
# ============================================

# Audio formats (comma-separated)
SUPPORTED_AUDIO_FORMATS=mp3,wav,m4a,flac,ogg,aac

# Video formats (comma-separated)
SUPPORTED_VIDEO_FORMATS=mp4,avi,mov,mkv,webm,flv

# ============================================
# File Size Limits
# ============================================

MAX_AUDIO_FILE_SIZE=524288000  # 500 MB in bytes
MAX_VIDEO_FILE_SIZE=2147483648  # 2 GB in bytes

# ============================================
# Database Configuration
# ============================================

DATABASE_URL=mysql+pymysql://user:password@localhost:3306/multimodal_db
DATABASE_POOL_SIZE=10
DATABASE_MAX_OVERFLOW=20

# ============================================
# Vector Database (ChromaDB)
# ============================================

CHROMA_PERSIST_DIRECTORY=./data/chroma
EMBEDDING_DIMENSION=1536

# ============================================
# Storage Configuration
# ============================================

# Storage type: "local" or "minio"
STORAGE_TYPE=local

# Local Storage
LOCAL_STORAGE_PATH=./uploads

# MinIO Storage (if using MinIO)
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=multimodal-files
MINIO_SECURE=false

# ============================================
# Background Task Configuration
# ============================================

# Number of worker processes
WORKER_PROCESSES=4

# Task retry configuration
MAX_TASK_RETRIES=3
TASK_RETRY_DELAY=60  # seconds

# ============================================
# API Configuration
# ============================================

API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# CORS settings
CORS_ORIGINS=http://localhost:3000,http://localhost:5173

# ============================================
# Logging
# ============================================

LOG_LEVEL=INFO
LOG_FILE=./logs/app.log

# ============================================
# Redis (Optional - for caching)
# ============================================

REDIS_URL=redis://localhost:6379/0
ENABLE_REDIS_CACHE=false
```

### 3. Configuration Options Explained

#### ASR_PROVIDER

Choose your ASR (Automatic Speech Recognition) provider:

- **`qwen`**: Alibaba Qwen Speech Recognition
  - **Pros**: High accuracy, supports Chinese and English, speaker diarization
  - **Cons**: Requires Alibaba Cloud account
  - **Best for**: Production deployments, Chinese content

- **`iflytek`**: iFlytek ASR
  - **Pros**: Excellent Chinese support, real-time processing
  - **Cons**: Requires iFlytek account
  - **Best for**: Chinese-focused applications

#### VISION_PROVIDER

Choose your vision model provider:

- **`qwen`**: Alibaba Qwen-VL
  - **Pros**: Strong multimodal understanding, Chinese support
  - **Cons**: Requires Alibaba Cloud account
  - **Best for**: General video understanding

- **`glm4v`**: Zhipu GLM-4V
  - **Pros**: Advanced vision capabilities, good Chinese support
  - **Cons**: Requires Zhipu AI account
  - **Best for**: Detailed visual analysis

#### Processing Configuration

**AUDIO_CHUNK_DURATION:**
- Smaller values (15-20s): More granular search, higher processing cost
- Larger values (30-60s): Faster processing, less granular search
- **Recommended**: 30 seconds

**VIDEO_FRAME_INTERVAL:**
- Smaller values (0.5s): More detailed analysis, higher cost
- Larger values (2.0s): Faster processing, may miss details
- **Recommended**: 1.0 second for standard content

**ENABLE_SPEAKER_DIARIZATION:**
- `true`: Identify different speakers in audio (slower, more accurate)
- `false`: Treat all audio as single speaker (faster)
- **Recommended**: `true` for interviews, meetings; `false` for lectures

---

## Database Setup

### 1. Install MySQL

**Ubuntu/Debian:**
```bash
sudo apt install mysql-server
sudo mysql_secure_installation
```

**macOS:**
```bash
brew install mysql
brew services start mysql
```

### 2. Create Database

```bash
mysql -u root -p
```

```sql
CREATE DATABASE multimodal_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'multimodal_user'@'localhost' IDENTIFIED BY 'your_secure_password';
GRANT ALL PRIVILEGES ON multimodal_db.* TO 'multimodal_user'@'localhost';
FLUSH PRIVILEGES;
EXIT;
```

### 3. Run Migrations

```bash
cd backend
python -m models.migrations
```

This will create all necessary tables:
- `databases`
- `files`
- `chunks`
- `temporal_segments`
- `tasks`

### 4. Verify Database

```bash
mysql -u multimodal_user -p multimodal_db
```

```sql
SHOW TABLES;
DESCRIBE temporal_segments;
```

---

## Storage Configuration

### Option 1: Local Storage (Development)

**Pros:**
- Simple setup
- No external dependencies
- Good for development

**Cons:**
- Not scalable
- No redundancy
- Limited to single server

**Setup:**

1. Create storage directory:
```bash
mkdir -p ./uploads
chmod 755 ./uploads
```

2. Set environment variable:
```bash
STORAGE_TYPE=local
LOCAL_STORAGE_PATH=./uploads
```

### Option 2: MinIO (Production)

**Pros:**
- S3-compatible
- Scalable
- Redundancy support
- Better for production

**Cons:**
- Additional service to manage
- More complex setup

**Setup:**

1. **Install MinIO:**

```bash
# Using Docker
docker run -d \
  -p 9000:9000 \
  -p 9001:9001 \
  --name minio \
  -e "MINIO_ROOT_USER=minioadmin" \
  -e "MINIO_ROOT_PASSWORD=minioadmin" \
  -v ./data/minio:/data \
  minio/minio server /data --console-address ":9001"
```

2. **Create Bucket:**

Access MinIO console at http://localhost:9001

- Login with credentials (minioadmin/minioadmin)
- Create bucket: `multimodal-files`
- Set bucket policy to allow uploads

3. **Configure Environment:**

```bash
STORAGE_TYPE=minio
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=multimodal-files
MINIO_SECURE=false
```

---

## Running the Application

### Development Mode

**Backend:**
```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Frontend:**
```bash
cd frontend
npm run dev
```

**Access:**
- Frontend: http://localhost:5173
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Production Mode

**Backend:**
```bash
cd backend
gunicorn main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 300 \
  --access-logfile logs/access.log \
  --error-logfile logs/error.log
```

**Frontend:**
```bash
cd frontend
npm run build
# Serve with nginx or other web server
```

### Using Docker

**Build and Run:**
```bash
docker-compose up -d
```

**Check Status:**
```bash
docker-compose ps
```

**View Logs:**
```bash
docker-compose logs -f backend
```

---

## Troubleshooting

### Common Issues

#### 1. FFmpeg Not Found

**Error:**
```
FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'
```

**Solution:**
```bash
# Verify FFmpeg installation
which ffmpeg

# If not found, install:
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows: Add FFmpeg to PATH
```

#### 2. API Key Invalid

**Error:**
```
{
  "error": {
    "code": "INVALID_API_KEY",
    "message": "API key is invalid or expired"
  }
}
```

**Solution:**
1. Verify API key is correct in `.env` file
2. Check if API key has expired
3. Ensure API key has necessary permissions
4. Try regenerating the API key

#### 3. Database Connection Failed

**Error:**
```
sqlalchemy.exc.OperationalError: (pymysql.err.OperationalError) (2003, "Can't connect to MySQL server")
```

**Solution:**
```bash
# Check MySQL is running
sudo systemctl status mysql

# Start MySQL if not running
sudo systemctl start mysql

# Verify connection
mysql -u multimodal_user -p -h localhost

# Check DATABASE_URL in .env
DATABASE_URL=mysql+pymysql://user:password@localhost:3306/multimodal_db
```

#### 4. ChromaDB Persistence Error

**Error:**
```
chromadb.errors.InvalidDimensionException: Embedding dimension mismatch
```

**Solution:**
```bash
# Clear ChromaDB data
rm -rf ./data/chroma

# Restart application to recreate
```

#### 5. Audio Processing Timeout

**Error:**
```
{
  "error": {
    "code": "ASR_API_TIMEOUT",
    "message": "ASR API request timed out"
  }
}
```

**Solution:**
1. Check internet connection
2. Verify API service status
3. Try smaller audio files first
4. Increase timeout in configuration:
```python
# In settings.py
ASR_TIMEOUT = 120  # Increase from 60 to 120 seconds
```

#### 6. Video Frame Extraction Failed

**Error:**
```
{
  "error": {
    "code": "FRAME_EXTRACTION_FAILED",
    "message": "Failed to extract frames from video"
  }
}
```

**Solution:**
1. Verify video file is not corrupted:
```bash
ffmpeg -v error -i video.mp4 -f null -
```

2. Check video codec is supported:
```bash
ffmpeg -i video.mp4
```

3. Convert to supported format:
```bash
ffmpeg -i input.avi -c:v libx264 -c:a aac output.mp4
```

#### 7. Out of Memory

**Error:**
```
MemoryError: Unable to allocate array
```

**Solution:**
1. Reduce concurrent processing:
```bash
WORKER_PROCESSES=2  # Reduce from 4
```

2. Increase system memory
3. Process smaller files
4. Increase frame interval for videos:
```bash
VIDEO_FRAME_INTERVAL=2.0  # Increase from 1.0
```

#### 8. Storage Space Full

**Error:**
```
OSError: [Errno 28] No space left on device
```

**Solution:**
1. Check disk space:
```bash
df -h
```

2. Clean up old files:
```bash
# Remove old uploads
find ./uploads -type f -mtime +30 -delete

# Clean ChromaDB cache
rm -rf ./data/chroma/cache
```

3. Configure automatic cleanup in settings

### Debugging Tips

#### Enable Debug Logging

```bash
# In .env
LOG_LEVEL=DEBUG
```

#### Check API Service Status

```bash
# Test Qwen API
curl -X POST "https://dashscope.aliyuncs.com/api/v1/services/audio/asr" \
  -H "Authorization: Bearer $QWEN_AUDIO_API_KEY" \
  -H "Content-Type: application/json"

# Test iFlytek API
# (See iFlytek documentation for test endpoint)
```

#### Monitor Background Tasks

```bash
# Check task status in database
mysql -u multimodal_user -p multimodal_db -e "SELECT * FROM tasks ORDER BY created_at DESC LIMIT 10;"
```

#### Test Individual Components

```bash
# Test audio processing
python -c "from services.audio.audio_processor import AudioProcessor; print('Audio processor OK')"

# Test video processing
python -c "from services.video.video_processor import VideoProcessor; print('Video processor OK')"

# Test vector store
python -c "from services.vector.vector_store import VectorStoreService; print('Vector store OK')"
```

---

## Production Deployment

### Security Checklist

- [ ] Change all default passwords
- [ ] Use HTTPS for all connections
- [ ] Enable firewall rules
- [ ] Set up API key rotation
- [ ] Configure rate limiting
- [ ] Enable audit logging
- [ ] Set up monitoring and alerts
- [ ] Regular security updates
- [ ] Backup database regularly
- [ ] Secure storage access

### Performance Optimization

1. **Database Optimization:**
```sql
-- Add indexes for common queries
CREATE INDEX idx_files_modality ON files(modality);
CREATE INDEX idx_temporal_segments_file_id ON temporal_segments(file_id);
CREATE INDEX idx_temporal_segments_time ON temporal_segments(start_time, end_time);
```

2. **Enable Redis Caching:**
```bash
ENABLE_REDIS_CACHE=true
REDIS_URL=redis://localhost:6379/0
```

3. **Configure Nginx Reverse Proxy:**
```nginx
upstream backend {
    server localhost:8000;
}

server {
    listen 80;
    server_name your-domain.com;

    client_max_body_size 2G;

    location /api/ {
        proxy_pass http://backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 300s;
    }

    location / {
        root /var/www/frontend/dist;
        try_files $uri $uri/ /index.html;
    }
}
```

4. **Set Up Load Balancing:**
```bash
# Run multiple backend instances
gunicorn main:app --workers 8 --bind 0.0.0.0:8000
gunicorn main:app --workers 8 --bind 0.0.0.0:8001
gunicorn main:app --workers 8 --bind 0.0.0.0:8002
```

### Monitoring

**Recommended Tools:**
- **Prometheus**: Metrics collection
- **Grafana**: Visualization
- **Sentry**: Error tracking
- **ELK Stack**: Log aggregation

**Key Metrics to Monitor:**
- API response times
- Processing queue length
- Storage usage
- API call success rates
- Database connection pool
- Memory usage
- CPU usage

### Backup Strategy

**Database Backup:**
```bash
# Daily backup
mysqldump -u multimodal_user -p multimodal_db > backup_$(date +%Y%m%d).sql

# Automated backup script
0 2 * * * /usr/local/bin/backup_database.sh
```

**Storage Backup:**
```bash
# Backup uploads directory
tar -czf uploads_backup_$(date +%Y%m%d).tar.gz ./uploads

# Sync to remote storage
rsync -avz ./uploads/ user@backup-server:/backups/uploads/
```

---

## Support and Resources

### Documentation
- [API Documentation](API_DOCUMENTATION.md)
- [User Guide](USER_GUIDE.md)
- [Architecture Overview](../README.md)

### External Resources
- Alibaba Cloud Model Studio: https://help.aliyun.com/zh/model-studio/
- iFlytek Open Platform: https://www.xfyun.cn/doc/
- Zhipu AI Documentation: https://open.bigmodel.cn/dev/api
- FFmpeg Documentation: https://ffmpeg.org/documentation.html

### Getting Help
- Check troubleshooting section above
- Review error logs in `./logs/`
- Check API service status pages
- Contact technical support with:
  - Error messages
  - Log files
  - Configuration (without API keys)
  - Steps to reproduce

---

## Changelog

### Version 1.0.0 (2025-01-27)
- Initial deployment guide
- API key setup instructions
- Configuration options
- Troubleshooting guide
- Production deployment recommendations
