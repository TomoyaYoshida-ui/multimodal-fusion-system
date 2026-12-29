"""
Qwen ASR Client Implementation
Alibaba Cloud Qwen Speech Recognition API integration
"""

import asyncio
import base64
import json
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import httpx

from .asr_client import (
    ASRAPIError,
    ASRClient,
    ASRError,
    ASRInvalidFormatError,
    ASRTimeoutError,
    TranscriptionResult,
    TranscriptionSegment,
)


class QwenASRClient(ASRClient):
    """
    Alibaba Qwen Speech Recognition implementation

    API Documentation:
    https://help.aliyun.com/zh/model-studio/qwen-speech-recognition
    """

    def __init__(
        self,
        api_key: str,
        api_url: str = "https://dashscope.aliyuncs.com/api/v1/services/audio/asr",
        timeout: int = 120,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """
        Initialize Qwen ASR client

        Args:
            api_key: Alibaba Cloud API key
            api_url: API endpoint URL
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            retry_delay: Initial delay between retries (exponential backoff)
        """
        self.api_key = api_key
        self.api_url = api_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    async def transcribe(
        self,
        audio_data: bytes,
        format: str,
        language: Optional[str] = None,
        enable_speaker_diarization: bool = False,
    ) -> TranscriptionResult:
        """
        Transcribe audio using Qwen Speech Recognition API

        Args:
            audio_data: Audio file content as bytes
            format: Audio format (e.g., "mp3", "wav", "m4a")
            language: Language code (default: "zh")
            enable_speaker_diarization: Whether to enable speaker diarization

        Returns:
            TranscriptionResult with segments and timestamps

        Raises:
            ASRAPIError: If API call fails
            ASRTimeoutError: If request times out
            ASRInvalidFormatError: If audio format is invalid
        """
        # Set default language
        # Qwen API uses 'zh' instead of 'zh-CN'
        if language is None:
            language = "zh"
        elif language == "zh-CN":
            language = "zh"
        elif language == "en-US":
            language = "en"

        # Validate format
        supported_formats = ["mp3", "wav", "m4a", "flac", "ogg", "aac"]
        if format.lower() not in supported_formats:
            raise ASRInvalidFormatError(
                f"Unsupported audio format: {format}. "
                f"Supported formats: {', '.join(supported_formats)}"
            )

        # Retry logic with exponential backoff
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return await self._transcribe_attempt(
                    audio_data, format, language, enable_speaker_diarization
                )
            except (ASRTimeoutError, ASRAPIError) as e:
                last_error = e
                # Check if error is retryable
                if isinstance(e, ASRAPIError) and e.status_code:
                    # Don't retry client errors (4xx)
                    if 400 <= e.status_code < 500:
                        raise

                # Wait before retry with exponential backoff
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2**attempt)
                    await asyncio.sleep(delay)

        # All retries failed
        raise last_error or ASRAPIError("Transcription failed after all retries")

    async def transcribe_url(
        self,
        file_url: str,
        language: Optional[str] = None,
        enable_speaker_diarization: bool = False,
    ) -> TranscriptionResult:
        parsed = urlparse(file_url)
        path = (parsed.path or "").strip()
        ext = ""
        if "." in path:
            ext = path.rsplit(".", 1)[-1].lower()

        if not ext:
            raise ASRInvalidFormatError(
                f"Unsupported audio URL (missing extension): {file_url}"
            )

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(file_url)
            resp.raise_for_status()
            audio_data = resp.content

        return await self.transcribe(
            audio_data=audio_data,
            format=ext,
            language=language,
            enable_speaker_diarization=enable_speaker_diarization,
        )

    async def _transcribe_attempt(
        self,
        audio_data: bytes,
        format: str,
        language: str,
        enable_speaker_diarization: bool,
    ) -> TranscriptionResult:
        """
        Single transcription attempt using Qwen ASR API (MultiModalConversation)

        Args:
            audio_data: Audio file content as bytes
            format: Audio format
            language: Language code
            enable_speaker_diarization: Whether to enable speaker diarization

        Returns:
            TranscriptionResult with segments and timestamps
        """
        # Qwen ASR uses MultiModalConversation API with Base64 encoded audio
        # API endpoint: /api/v1/services/aigc/multimodal-generation/generation
        
        # Encode audio to base64
        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
        
        # Determine MIME type based on format
        mime_types = {
            "mp3": "audio/mpeg",
            "wav": "audio/wav",
            "m4a": "audio/mp4",
            "flac": "audio/flac",
            "ogg": "audio/ogg",
            "aac": "audio/aac",
        }
        mime_type = mime_types.get(format.lower(), "audio/mpeg")
        
        # Create data URI
        data_uri = f"data:{mime_type};base64,{audio_base64}"
        
        # Prepare request payload
        payload = {
            "model": "qwen3-asr-flash",
            "input": {
                "messages": [
                    {
                        "role": "system",
                        "content": [{"text": ""}]  # Context for customization
                    },
                    {
                        "role": "user",
                        "content": [{"audio": data_uri}]
                    }
                ]
            },
            "parameters": {
                "asr_options": {
                    "enable_itn": False  # Inverse Text Normalization
                }
            }
        }
        
        # Add language hint if specified
        if language:
            payload["parameters"]["asr_options"]["language"] = language
        
        # Prepare headers
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
                    headers=headers,
                    json=payload
                )

                # Check response status
                if response.status_code != 200:
                    error_msg = f"API request failed with status {response.status_code}"
                    try:
                        error_data = response.json()
                        error_msg = (
                            f"{error_msg}: {error_data.get('message', 'Unknown error')}"
                        )
                    except:
                        error_msg = f"{error_msg}: {response.text}"
                    raise ASRAPIError(error_msg, response.status_code)

                # Parse response
                result_data = response.json()
                
                # Try to estimate duration from audio data
                duration = self._estimate_duration(audio_data, format)
                
                return self._parse_response(result_data, duration, language)

        except httpx.TimeoutException as e:
            raise ASRTimeoutError(
                f"Request timed out after {self.timeout} seconds: {e}"
            )
        except ASRError:
            raise
        except Exception as e:
            raise ASRAPIError(f"Unexpected error during transcription: {e}")
    
    def _estimate_duration(self, audio_data: bytes, format: str) -> float:
        """
        Estimate audio duration from file size
        
        Args:
            audio_data: Audio file content
            format: Audio format
            
        Returns:
            Estimated duration in seconds
        """
        # Rough estimates based on typical bitrates
        bitrates = {
            "mp3": 128000,  # 128 kbps
            "wav": 1411200,  # 1411 kbps (CD quality)
            "m4a": 128000,  # 128 kbps
            "flac": 800000,  # 800 kbps
            "ogg": 128000,  # 128 kbps
            "aac": 128000,  # 128 kbps
        }
        
        bitrate = bitrates.get(format.lower(), 128000)
        duration = (len(audio_data) * 8) / bitrate
        
        return max(duration, 1.0)  # At least 1 second

    def _parse_response(self, response_data: Dict[str, Any], duration: float = 0.0, language: str = "zh") -> TranscriptionResult:
        """
        Parse Qwen MultiModalConversation API response into TranscriptionResult

        Args:
            response_data: Raw API response data
            duration: Estimated audio duration in seconds
            language: Language code used for transcription

        Returns:
            TranscriptionResult object
        """
        # MultiModalConversation API response format:
        # {
        #   "output": {
        #     "choices": [
        #       {
        #         "message": {
        #           "role": "assistant",
        #           "content": [{"text": "transcribed text"}]
        #         }
        #       }
        #     ]
        #   }
        # }
        
        output = response_data.get("output", {})
        choices = output.get("choices", [])
        
        if not choices:
            raise ASRAPIError("No transcription result in API response")
        
        # Get the transcribed text from the first choice
        message = choices[0].get("message", {})
        content = message.get("content", [])
        
        if not content:
            raise ASRAPIError("Empty content in API response")
        
        # Extract text from content
        transcribed_text = ""
        for item in content:
            if isinstance(item, dict) and "text" in item:
                transcribed_text += item["text"]
        
        if not transcribed_text:
            raise ASRAPIError("No text found in API response")
        
        # Since qwen3-asr-flash doesn't provide timestamps, 
        # create a single segment with the entire transcription
        # Use estimated duration for end_time
        segment = TranscriptionSegment(
            text=transcribed_text.strip(),
            start_time=0.0,
            end_time=duration if duration > 0 else 0.0,
            confidence=1.0,  # No confidence score provided
            speaker_id=None,
        )
        
        return TranscriptionResult(
            segments=[segment],
            language=language or "zh",  # Use the language parameter
            duration=duration,
        )
