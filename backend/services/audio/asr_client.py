"""
ASR (Automatic Speech Recognition) Client Interface
Abstract base class for ASR services
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TranscriptionSegment:
    """
    Represents a single segment of transcribed audio
    """

    text: str  # Transcribed text
    start_time: float  # Segment start time in seconds
    end_time: float  # Segment end time in seconds
    confidence: float  # Confidence score (0.0 to 1.0)
    speaker_id: Optional[str] = None  # Speaker identifier (if diarization enabled)


@dataclass
class TranscriptionResult:
    """
    Complete transcription result for an audio file
    """

    segments: List[TranscriptionSegment]  # List of transcription segments
    language: str  # Detected or specified language code (e.g., "zh-CN", "en-US")
    duration: float  # Total audio duration in seconds


class ASRClient(ABC):
    """
    Abstract interface for ASR (Automatic Speech Recognition) services
    """

    @abstractmethod
    async def transcribe(
        self,
        audio_data: bytes,
        format: str,
        language: Optional[str] = None,
        enable_speaker_diarization: bool = False,
    ) -> TranscriptionResult:
        """
        Transcribe audio to text with timestamps

        Args:
            audio_data: Audio file content as bytes
            format: Audio format (e.g., "mp3", "wav", "m4a")
            language: Language code (e.g., "zh-CN", "en-US"). If None, auto-detect
            enable_speaker_diarization: Whether to identify different speakers

        Returns:
            TranscriptionResult with segments, each containing:
            - text: transcribed text
            - start_time: segment start (seconds)
            - end_time: segment end (seconds)
            - confidence: confidence score (0.0 to 1.0)
            - speaker_id: speaker identifier (if diarization enabled)

        Raises:
            ASRError: If transcription fails
        """
        pass


class ASRError(Exception):
    """Base exception for ASR-related errors"""

    pass


class ASRAPIError(ASRError):
    """Exception for API-related errors"""

    def __init__(self, message: str, status_code: Optional[int] = None):
        self.status_code = status_code
        super().__init__(message)


class ASRTimeoutError(ASRError):
    """Exception for timeout errors"""

    pass


class ASRInvalidFormatError(ASRError):
    """Exception for invalid audio format errors"""

    pass


# ==================== Factory Function ====================

_asr_client_instance: Optional[ASRClient] = None


def reset_asr_client():
    """Reset the ASR client singleton (useful for testing or config changes)"""
    global _asr_client_instance
    _asr_client_instance = None


def get_asr_client() -> ASRClient:
    """
    Get ASR client instance (singleton)

    Returns:
        ASRClient instance configured based on settings

    Raises:
        ValueError: If ASR provider is not configured or invalid
    """
    global _asr_client_instance

    if _asr_client_instance is not None:
        return _asr_client_instance

    # Import settings
    from config.settings import settings

    # Get ASR provider from settings
    asr_provider = settings.ASR_PROVIDER.lower()

    if asr_provider == "qwen":
        from .qwen_asr import QwenASRClient

        _asr_client_instance = QwenASRClient(
            api_key=settings.QWEN_AUDIO_API_KEY, api_url=settings.QWEN_AUDIO_API_URL
        )
    else:
        raise ValueError(
            f"Invalid ASR provider: {asr_provider}. "
            f"Only 'qwen' is supported"
        )

    return _asr_client_instance
