"""
时间戳工具模块

提供时间戳验证和格式化功能，用于视频和音频处理。
"""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


class TimestampValidator:
    """时间戳验证器"""
    
    @staticmethod
    def validate_segment_timestamps(
        start_time_ms: int,
        end_time_ms: int,
        file_duration_ms: Optional[int] = None,
    ) -> bool:
        """
        验证片段时间戳的有效性
        
        Args:
            start_time_ms: 开始时间（毫秒）
            end_time_ms: 结束时间（毫秒）
            file_duration_ms: 文件总时长（毫秒），可选
            
        Returns:
            bool: 时间戳是否有效
            
        Raises:
            ValueError: 如果时间戳无效
        """
        # 验证时间戳为非负数
        if start_time_ms < 0:
            raise ValueError(f"start_time_ms must be non-negative, got {start_time_ms}")
        
        if end_time_ms < 0:
            raise ValueError(f"end_time_ms must be non-negative, got {end_time_ms}")
        
        # 验证开始时间小于结束时间
        if start_time_ms >= end_time_ms:
            raise ValueError(
                f"start_time_ms ({start_time_ms}) must be less than end_time_ms ({end_time_ms})"
            )
        
        # 如果提供了文件时长，验证时间戳不超过文件时长
        if file_duration_ms is not None:
            if end_time_ms > file_duration_ms:
                raise ValueError(
                    f"end_time_ms ({end_time_ms}) exceeds file duration ({file_duration_ms})"
                )
        
        return True
    
    @staticmethod
    def validate_chunk_timestamps(
        chunk_start_ms: int,
        chunk_end_ms: int,
        segment_start_ms: int,
        segment_end_ms: int,
    ) -> bool:
        """
        验证 Chunk 时间戳是否在 Segment 范围内
        
        Args:
            chunk_start_ms: Chunk 开始时间（毫秒）
            chunk_end_ms: Chunk 结束时间（毫秒）
            segment_start_ms: Segment 开始时间（毫秒）
            segment_end_ms: Segment 结束时间（毫秒）
            
        Returns:
            bool: 时间戳是否有效
            
        Raises:
            ValueError: 如果时间戳无效
        """
        # 首先验证 chunk 自身的时间戳有效性
        if chunk_start_ms < 0:
            raise ValueError(f"chunk_start_ms must be non-negative, got {chunk_start_ms}")
        
        if chunk_end_ms < 0:
            raise ValueError(f"chunk_end_ms must be non-negative, got {chunk_end_ms}")
        
        if chunk_start_ms >= chunk_end_ms:
            raise ValueError(
                f"chunk_start_ms ({chunk_start_ms}) must be less than chunk_end_ms ({chunk_end_ms})"
            )
        
        # 验证 chunk 时间戳在 segment 范围内
        if chunk_start_ms < segment_start_ms:
            raise ValueError(
                f"chunk_start_ms ({chunk_start_ms}) is before segment_start_ms ({segment_start_ms})"
            )
        
        if chunk_end_ms > segment_end_ms:
            raise ValueError(
                f"chunk_end_ms ({chunk_end_ms}) is after segment_end_ms ({segment_end_ms})"
            )
        
        return True
    
    @staticmethod
    def validate_segments_continuity(
        segments: List,
        file_duration_ms: int,
    ) -> bool:
        """
        验证多个片段的时间戳连续性
        
        Args:
            segments: 时间片段列表（需要有 start_time 和 end_time 属性）
            file_duration_ms: 文件总时长（毫秒）
            
        Returns:
            bool: 时间戳是否连续且有效
            
        Raises:
            ValueError: 如果时间戳无效
        """
        if not segments:
            return True
        
        # 验证每个片段的有效性
        for segment in segments:
            start_time = segment.start_time if hasattr(segment, 'start_time') else segment['start_time']
            end_time = segment.end_time if hasattr(segment, 'end_time') else segment['end_time']
            
            TimestampValidator.validate_segment_timestamps(
                start_time,
                end_time,
                file_duration_ms
            )
        
        # 验证连续性（后一个片段的开始时间应该 >= 前一个片段的结束时间）
        for i in range(len(segments) - 1):
            current_segment = segments[i]
            next_segment = segments[i + 1]
            
            current_end = current_segment.end_time if hasattr(current_segment, 'end_time') else current_segment['end_time']
            next_start = next_segment.start_time if hasattr(next_segment, 'start_time') else next_segment['start_time']
            
            if next_start < current_end:
                logger.warning(
                    f"Segments overlap: segment {i} ends at {current_end}ms, "
                    f"but segment {i+1} starts at {next_start}ms"
                )
        
        return True


class TimestampFormatter:
    """时间戳格式化器"""
    
    @staticmethod
    def format_timestamp(milliseconds: int) -> str:
        """
        将毫秒转换为可读的时间格式
        
        Args:
            milliseconds: 时间戳（毫秒）
            
        Returns:
            str: 格式化的时间字符串（HH:MM:SS 或 MM:SS）
        """
        if milliseconds < 0:
            raise ValueError(f"milliseconds must be non-negative, got {milliseconds}")
        
        total_seconds = milliseconds // 1000
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        else:
            return f"{minutes:02d}:{seconds:02d}"
    
    @staticmethod
    def format_time_range(start_ms: int, end_ms: int) -> str:
        """
        格式化时间范围
        
        Args:
            start_ms: 开始时间（毫秒）
            end_ms: 结束时间（毫秒）
            
        Returns:
            str: 格式化的时间范围字符串（"开始时间 - 结束时间"）
        """
        start_str = TimestampFormatter.format_timestamp(start_ms)
        end_str = TimestampFormatter.format_timestamp(end_ms)
        return f"{start_str} - {end_str}"
    
    @staticmethod
    def milliseconds_to_seconds(milliseconds: int) -> float:
        """
        将毫秒转换为秒
        
        Args:
            milliseconds: 时间戳（毫秒）
            
        Returns:
            float: 时间戳（秒）
        """
        return milliseconds / 1000.0
    
    @staticmethod
    def seconds_to_milliseconds(seconds: float) -> int:
        """
        将秒转换为毫秒
        
        Args:
            seconds: 时间戳（秒）
            
        Returns:
            int: 时间戳（毫秒）
        """
        return round(seconds * 1000)
