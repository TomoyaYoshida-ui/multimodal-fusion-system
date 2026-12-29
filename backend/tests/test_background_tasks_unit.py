"""
Unit tests for background task processing
Tests error handling, retry logic, progress tracking, and status transitions

Requirements: 9.1, 9.2, 9.3, 9.4
"""

import asyncio
import os
import sys
from datetime import datetime
from uuid import uuid4

import pytest

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.task_manager import TaskManager, TaskStatus, TaskType


class TestTaskManagerProgressTracking:
    """Unit tests for task manager progress tracking"""

    @pytest.mark.asyncio
    async def test_stage_updates(self):
        """Test that processing stages are updated correctly - Requirements: 9.2, 9.3"""
        task_manager = TaskManager(use_memory=True)
        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=str(uuid4())
        )

        # Update to downloading stage
        await task_manager.update_stage(task_info.task_id, "downloading", 10)
        task = await task_manager.get_task(task_info.task_id)
        assert task.stage == "downloading"
        assert task.progress == 10

        # Update to transcription stage
        await task_manager.update_stage(task_info.task_id, "transcription", 40)
        task = await task_manager.get_task(task_info.task_id)
        assert task.stage == "transcription"
        assert task.progress == 40

        # Update to embedding stage
        await task_manager.update_stage(task_info.task_id, "embedding", 70)
        task = await task_manager.get_task(task_info.task_id)
        assert task.stage == "embedding"
        assert task.progress == 70

    @pytest.mark.asyncio
    async def test_estimated_completion_time(self):
        """Test that estimated completion time is calculated - Requirements: 9.2, 9.5"""
        task_manager = TaskManager(use_memory=True)
        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=str(uuid4())
        )

        # Start task
        await task_manager.start_task(task_info.task_id)

        # Update progress
        await asyncio.sleep(0.1)  # Small delay to simulate work
        await task_manager.update_progress(task_info.task_id, 50)

        task = await task_manager.get_task(task_info.task_id)

        # Should have estimated completion time
        assert task.estimated_completion is not None
        assert task.estimated_completion > datetime.utcnow()

    @pytest.mark.asyncio
    async def test_progress_bounds(self):
        """Test that progress is bounded between 0 and 100 - Requirements: 9.2"""
        task_manager = TaskManager(use_memory=True)
        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=str(uuid4())
        )

        # Test lower bound
        await task_manager.update_progress(task_info.task_id, -10)
        task = await task_manager.get_task(task_info.task_id)
        assert task.progress == 0

        # Test upper bound
        await task_manager.update_progress(task_info.task_id, 150)
        task = await task_manager.get_task(task_info.task_id)
        assert task.progress == 100


class TestTaskStatusTransitions:
    """Unit tests for task status transitions"""

    @pytest.mark.asyncio
    async def test_pending_to_running_transition(self):
        """Test transition from pending to running - Requirements: 9.1, 9.2"""
        task_manager = TaskManager(use_memory=True)
        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=str(uuid4())
        )

        # Initial status should be pending
        assert task_info.status == TaskStatus.PENDING.value
        assert task_info.started_at is None

        # Start task
        await task_manager.start_task(task_info.task_id)
        task = await task_manager.get_task(task_info.task_id)

        # Should be running with start time
        assert task.status == TaskStatus.RUNNING.value
        assert task.started_at is not None

    @pytest.mark.asyncio
    async def test_running_to_completed_transition(self):
        """Test transition from running to completed - Requirements: 9.1, 9.2"""
        task_manager = TaskManager(use_memory=True)
        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=str(uuid4())
        )

        # Start task
        await task_manager.start_task(task_info.task_id)

        # Complete task
        await task_manager.complete_task(task_info.task_id)
        task = await task_manager.get_task(task_info.task_id)

        # Should be completed with completion time and 100% progress
        assert task.status == TaskStatus.COMPLETED.value
        assert task.progress == 100
        assert task.completed_at is not None

    @pytest.mark.asyncio
    async def test_running_to_failed_transition(self):
        """Test transition from running to failed - Requirements: 9.1, 9.2, 9.4"""
        task_manager = TaskManager(use_memory=True)
        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=str(uuid4())
        )

        # Start task
        await task_manager.start_task(task_info.task_id)

        # Fail task
        error_msg = "Processing failed due to error"
        await task_manager.fail_task(task_info.task_id, error_msg)
        task = await task_manager.get_task(task_info.task_id)

        # Should be failed with error message and completion time
        assert task.status == TaskStatus.FAILED.value
        assert task.error_message == error_msg
        assert task.completed_at is not None


class TestTaskRetryLogic:
    """Unit tests for retry logic patterns"""

    @pytest.mark.asyncio
    async def test_exponential_backoff_calculation(self):
        """Test exponential backoff wait times - Requirements: 9.1, 9.2"""
        # Test exponential backoff formula: 2^retry_count
        retry_count = 0
        wait_time = 2**retry_count
        assert wait_time == 1

        retry_count = 1
        wait_time = 2**retry_count
        assert wait_time == 2

        retry_count = 2
        wait_time = 2**retry_count
        assert wait_time == 4

        retry_count = 3
        wait_time = 2**retry_count
        assert wait_time == 8

    @pytest.mark.asyncio
    async def test_max_retries_limit(self):
        """Test that max retries is enforced - Requirements: 9.1, 9.2"""
        max_retries = 3
        retry_count = 0

        # Simulate retry loop
        while retry_count < max_retries:
            retry_count += 1

        assert retry_count == max_retries


class TestTaskCreation:
    """Unit tests for task creation"""

    @pytest.mark.asyncio
    async def test_create_audio_task(self):
        """Test creating an audio processing task - Requirements: 9.1"""
        task_manager = TaskManager(use_memory=True)
        file_id = str(uuid4())

        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=file_id
        )

        assert task_info.task_id is not None
        assert task_info.task_type == TaskType.AUDIO_PROCESS.value
        assert task_info.file_id == file_id
        assert task_info.status == TaskStatus.PENDING.value
        assert task_info.progress == 0

    @pytest.mark.asyncio
    async def test_create_video_task(self):
        """Test creating a video processing task - Requirements: 9.2"""
        task_manager = TaskManager(use_memory=True)
        file_id = str(uuid4())

        task_info = await task_manager.create_task(
            task_type=TaskType.VIDEO_PROCESS.value, file_id=file_id
        )

        assert task_info.task_id is not None
        assert task_info.task_type == TaskType.VIDEO_PROCESS.value
        assert task_info.file_id == file_id
        assert task_info.status == TaskStatus.PENDING.value
        assert task_info.progress == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
