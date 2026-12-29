"""
任务队列抽象
默认使用 FastAPI BackgroundTasks（内存），后续可扩展 RQ/Celery
"""

from typing import Any, Callable, Dict

try:
    import redis  # noqa

    HAS_REDIS = True
except Exception:
    HAS_REDIS = False


class TaskQueue:
    def enqueue_background(self, background_tasks, func: Callable, *args, **kwargs):
        raise NotImplementedError


class MemoryTaskQueue(TaskQueue):
    def enqueue_background(self, background_tasks, func: Callable, *args, **kwargs):
        background_tasks.add_task(func, *args, **kwargs)


_task_queue: TaskQueue = MemoryTaskQueue()


def get_task_queue() -> TaskQueue:
    return _task_queue
