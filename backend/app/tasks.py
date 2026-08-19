"""
后台任务管理器
==============
在线程池中执行长时间运行的量化操作（选股、训练、LLM分析），
前端通过 GET /api/v1/tasks/{id} 轮询状态。

可靠性保证:
    - 状态机: pending → running → done / error / cancelled / timed_out
    - 每个任务按类型强制超时（看门狗线程标记 timed_out）
    - 队列长度上限: pending 任务过多时拒绝新任务（TaskQueueFullError）
    - 完成的 future 立即清理，避免无界累积
    - cleanup_stale 由看门狗周期调用，并在访问时兜底调用
    - cancel_task: 对未启动任务调用 future.cancel()；运行中任务协作式取消
    - shutdown 有界: 最多等待 TASK_SHUTDOWN_TIMEOUT 秒，不阻塞服务器退出
    - 任务结果只保留最新一份；超大结果截断为摘要
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from .config import (
    TASK_CLEANUP_AGE,
    TASK_MAX_PENDING,
    TASK_RESULT_MAX_BYTES,
    TASK_SHUTDOWN_TIMEOUT,
    TASK_TIMEOUT_DATA_BUILD,
    TASK_TIMEOUT_DATA_UPDATE,
    TASK_TIMEOUT_DEFAULT,
    TASK_TIMEOUT_LLM_ANALYSIS,
    TASK_TIMEOUT_SCREENING,
    TASK_TIMEOUT_TRAINING,
    TASK_TIMEOUT_VALIDATION,
    TASK_WATCHDOG_INTERVAL,
)

# 任务类型 → 超时映射（秒）
TASK_TIMEOUTS: dict[str, float] = {
    "screening": TASK_TIMEOUT_SCREENING,
    "training": TASK_TIMEOUT_TRAINING,
    "llm_analysis": TASK_TIMEOUT_LLM_ANALYSIS,
    "validation": TASK_TIMEOUT_VALIDATION,
    "data_build": TASK_TIMEOUT_DATA_BUILD,
    "data_update": TASK_TIMEOUT_DATA_UPDATE,
}

# 合法任务状态
PENDING = "pending"
RUNNING = "running"
DONE = "done"
ERROR = "error"
CANCELLED = "cancelled"
TIMED_OUT = "timed_out"

TERMINAL_STATES = frozenset({DONE, ERROR, CANCELLED, TIMED_OUT})
ACTIVE_STATES = frozenset({PENDING, RUNNING})


class TaskQueueFullError(RuntimeError):
    """任务队列已满（pending 任务数达到 TASK_MAX_PENDING）。"""

    def __init__(self, max_pending: int) -> None:
        super().__init__(f"任务队列已满（最多 {max_pending} 个排队任务），请稍后再试")
        self.max_pending = max_pending


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _truncate_result(result: Any) -> Any:
    """超大结果截断为摘要，避免任务记录无限膨胀（只保留最新一份结果）。"""
    try:
        size = len(result)
        if isinstance(result, str) and size > TASK_RESULT_MAX_BYTES:
            suffix = f"...[truncated {size} chars]"
            keep = max(0, TASK_RESULT_MAX_BYTES - len(suffix))
            return result[:keep] + suffix
    except TypeError:
        pass
    return result


@dataclass
class TaskRecord:
    """单个后台任务的记录。"""

    task_id: str
    task_type: str
    status: str = PENDING  # pending → running → done / error / cancelled / timed_out
    progress_pct: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: _utc_now().isoformat())
    updated_at: str = field(default_factory=lambda: _utc_now().isoformat())
    started_at: float = 0.0  # monotonic 时间戳，看门狗用于超时判定
    expires_at: str = ""
    timeout_s: float = TASK_TIMEOUT_DEFAULT
    cancel_requested: bool = False


class BackgroundTaskManager:
    """在线程池中管理长时间运行的任务。"""

    def __init__(
        self,
        max_workers: int = 2,
        max_pending: int = TASK_MAX_PENDING,
        watchdog_interval: float = TASK_WATCHDOG_INTERVAL,
        shutdown_timeout: float = TASK_SHUTDOWN_TIMEOUT,
    ) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="quant-task-")
        self._tasks: dict[str, TaskRecord] = {}
        self._futures: dict[str, Future] = {}
        self._lock = threading.Lock()
        self._max_pending = max_pending
        self._watchdog_interval = watchdog_interval
        self._shutdown_timeout = shutdown_timeout
        self._closed = False
        self._stop_watchdog = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

    # ────────────────────────────────────────────────────────────
    #  生命周期
    # ────────────────────────────────────────────────────────────

    def _ensure_watchdog(self) -> None:
        """惰性启动看门狗线程（超时判定 + 周期清理）。"""
        with self._lock:
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                return
            if self._closed:
                return
            self._stop_watchdog.clear()
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                name="quant-task-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def _watchdog_loop(self) -> None:
        """周期扫描运行中任务：超时 → timed_out；并清理过期记录与已完成 future。"""
        while not self._stop_watchdog.wait(self._watchdog_interval):
            try:
                self._enforce_timeouts()
                self.cleanup_stale()
            except Exception:
                pass

    def _enforce_timeouts(self) -> None:
        now = time.monotonic()
        stale: list[tuple[str, Future]] = []
        with self._lock:
            for tid, rec in list(self._tasks.items()):
                if rec.status == RUNNING and rec.started_at:
                    elapsed = now - rec.started_at
                    if elapsed > rec.timeout_s:
                        rec.status = TIMED_OUT
                        rec.error = f"任务超时（> {rec.timeout_s:.0f} 秒）"
                        rec.message = f"任务超时（> {rec.timeout_s:.0f} 秒），已在后台终止跟踪"
                        rec.updated_at = _utc_now().isoformat()
                if rec.status in TERMINAL_STATES:
                    fut = self._futures.pop(tid, None)
                    if fut is not None:
                        stale.append((tid, fut))
        # 在锁外丢弃已完成 future（引用释放）
        for _tid, fut in stale:
            try:
                fut.cancel()
            except Exception:
                pass

    # ────────────────────────────────────────────────────────────
    #  任务创建 / 执行
    # ────────────────────────────────────────────────────────────

    def create_task(
        self,
        task_type: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> str:
        """创建并启动一个后台任务。返回 task_id。

        当 pending（排队未开始）任务数达到上限时抛出 TaskQueueFullError。
        """
        if self._closed:
            raise RuntimeError("任务管理器已关闭，无法创建新任务")
        timeout = TASK_TIMEOUTS.get(task_type, TASK_TIMEOUT_DEFAULT)
        task_id = f"task_{uuid.uuid4().hex[:8]}"

        record = TaskRecord(
            task_id=task_id,
            task_type=task_type,
            status=PENDING,
            message="任务已排队",
            timeout_s=float(timeout),
        )

        with self._lock:
            pending_count = sum(1 for r in self._tasks.values() if r.status == PENDING)
            if pending_count >= self._max_pending:
                raise TaskQueueFullError(self._max_pending)
            self._tasks[task_id] = record
            # 在锁内提交并登记 future：_run_task 的 finally 需要同一把锁，
            # 保证任务完成清理不会早于 future 登记发生（消除提交竞态）。
            try:
                future = self._executor.submit(self._run_task, task_id, fn, *args, **kwargs)
            except RuntimeError as e:
                # 线程池已关闭（竞态）— 回滚记录
                self._tasks.pop(task_id, None)
                raise RuntimeError(f"无法提交任务: {e}") from e
            self._futures[task_id] = future

        self._ensure_watchdog()
        return task_id

    def _run_task(self, task_id: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """在线程中执行任务函数，捕获结果或异常。"""
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status == CANCELLED:
                # 已取消（future.cancel 竞态）或记录不存在 → 不再执行
                return
            record.status = RUNNING
            record.started_at = time.monotonic()
            record.message = "任务运行中"
            record.updated_at = _utc_now().isoformat()

        try:
            result = fn(*args, **kwargs)
        except Exception as e:
            with self._lock:
                record = self._tasks.get(task_id)
                if record is not None and record.status == RUNNING:
                    record.status = ERROR
                    record.error = str(e)
                    record.message = "任务失败"
                    record.updated_at = _utc_now().isoformat()
        else:
            with self._lock:
                record = self._tasks.get(task_id)
                if record is not None and record.status == RUNNING:
                    record.status = DONE
                    record.result = _truncate_result(result)
                    record.progress_pct = 100.0
                    record.message = "任务完成"
                    record.updated_at = _utc_now().isoformat()
        finally:
            with self._lock:
                self._futures.pop(task_id, None)

    # ────────────────────────────────────────────────────────────
    #  查询 / 控制
    # ────────────────────────────────────────────────────────────

    def get_task(self, task_id: str) -> TaskRecord | None:
        """查询任务状态（访问时兜底清理过期任务）。"""
        self.cleanup_stale()
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self) -> list[TaskRecord]:
        """列出所有任务（访问时兜底清理过期任务）。"""
        self.cleanup_stale()
        with self._lock:
            return list(self._tasks.values())

    def cancel_task(self, task_id: str) -> bool:
        """取消任务。

        - 未启动（pending）: future.cancel() 直接取消。
        - 运行中: 设置协作取消标记；任务完成后标记为 cancelled，结果丢弃。
        - 已终止的任务返回 False。
        """
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status in TERMINAL_STATES:
                return False
            if record.status == PENDING:
                future = self._futures.pop(task_id, None)
                if future is not None and future.cancel():
                    record.status = CANCELLED
                    record.message = "任务已取消"
                    record.updated_at = _utc_now().isoformat()
                    return True
                # future 已开始执行（竞态）→ 按运行中处理
            record.cancel_requested = True
            record.status = CANCELLED
            record.message = "任务取消已请求（运行中任务完成后标记取消）"
            record.updated_at = _utc_now().isoformat()
            return True

    def update_progress(self, task_id: str, progress_pct: float, message: str = "") -> bool:
        """任务内更新进度（供长期任务回调使用）。"""
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None or record.status != RUNNING:
                return False
            record.progress_pct = max(0.0, min(100.0, float(progress_pct)))
            if message:
                record.message = message
            record.updated_at = _utc_now().isoformat()
            return True

    def pending_count(self) -> int:
        """当前排队（pending）任务数。"""
        with self._lock:
            return sum(1 for r in self._tasks.values() if r.status == PENDING)

    def cleanup_stale(self) -> int:
        """清理超过 TASK_CLEANUP_AGE 的终止任务及其 future。返回清理数。"""
        now = _utc_now()
        stale_ids: list[str] = []
        with self._lock:
            for tid, rec in list(self._tasks.items()):
                if rec.status not in TERMINAL_STATES:
                    continue
                try:
                    updated = datetime.fromisoformat(rec.updated_at)
                    if (now - updated).total_seconds() > TASK_CLEANUP_AGE:
                        stale_ids.append(tid)
                except (ValueError, TypeError):
                    continue
            for tid in stale_ids:
                del self._tasks[tid]
                self._futures.pop(tid, None)
        return len(stale_ids)

    def shutdown(self, timeout: float | None = None) -> None:
        """有界关闭：不再接受新任务，等待运行中任务最多 timeout 秒。

        - pending 任务通过 cancel_futures 取消
        - 运行中任务等待最多 timeout 秒，超时后放弃等待（线程为守护线程，不阻塞退出）
        """
        wait_seconds = self._shutdown_timeout if timeout is None else timeout
        with self._lock:
            self._closed = True
            futures = list(self._futures.values())
        self._stop_watchdog.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
        if futures:
            try:
                wait(futures, timeout=wait_seconds)
            except Exception:
                pass


# 全局单例
_task_manager: BackgroundTaskManager | None = None


def get_task_manager() -> BackgroundTaskManager:
    """获取全局 BackgroundTaskManager 单例。"""
    global _task_manager
    if _task_manager is None:
        _task_manager = BackgroundTaskManager()
    return _task_manager


def reset_task_manager() -> None:
    """重置全局单例（测试用）。已存在的管理器会被有界关闭。"""
    global _task_manager
    old, _task_manager = _task_manager, None
    if old is not None:
        old.shutdown(timeout=0.0)
