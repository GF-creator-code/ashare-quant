"""后台任务管理器可靠性测试（离线，无网络）。"""

from __future__ import annotations

import threading
import time

import pytest

import backend.app.tasks as tasks_mod
from backend.app.tasks import (
    BackgroundTaskManager,
    CANCELLED,
    DONE,
    ERROR,
    PENDING,
    RUNNING,
    TIMED_OUT,
    TaskQueueFullError,
)


def _wait_status(mgr: BackgroundTaskManager, task_id: str, status: str, timeout: float = 5.0) -> None:
    """轮询等待任务进入指定状态。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rec = mgr.get_task(task_id)
        if rec is not None and rec.status == status:
            return
        time.sleep(0.01)
    rec = mgr.get_task(task_id)
    raise AssertionError(f"任务 {task_id} 未在 {timeout}s 内进入 {status}（当前: {rec.status if rec else None}）")


@pytest.fixture
def manager():
    """每个测试独立的任务管理器（看门狗快速扫描）。"""
    mgr = BackgroundTaskManager(max_workers=1, watchdog_interval=0.02)
    yield mgr
    mgr.shutdown(timeout=0.5)


# ────────────────────────────────────────────────────────────────
#  状态机: pending → running → done / error
# ────────────────────────────────────────────────────────────────

def test_state_transition_pending_running_done(manager: BackgroundTaskManager) -> None:
    gate = threading.Event()

    def slow_fn():
        gate.wait(2.0)
        return {"ok": True}

    task_a = manager.create_task("training", slow_fn)
    _wait_status(manager, task_a, RUNNING)

    # 第二个任务排队（单 worker）
    task_b = manager.create_task("training", lambda: {"ok": False})
    assert manager.get_task(task_b).status == PENDING
    assert manager.pending_count() == 1

    gate.set()
    _wait_status(manager, task_a, DONE)
    assert manager.get_task(task_a).result == {"ok": True}
    assert manager.get_task(task_a).progress_pct == 100.0

    _wait_status(manager, task_b, DONE)
    assert manager.get_task(task_b).result == {"ok": False}


def test_state_transition_error(manager: BackgroundTaskManager) -> None:
    def boom():
        raise ValueError("boom")

    task_id = manager.create_task("training", boom)
    _wait_status(manager, task_id, ERROR)
    rec = manager.get_task(task_id)
    assert "boom" in (rec.error or "")
    assert rec.status == ERROR


def test_unknown_task_type_uses_default_timeout(manager: BackgroundTaskManager) -> None:
    task_id = manager.create_task("totally_unknown_type", lambda: 1)
    _wait_status(manager, task_id, DONE)
    assert manager.get_task(task_id).timeout_s == tasks_mod.TASK_TIMEOUT_DEFAULT


# ────────────────────────────────────────────────────────────────
#  超时 → timed_out
# ────────────────────────────────────────────────────────────────

def test_task_timeout_marks_timed_out(manager: BackgroundTaskManager, monkeypatch) -> None:
    monkeypatch.setitem(tasks_mod.TASK_TIMEOUTS, "training", 0.15)

    def slow_fn():
        time.sleep(2.0)
        return "late result"  # 结果应被丢弃

    task_id = manager.create_task("training", slow_fn)
    _wait_status(manager, task_id, TIMED_OUT, timeout=3.0)
    rec = manager.get_task(task_id)
    assert "超时" in (rec.message or "") or "超时" in (rec.error or "")
    # 超时后线程完成也不能覆盖状态/写入结果
    time.sleep(0.5)
    rec = manager.get_task(task_id)
    assert rec.status == TIMED_OUT
    assert rec.result is None


# ────────────────────────────────────────────────────────────────
#  队列上限 → TaskQueueFullError
# ────────────────────────────────────────────────────────────────

def test_queue_cap_rejects_when_too_many_pending(monkeypatch) -> None:
    mgr = BackgroundTaskManager(max_workers=1, max_pending=2, watchdog_interval=0.02)
    gate = threading.Event()

    def blocking():
        gate.wait(3.0)

    try:
        a = mgr.create_task("training", blocking)      # 运行中（占住唯一 worker）
        _wait_status(mgr, a, RUNNING)
        b = mgr.create_task("training", blocking)      # pending 1
        c = mgr.create_task("training", blocking)      # pending 2
        assert mgr.pending_count() == 2

        with pytest.raises(TaskQueueFullError):
            mgr.create_task("training", blocking)      # 超过上限 → 拒绝

        # 现有任务不受影响
        assert mgr.get_task(b).status == PENDING
        assert mgr.get_task(c).status == PENDING
    finally:
        gate.set()
        mgr.shutdown(timeout=0.5)


def test_queue_cap_counted_after_cleanup(manager: BackgroundTaskManager, monkeypatch) -> None:
    """队列满后，清理已完成任务可继续接受新任务。"""
    monkeypatch.setattr(tasks_mod, "TASK_CLEANUP_AGE", 0.05)
    mgr = BackgroundTaskManager(max_workers=1, max_pending=1, watchdog_interval=0.02)
    try:
        a = mgr.create_task("training", lambda: 1)     # 直接完成
        _wait_status(mgr, a, DONE)
        time.sleep(0.1)
        # pending=0（已完成任务不计入），可创建
        b = mgr.create_task("training", lambda: 2)
        assert b != a
    finally:
        mgr.shutdown(timeout=0.5)


# ────────────────────────────────────────────────────────────────
#  取消
# ────────────────────────────────────────────────────────────────

def test_cancel_pending_task(manager: BackgroundTaskManager) -> None:
    gate = threading.Event()

    def blocking():
        gate.wait(3.0)

    a = manager.create_task("training", blocking)
    _wait_status(manager, a, RUNNING)
    b = manager.create_task("training", blocking)      # pending
    assert manager.get_task(b).status == PENDING

    assert manager.cancel_task(b) is True
    assert manager.get_task(b).status == CANCELLED
    # 已取消任务不可重复取消
    assert manager.cancel_task(b) is False
    # 不存在的任务
    assert manager.cancel_task("nope") is False
    gate.set()


def test_cancel_running_task_cooperative(manager: BackgroundTaskManager) -> None:
    gate = threading.Event()
    finished = []

    def blocking():
        gate.wait(2.0)
        finished.append("ran")
        return "result"

    a = manager.create_task("training", blocking)
    _wait_status(manager, a, RUNNING)

    assert manager.cancel_task(a) is True
    assert manager.get_task(a).status == CANCELLED

    gate.set()
    time.sleep(0.3)
    rec = manager.get_task(a)
    # 运行中任务完成时不覆盖 cancelled 状态，结果丢弃
    assert rec.status == CANCELLED
    assert rec.result is None


# ────────────────────────────────────────────────────────────────
#  future 清理 / 结果只保留最新
# ────────────────────────────────────────────────────────────────

def test_completed_futures_are_cleaned(manager: BackgroundTaskManager) -> None:
    task_id = manager.create_task("training", lambda: 1)
    _wait_status(manager, task_id, DONE)
    with manager._lock:
        assert task_id not in manager._futures


def test_result_kept_latest_and_truncated(manager: BackgroundTaskManager, monkeypatch) -> None:
    monkeypatch.setattr(tasks_mod, "TASK_RESULT_MAX_BYTES", 50)
    big = "x" * 10_000
    task_id = manager.create_task("training", lambda: big)
    _wait_status(manager, task_id, DONE)
    rec = manager.get_task(task_id)
    assert isinstance(rec.result, str)
    assert len(rec.result) <= 50
    assert "truncated" in rec.result


# ────────────────────────────────────────────────────────────────
#  cleanup_stale（周期 + 访问兜底）
# ────────────────────────────────────────────────────────────────

def test_cleanup_stale_removes_old_done_tasks(manager: BackgroundTaskManager, monkeypatch) -> None:
    monkeypatch.setattr(tasks_mod, "TASK_CLEANUP_AGE", 0.05)
    task_id = manager.create_task("training", lambda: 1)
    _wait_status(manager, task_id, DONE)
    time.sleep(0.1)
    # 看门狗周期清理
    deadline = time.monotonic() + 2.0
    while manager.get_task(task_id) is not None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert manager.get_task(task_id) is None
    assert task_id not in manager.list_tasks()


def test_get_task_cleans_stale_on_access(monkeypatch) -> None:
    monkeypatch.setattr(tasks_mod, "TASK_CLEANUP_AGE", 0.05)
    mgr = BackgroundTaskManager(max_workers=1, watchdog_interval=1.0)  # 看门狗不干预
    try:
        task_id = mgr.create_task("training", lambda: 1)
        _wait_status(mgr, task_id, DONE)
        time.sleep(0.1)
        assert mgr.get_task(task_id) is None  # 访问时兜底清理
    finally:
        mgr.shutdown(timeout=0.5)


# ────────────────────────────────────────────────────────────────
#  有界关闭
# ────────────────────────────────────────────────────────────────

def test_shutdown_is_bounded(manager: BackgroundTaskManager) -> None:
    gate = threading.Event()

    def stuck():
        gate.wait(60.0)  # 永不结束（直到外部放开）

    task_id = manager.create_task("training", stuck)
    _wait_status(manager, task_id, RUNNING)

    start = time.monotonic()
    manager.shutdown(timeout=0.4)
    elapsed = time.monotonic() - start
    assert elapsed < 5.0, f"shutdown 阻塞 {elapsed:.2f}s，未实现有界关闭"
    assert manager._closed is True

    # 关闭后不再接受新任务
    with pytest.raises(RuntimeError):
        manager.create_task("training", lambda: 1)
    gate.set()


def test_reset_task_manager_singleton() -> None:
    tasks_mod.reset_task_manager()
    a = tasks_mod.get_task_manager()
    b = tasks_mod.get_task_manager()
    assert a is b
    tasks_mod.reset_task_manager()
    c = tasks_mod.get_task_manager()
    assert c is not a
