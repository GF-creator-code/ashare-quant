"""Journal service (P6) — structured decision log statistics and records.

Reads/writes ``decisions.json`` atomically (temp file + ``os.replace`` under a
cross-process lock) and returns typed
:class:`~quant.services.models.JournalStats` / ``DecisionRecord`` values.
Reuses :mod:`p6_decision_journal` only for review logic; never parses stdout.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Optional

import numpy as np

from quant.core.config import get_config
from quant.core.logging import get_logger

from .models import DecisionRecord, JournalStats
from .persist import atomic_write_json, read_json

logger = get_logger(__name__)
cfg = get_config()


class JournalServiceError(RuntimeError):
    """Journal operation failed."""


class JournalService:
    """Decision journal: stats, listing, recording, review."""

    def __init__(
        self,
        *,
        decisions_path: Optional[str] = None,
    ) -> None:
        self._decisions_path = decisions_path

    @property
    def decisions_path(self) -> str:
        if self._decisions_path is not None:
            return self._decisions_path
        return str(cfg.decisions_path)

    # ── 读取 / 写入 ──

    def load_decisions(self) -> list[dict[str, Any]]:
        payload = read_json(self.decisions_path, default=[])
        if not isinstance(payload, list):
            logger.warning("decisions.json 不是列表, 按空日志处理")
            return []
        return [dict(item) for item in payload if isinstance(item, dict)]

    def save_decisions(self, decisions: list[dict[str, Any]]) -> None:
        atomic_write_json(self.decisions_path, decisions)

    def list_decisions(
        self,
        code: str = "",
        signal: str = "",
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Filtered, sorted, paged decision list (journal-compatible shape)."""
        decisions = self.load_decisions()
        if code:
            decisions = [d for d in decisions if str(d.get("code", "")) == str(code)]
        if signal:
            decisions = [
                d for d in decisions if str(d.get("signal", "")).upper() == str(signal).upper()
            ]
        decisions.sort(key=lambda d: str(d.get("date", "")), reverse=True)
        total = len(decisions)
        reviewed = sum(1 for d in decisions if d.get("was_correct") is not None)
        page = decisions[offset:offset + limit]
        return {
            "decisions": page,
            "total": total,
            "reviewed": reviewed,
            "pending": total - reviewed,
        }

    # ── 记录 ──

    def record(self, decision: DecisionRecord) -> DecisionRecord:
        """Persist one decision atomically (upsert by id)."""
        entry = decision.to_dict()
        if not entry.get("id"):
            entry["id"] = (
                f"{entry['code']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            decision.id = entry["id"]
        entry.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
        decisions = self.load_decisions()
        existing_idx = next(
            (i for i, d in enumerate(decisions) if d.get("id") == entry["id"]), None
        )
        if existing_idx is not None:
            decisions[existing_idx] = entry
        else:
            decisions.append(entry)
        self.save_decisions(decisions)
        return decision

    def record_dict(self, payload: dict[str, Any]) -> DecisionRecord:
        """Build and persist a DecisionRecord from a mapping."""
        return self.record(DecisionRecord.from_dict(payload))

    # ── 回看 ──

    def review(self, code: str, decision_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Review a past decision against the current price (network).

        Returns the updated decision dict, or ``None`` when the decision is
        missing or the price cannot be fetched.  Never marks ``was_correct``
        on failure — the record is left untouched.
        """
        try:
            import p6_decision_journal as p6
        except ImportError as exc:  # pragma: no cover
            raise JournalServiceError(f"p6_decision_journal 不可用: {exc}") from exc

        decisions = self.load_decisions()
        if not decisions:
            return None
        if decision_id:
            target = next((d for d in decisions if d.get("id") == decision_id), None)
        else:
            entries = [d for d in decisions if str(d.get("code", "")) == str(code)]
            unreviewed = [d for d in entries if d.get("was_correct") is None]
            target = unreviewed[-1] if unreviewed else (entries[-1] if entries else None)
        if target is None:
            return None

        try:
            reviewed = p6.review_decision(code=str(code), decision_id=str(target["id"]))
        except Exception as exc:
            logger.warning("review failed for %s: %s", target.get("id"), exc)
            return None
        if not reviewed:
            return None
        # review_decision already persisted via p6's own writer; re-read to
        # return the canonical state.
        return next(
            (d for d in self.load_decisions() if d.get("id") == target["id"]),
            reviewed,
        )

    # ── 统计 ──

    def stats(self) -> JournalStats:
        """Aggregate accuracy statistics (pure computation, no side effects)."""
        decisions = self.load_decisions()
        reviewed = [d for d in decisions if d.get("was_correct") is not None]
        total = len(decisions)
        reviewed_n = len(reviewed)
        correct = sum(1 for d in reviewed if d["was_correct"])
        accuracy = correct / reviewed_n if reviewed_n else 0.0

        by_signal: dict[str, dict[str, Any]] = {}
        for signal_name in ("BUY", "SELL", "HOLD"):
            subset = [d for d in reviewed if str(d.get("signal", "")).upper() == signal_name]
            if not subset:
                continue
            correct_n = sum(1 for d in subset if d["was_correct"])
            pnl_values = [d.get("pnl_pct", 0) for d in subset if isinstance(d.get("pnl_pct"), (int, float))]
            conf_values = [
                d.get("confidence", 5) for d in subset
                if isinstance(d.get("confidence"), (int, float))
            ]
            by_signal[signal_name] = {
                "n": len(subset),
                "accuracy": round(correct_n / len(subset), 3),
                "avg_pnl_pct": round(float(np.mean(pnl_values)), 2) if pnl_values else 0.0,
                "avg_confidence": round(float(np.mean(conf_values)), 1) if conf_values else 0.0,
            }

        high_conf = [d for d in reviewed if _as_int(d.get("confidence")) >= 7]
        low_conf = [d for d in reviewed if _as_int(d.get("confidence")) <= 4]
        high_acc = (
            sum(1 for d in high_conf if d["was_correct"]) / len(high_conf)
            if high_conf
            else None
        )
        low_acc = (
            sum(1 for d in low_conf if d["was_correct"]) / len(low_conf)
            if low_conf
            else None
        )

        calib_data = [
            (_as_int(d.get("confidence")), 1 if d["was_correct"] else 0)
            for d in reviewed
        ]
        calib_corr = 0.0
        if len(calib_data) >= 5:
            conf_vals = np.array([c[0] for c in calib_data], dtype=float)
            correct_vals = np.array([c[1] for c in calib_data], dtype=float)
            if conf_vals.std() > 0 and correct_vals.std() > 0:
                calib_corr = round(float(np.corrcoef(conf_vals, correct_vals)[0, 1]), 3)

        return JournalStats(
            total_decisions=total,
            reviewed=reviewed_n,
            pending=total - reviewed_n,
            overall_accuracy=round(accuracy, 3),
            by_signal=by_signal,
            high_confidence_accuracy=high_acc,
            low_confidence_accuracy=low_acc,
            calibration_corr=calib_corr,
            last_updated=datetime.now().isoformat(timespec="seconds"),
        )


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 5
