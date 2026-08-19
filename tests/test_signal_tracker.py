from __future__ import annotations

import json

import pandas as pd

import signal_tracker


def test_settle_persists_stale_status_without_resolved_entries(
    tmp_path, monkeypatch
) -> None:
    tracker_path = tmp_path / "signal_tracker.json"
    tracker_path.write_text(
        json.dumps(
            {
                "entries": [
                    {"date": "2026-08-05", "top": [], "status": "pending"}
                ]
            }
        ),
        encoding="utf-8",
    )
    cached = pd.DataFrame(
        {"code": ["000001"], "date": [pd.Timestamp("2026-08-06")], "close": [10.0]}
    )
    monkeypatch.setattr(signal_tracker, "TRACKER_PATH", str(tracker_path))
    monkeypatch.setattr(signal_tracker, "_load_parquet", lambda: cached)

    signal_tracker.settle()

    saved = json.loads(tracker_path.read_text(encoding="utf-8"))
    assert saved["entries"][0]["status"] == "stale"
