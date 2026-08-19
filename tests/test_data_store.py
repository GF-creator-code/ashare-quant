from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from quant.data import (
    DuplicateHistoricalDataError,
    HistoricalDataStore,
    StockCode,
    normalize_stock_code,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("600000", "600000"),
        ("sh600000", "600000"),
        ("SZ000001", "000001"),
        ("bj430047", "430047"),
        ("  sh600000  ", "600000"),
    ],
)
def test_stock_code_normalizes_exchange_prefixes(raw: str, expected: str) -> None:
    assert StockCode(raw) == expected
    assert normalize_stock_code(raw) == expected


@pytest.mark.parametrize("raw", ["", "60000", "6000000", "xx600000", "60000A"])
def test_stock_code_rejects_values_other_than_six_digits(raw: str) -> None:
    with pytest.raises(ValueError):
        StockCode(raw)


def make_store(tmp_path: Path) -> HistoricalDataStore:
    return HistoricalDataStore(
        tmp_path / "daily.parquet",
        tmp_path / "daily.json",
        source="unit-test",
        adjustment="qfq",
    )


def test_store_rejects_duplicate_code_date_rows(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    duplicate = pd.DataFrame(
        {
            "code": ["sh600000", "600000"],
            "date": ["2026-07-29", "2026-07-29 15:00:00"],
            "close": [10.0, 11.0],
        }
    )

    with pytest.raises(DuplicateHistoricalDataError, match="600000/2026-07-29"):
        store.save(duplicate)


def test_upsert_replaces_same_code_date_and_writes_metadata_atomically(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    store.save(
        pd.DataFrame(
            {
                "code": ["sh600000", "sz000001"],
                "date": ["2026-07-29", "2026-07-29"],
                "close": [10.0, 20.0],
            }
        ),
        names={"600000": "浦发银行", "000001": "平安银行"},
    )

    result = store.upsert(
        pd.DataFrame(
            {
                "code": ["600000", "600000"],
                "date": ["2026-07-29", "2026-07-30"],
                "close": [12.0, 13.0],
            }
        ),
        failed_codes=["bj430047"],
    )

    assert len(result) == 3
    replacement = result[
        (result["code"] == "600000")
        & (result["date"] == pd.Timestamp("2026-07-29"))
    ]
    assert replacement["close"].tolist() == [12.0]
    assert not result.duplicated(["code", "date"]).any()

    metadata = store.read_metadata()
    assert metadata["schema_version"] == store.schema_version
    assert metadata["source"] == "unit-test"
    assert metadata["adjustment"] == "qfq"
    assert metadata["failed_codes"] == ["430047"]
    assert metadata["names"]["600000"] == "浦发银行"
    assert metadata["stock_ranges"]["600000"] == {
        "start_date": "2026-07-29",
        "end_date": "2026-07-30",
        "rows": 2,
    }


def test_names_merge_incrementally_never_overwrite(tmp_path: Path) -> None:
    """增量 upsert 传入部分 names 时, 必须与既有名单合并而非整体覆盖。

    回归: _metadata_for 曾直接替换 names 映射, 补充 2 只非成分股时
    把缓存里原有 300 只股票的名称全部冲掉。
    """
    store = make_store(tmp_path)
    store.save(
        pd.DataFrame(
            {
                "code": ["600000", "000001", "002155"],
                "date": ["2026-07-29"] * 3,
                "close": [10.0, 20.0, 30.0],
            }
        ),
        names={"600000": "浦发银行", "000001": "平安银行"},
    )

    # 增量补充第 3 只的名称 (只带该只的映射)
    store.upsert(
        pd.DataFrame(
            {"code": ["002155"], "date": ["2026-07-30"], "close": [31.0]}
        ),
        names={"002155": "湖南黄金"},
    )

    metadata = store.read_metadata()
    assert metadata["names"] == {
        "600000": "浦发银行",
        "000001": "平安银行",
        "002155": "湖南黄金",
    }

    # 不传 names 时既有名单必须原样保留
    store.upsert(
        pd.DataFrame(
            {"code": ["600000"], "date": ["2026-07-31"], "close": [11.0]}
        )
    )
    assert store.read_metadata()["names"] == metadata["names"]
    assert metadata["generated_at"]
    assert list(tmp_path.glob(".*.tmp")) == []


def test_freshness_is_computed_independently_for_each_stock(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.save(
        pd.DataFrame(
            {
                "code": ["600000", "600000", "000001"],
                "date": ["2026-07-29", "2026-07-30", "2026-07-28"],
                "close": [10.0, 10.5, 20.0],
            }
        )
    )

    freshness = store.per_stock_freshness(
        ["sh600000", "sz000001", "bj430047"]
    )

    assert freshness == {
        "600000": pd.Timestamp("2026-07-30"),
        "000001": pd.Timestamp("2026-07-28"),
        "430047": None,
    }


def test_legacy_data_engine_loader_uses_historical_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import data_engine

    parquet_path = tmp_path / "legacy.parquet"
    metadata_path = tmp_path / "legacy.json"
    monkeypatch.setattr(data_engine, "PARQUET_PATH", str(parquet_path))
    monkeypatch.setattr(data_engine, "META_PATH", str(metadata_path))

    store = data_engine.get_historical_store()
    store.save(
        pd.DataFrame(
            {
                "code": ["sh600000", "600000", "sz000001"],
                "date": ["2026-07-28", "2026-07-29", "2026-07-29"],
                "close": [10.0, 10.5, 20.0],
            }
        )
    )

    loaded = data_engine.load_cached_data(codes=["sh600000"], min_days=1)

    assert list(loaded) == ["600000"]
    assert loaded["600000"]["close"].tolist() == [10.0, 10.5]
