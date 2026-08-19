"""Validated, atomically persisted historical market-data storage."""

from __future__ import annotations

import json
import os
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from quant.data.domain import HistoricalRange, StockCode


SCHEMA_VERSION = 1
KEY_COLUMNS = ["code", "date"]


class HistoricalDataError(ValueError):
    """Base error for invalid historical data."""


class DuplicateHistoricalDataError(HistoricalDataError):
    """Raised when more than one row exists for a stock and trading date."""


class HistoricalDataStore:
    """Local parquet history with a JSON metadata sidecar.

    ``parquet_path`` can be either a parquet filename or a directory.  Passing
    a directory creates ``historical.parquet`` and ``metadata.json`` inside it.
    Writes use a unique temporary file in the destination directory followed by
    :func:`os.replace`, so readers never observe a partially written file.
    """

    schema_version = SCHEMA_VERSION

    def __init__(
        self,
        parquet_path: str | os.PathLike[str],
        metadata_path: str | os.PathLike[str] | None = None,
        *,
        source: str = "akshare",
        adjustment: str = "qfq",
    ) -> None:
        candidate = Path(parquet_path)
        if metadata_path is None and (
            candidate.exists() and candidate.is_dir() or candidate.suffix == ""
        ):
            candidate = candidate / "historical.parquet"
            metadata_path = candidate.parent / "metadata.json"
        elif metadata_path is None:
            metadata_path = candidate.with_suffix(".meta.json")

        self.parquet_path = candidate
        self.metadata_path = Path(metadata_path)
        self.source = source
        self.adjustment = adjustment

    @property
    def data_path(self) -> Path:
        """Compatibility alias for :attr:`parquet_path`."""
        return self.parquet_path

    @property
    def meta_path(self) -> Path:
        """Compatibility alias for :attr:`metadata_path`."""
        return self.metadata_path

    @property
    def exists(self) -> bool:
        return self.parquet_path.exists()

    @staticmethod
    def _normalize_codes(values: pd.Series) -> pd.Series:
        normalized: list[str] = []
        for value in values:
            if pd.isna(value):
                raise HistoricalDataError("historical data contains a null stock code")
            try:
                normalized.append(str(StockCode(str(value))))
            except (TypeError, ValueError) as exc:
                raise HistoricalDataError(str(exc)) from exc
        return pd.Series(normalized, index=values.index, dtype="object")

    @classmethod
    def normalize_frame(cls, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a canonical copy with normalized codes and dates."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("historical data must be a pandas DataFrame")
        missing = [column for column in KEY_COLUMNS if column not in frame.columns]
        if missing:
            raise HistoricalDataError(
                f"historical data is missing required columns: {', '.join(missing)}"
            )

        result = frame.copy()
        result["code"] = cls._normalize_codes(result["code"])
        try:
            result["date"] = pd.to_datetime(
                result["date"], errors="raise", format="mixed"
            )
        except (TypeError, ValueError) as exc:
            raise HistoricalDataError("historical data contains an invalid date") from exc
        if result["date"].isna().any():
            raise HistoricalDataError("historical data contains a null date")

        # Daily bars have date semantics.  Normalizing prevents timestamps on the
        # same trading day from bypassing the uniqueness contract.
        if getattr(result["date"].dt, "tz", None) is not None:
            result["date"] = result["date"].dt.tz_localize(None)
        result["date"] = result["date"].dt.normalize()
        return result

    @classmethod
    def validate_uniqueness(cls, frame: pd.DataFrame) -> None:
        """Reject duplicate ``(code, date)`` keys after normalization."""
        canonical = cls.normalize_frame(frame)
        duplicate_mask = canonical.duplicated(KEY_COLUMNS, keep=False)
        if duplicate_mask.any():
            examples = (
                canonical.loc[duplicate_mask, KEY_COLUMNS]
                .drop_duplicates()
                .head(5)
            )
            keys = ", ".join(
                f"{row.code}/{row.date:%Y-%m-%d}"
                for row in examples.itertuples(index=False)
            )
            raise DuplicateHistoricalDataError(
                f"duplicate historical rows for code/date: {keys}"
            )

    def load(
        self,
        start_date: str | date | datetime | None = None,
        end_date: str | date | datetime | None = None,
        codes: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Load validated history, optionally filtered by date and stock code."""
        if not self.parquet_path.exists():
            raise FileNotFoundError(f"historical data does not exist: {self.parquet_path}")

        frame = self.normalize_frame(pd.read_parquet(self.parquet_path))
        self.validate_uniqueness(frame)

        if start_date is not None:
            frame = frame[frame["date"] >= pd.Timestamp(start_date).normalize()]
        if end_date is not None:
            frame = frame[frame["date"] <= pd.Timestamp(end_date).normalize()]
        if codes is not None:
            normalized_codes = {str(StockCode(str(code))) for code in codes}
            frame = frame[frame["code"].isin(normalized_codes)]

        return frame.sort_values(KEY_COLUMNS).reset_index(drop=True)

    def read_metadata(self) -> dict[str, Any]:
        """Read the metadata sidecar, returning an empty mapping if absent."""
        if not self.metadata_path.exists():
            return {}
        with self.metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if not isinstance(metadata, dict):
            raise HistoricalDataError("historical metadata must be a JSON object")
        return metadata

    def per_stock_freshness(
        self, codes: Iterable[str] | None = None
    ) -> dict[str, pd.Timestamp | None]:
        """Return each requested stock's latest locally stored trading date."""
        if isinstance(codes, str):
            requested = [str(StockCode(codes))]
        elif codes is not None:
            requested = [str(StockCode(str(code))) for code in codes]
        else:
            requested = None
        if not self.exists:
            return {code: None for code in (requested or [])}

        frame = self.load(codes=requested)
        latest = frame.groupby("code", sort=True)["date"].max().to_dict()
        if requested is None:
            return latest
        return {code: latest.get(code) for code in requested}

    def freshness(
        self, codes: Iterable[str] | None = None
    ) -> dict[str, pd.Timestamp | None]:
        """Alias for :meth:`per_stock_freshness`."""
        return self.per_stock_freshness(codes)

    def last_date(self, code: str) -> pd.Timestamp | None:
        """Return the latest stored date for one stock, if present."""
        normalized = str(StockCode(code))
        return self.per_stock_freshness([normalized])[normalized]

    @staticmethod
    def _stock_ranges(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
        ranges: dict[str, dict[str, Any]] = {}
        for code, group in frame.groupby("code", sort=True):
            date_values = group["date"]
            item = HistoricalRange(
                start_date=date_values.min().date().isoformat(),
                end_date=date_values.max().date().isoformat(),
                rows=int(len(group)),
            )
            ranges[str(code)] = item.to_dict()
        return ranges

    def _metadata_for(
        self,
        frame: pd.DataFrame,
        *,
        names: Mapping[str, str] | None,
        source: str | None,
        adjustment: str | None,
        failed_codes: Iterable[str] | None,
        extra_metadata: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        stock_ranges = self._stock_ranges(frame)
        metadata: dict[str, Any] = {
            "schema_version": self.schema_version,
            "stock_ranges": stock_ranges,
            "source": source if source is not None else self.source,
            "adjustment": adjustment if adjustment is not None else self.adjustment,
            "failed_codes": [
                str(StockCode(str(code))) for code in (failed_codes or [])
            ],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "n_stocks": len(stock_ranges),
            "n_rows": int(len(frame)),
        }
        if stock_ranges:
            metadata["date_range"] = [
                min(item["start_date"] for item in stock_ranges.values()),
                max(item["end_date"] for item in stock_ranges.values()),
            ]
        else:
            metadata["date_range"] = [None, None]
        # names 是"富集映射": 传入时与既有名单合并 (增量 upsert 不应覆盖
        # 先前所有股票的名称), 未传时保留既有名单, 避免整表重建后名称丢失。
        prior_names: dict[str, str] = {}
        try:
            prior = self.read_metadata()
            prior_map = prior.get("names")
            if isinstance(prior_map, dict):
                prior_names = {str(k): str(v) for k, v in prior_map.items()}
        except Exception:
            prior_names = {}
        if names is not None:
            merged = dict(prior_names)
            merged.update(
                {str(StockCode(str(code))): str(name) for code, name in names.items()}
            )
            metadata["names"] = merged
        elif prior_names:
            metadata["names"] = dict(prior_names)
        if extra_metadata:
            reserved = {
                "schema_version", "stock_ranges", "source", "adjustment",
                "failed_codes", "generated_at", "names",
            }
            metadata.update(
                {key: value for key, value in extra_metadata.items() if key not in reserved}
            )
        return metadata

    @staticmethod
    def _temporary_path(destination: Path) -> Path:
        return destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"

    @classmethod
    def _atomic_write_parquet(cls, frame: pd.DataFrame, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = cls._temporary_path(destination)
        try:
            frame.to_parquet(temporary, index=False, compression="zstd")
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def _atomic_write_json(cls, payload: Mapping[str, Any], destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = cls._temporary_path(destination)
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    def save(
        self,
        frame: pd.DataFrame,
        *,
        names: Mapping[str, str] | None = None,
        source: str | None = None,
        adjustment: str | None = None,
        failed_codes: Iterable[str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Validate and atomically replace the stored dataset and metadata."""
        canonical = self.normalize_frame(frame)
        self.validate_uniqueness(canonical)
        canonical = canonical.sort_values(KEY_COLUMNS).reset_index(drop=True)
        metadata = self._metadata_for(
            canonical,
            names=names,
            source=source,
            adjustment=adjustment,
            failed_codes=failed_codes,
            extra_metadata=extra_metadata,
        )
        self._atomic_write_parquet(canonical, self.parquet_path)
        self._atomic_write_json(metadata, self.metadata_path)
        return canonical

    def upsert(
        self,
        frame: pd.DataFrame,
        *,
        names: Mapping[str, str] | None = None,
        source: str | None = None,
        adjustment: str | None = None,
        failed_codes: Iterable[str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Insert rows and replace existing rows with the same code/date key.

        Duplicate keys *within* ``frame`` are rejected because their precedence
        would be ambiguous.  A key shared by existing and incoming data is
        replaced by the incoming row.
        """
        incoming = self.normalize_frame(frame)
        self.validate_uniqueness(incoming)

        if self.exists:
            existing = self.load()
            incoming_keys = pd.MultiIndex.from_frame(incoming[KEY_COLUMNS])
            existing_keys = pd.MultiIndex.from_frame(existing[KEY_COLUMNS])
            existing = existing.loc[~existing_keys.isin(incoming_keys)]
            combined = pd.concat([existing, incoming], ignore_index=True, sort=False)
        else:
            combined = incoming

        if names is None and self.metadata_path.exists():
            previous_names = self.read_metadata().get("names")
            if isinstance(previous_names, dict):
                names = previous_names
        return self.save(
            combined,
            names=names,
            source=source,
            adjustment=adjustment,
            failed_codes=failed_codes,
            extra_metadata=extra_metadata,
        )
