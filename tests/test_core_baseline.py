from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from quant.core import config as core_config
from quant.core.config import ProjectConfig
from quant.core.logging import setup_logging


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def test_project_paths_are_root_relative() -> None:
    config = ProjectConfig()

    assert config.project_root == PROJECT_ROOT
    assert config.root_venv == PROJECT_ROOT / ".venv"
    assert config.tradingagents_venv == PROJECT_ROOT / "TradingAgents-main" / ".venv"
    assert config.data_cache_dir == PROJECT_ROOT / "data_cache"


def test_quant_core_import_is_side_effect_free(tmp_path: Path) -> None:
    """Importing quant.core must not configure logging or create log files."""
    isolated_root = tmp_path / "project"
    isolated_root.mkdir()
    shutil.copytree(
        PROJECT_ROOT / "quant",
        isolated_root / "quant",
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(isolated_root)
    result = subprocess.run(
        [
            PYTHON,
            "-c",
            (
                "import logging, sys; import quant.core; "
                "assert logging.getLogger('quant').handlers == []; "
                "assert 'quant.core.data_provider' not in sys.modules"
            ),
        ],
        cwd=isolated_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout == ""
    assert result.stderr == ""
    assert not (isolated_root / "logs").exists()


def test_setup_logging_closes_removed_handlers(tmp_path: Path) -> None:
    setup_logging(log_dir=tmp_path / "logs", console=False, file_output=True)
    root = logging.getLogger("quant")
    old_handler = root.handlers[0]

    setup_logging(log_dir=tmp_path / "other-logs", console=False, file_output=False)

    assert old_handler not in root.handlers
    assert old_handler.stream is None


def test_get_python_prefers_root_venv(tmp_path: Path) -> None:
    python = tmp_path / ".venv" / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True)
    python.touch()

    config = ProjectConfig(project_root=tmp_path)

    assert Path(config.get_python()) == python


def test_get_python_uses_tradingagents_venv_second(tmp_path: Path) -> None:
    python = tmp_path / "TradingAgents-main" / ".venv" / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True)
    python.touch()

    config = ProjectConfig(project_root=tmp_path)

    assert Path(config.get_python()) == python


def test_get_python_uses_current_interpreter_when_core_deps_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_config.sys, "executable", "/current/python")
    monkeypatch.setattr(core_config, "import_module", lambda _name: object())

    assert ProjectConfig(project_root=tmp_path).get_python() == "/current/python"


def test_get_python_reports_missing_core_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_config.sys, "executable", "/current/python")
    def import_dependency(name: str) -> object:
        if name == "pandas":
            raise ImportError(name)
        return object()

    monkeypatch.setattr(core_config, "import_module", import_dependency)

    with pytest.raises(RuntimeError, match="pandas"):
        ProjectConfig(project_root=tmp_path).get_python()


def test_compatibility_exports_include_get_python() -> None:
    import backend.app.config as backend_config
    import project_config

    assert callable(backend_config.get_python)
    assert callable(project_config.get_python)
    assert backend_config.PROJECT_ROOT == project_config.PROJECT_ROOT
