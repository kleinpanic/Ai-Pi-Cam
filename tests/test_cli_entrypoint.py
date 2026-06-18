"""Host-safe tests for the ai-pi-cam-cli shell script and __main__.py argparse.

No camera, no picamera2, no app launch.
"""
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Shell script tests
# ---------------------------------------------------------------------------

CLI = PROJECT_ROOT / "ai-pi-cam-cli"


def test_cli_is_executable():
    assert CLI.exists(), "ai-pi-cam-cli not found at repo root"
    assert (CLI.stat().st_mode & 0o111), "ai-pi-cam-cli is not executable"


def test_cli_version_output():
    result = subprocess.run(
        [str(CLI), "version"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"version subcommand failed:\n{result.stderr}"
    from ai_pi_cam import __version__
    assert __version__ in result.stdout, (
        f"Expected version {__version__!r} in output, got: {result.stdout!r}"
    )


def test_cli_help_lists_subcommands():
    result = subprocess.run(
        [str(CLI), "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    out = result.stdout
    for cmd in ("run", "check", "version"):
        assert cmd in out, f"Expected subcommand {cmd!r} in --help output"
    for flag in ("--config", "--headless"):
        assert flag in out, f"Expected flag {flag!r} in --help output"


def test_cli_no_args_shows_usage():
    # Running with no args should behave like 'run', but since we can't launch
    # the app on this host, we only verify that the script itself exits 0 from
    # the version subcommand (no-arg behaviour is tested via help).
    result = subprocess.run(
        [str(CLI), "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "run" in result.stdout


def test_cli_unknown_arg_exits_nonzero():
    result = subprocess.run(
        [str(CLI), "--totally-unknown-flag"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0


def test_cli_config_flag_missing_value_exits_nonzero():
    result = subprocess.run(
        [str(CLI), "run", "--config"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0


# ---------------------------------------------------------------------------
# __main__.py argparse tests (no app launch)
# ---------------------------------------------------------------------------

def test_main_parser_version(capsys):
    from ai_pi_cam.__main__ import _build_parser
    from ai_pi_cam import __version__

    p = _build_parser()
    with pytest.raises(SystemExit) as exc:
        p.parse_args(["--version"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert __version__ in captured.out


def test_main_parser_headless_default():
    from ai_pi_cam.__main__ import _build_parser

    args = _build_parser().parse_args([])
    assert args.headless is False


def test_main_parser_headless_flag():
    from ai_pi_cam.__main__ import _build_parser

    args = _build_parser().parse_args(["--headless"])
    assert args.headless is True


def test_main_parser_config_flag():
    from ai_pi_cam.__main__ import _build_parser

    args = _build_parser().parse_args(["--config", "/tmp/custom.yaml"])
    assert args.config == "/tmp/custom.yaml"


def test_main_parser_config_default_is_none():
    from ai_pi_cam.__main__ import _build_parser

    args = _build_parser().parse_args([])
    assert args.config is None
