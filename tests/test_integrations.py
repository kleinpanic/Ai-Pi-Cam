import sys
from pathlib import Path

import pytest

from ai_pi_cam.config.settings import Settings


def _default_settings():
    return Settings()


def test_notifier_imports_on_host():
    from ai_pi_cam.integrations import Notifier  # noqa: F401


def test_cloud_imports_on_host():
    from ai_pi_cam.integrations import CloudUploader  # noqa: F401


def test_gpio_imports_on_host():
    from ai_pi_cam.integrations import GpioTrigger  # noqa: F401


def test_notifier_inert_no_side_effect():
    from ai_pi_cam.integrations import Notifier
    sys.modules.pop("smtplib", None)
    settings = _default_settings()
    result = Notifier.notify("person", "/tmp/snap.jpg", settings)
    assert result is None
    assert "smtplib" not in sys.modules


def test_cloud_inert_no_side_effect():
    from ai_pi_cam.integrations import CloudUploader
    sys.modules.pop("requests", None)
    settings = _default_settings()
    result = CloudUploader.upload("/tmp/snap.jpg", settings)
    assert result is None
    assert "requests" not in sys.modules


def test_gpio_inert_no_side_effect():
    from ai_pi_cam.integrations import GpioTrigger
    sys.modules.pop("RPi", None)
    sys.modules.pop("RPi.GPIO", None)
    settings = _default_settings()
    result = GpioTrigger.trigger("person", settings)
    assert result is None
    assert "RPi" not in sys.modules
    assert "RPi.GPIO" not in sys.modules


def test_env_example_no_secrets():
    env_path = Path(__file__).parent.parent / ".env.example"
    lines = env_path.read_text().splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert not stripped.startswith(("NOTIFY_", "CLOUD_", "GPIO_")), (
            f".env.example has an uncommented secret var assignment: {line!r}"
        )
