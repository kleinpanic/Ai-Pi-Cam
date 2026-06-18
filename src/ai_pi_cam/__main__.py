import argparse
import dataclasses
import os

from . import __version__
from .config.settings import Settings
from .app import App


def _build_parser():
    p = argparse.ArgumentParser(
        prog="python -m ai_pi_cam",
        description="Ai-Pi-Cam — TFLite object detection appliance",
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"ai-pi-cam {__version__}",
    )
    p.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help="Path to config YAML (overrides AIPICAM_CONFIG env; default: config/config.yaml)",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Suppress native display window; web stream continues",
    )
    return p


def main(argv=None):
    args = _build_parser().parse_args(argv)

    if args.config:
        os.environ["AIPICAM_CONFIG"] = args.config

    config_path = os.environ.get("AIPICAM_CONFIG", "config/config.yaml")
    settings = Settings.from_yaml(config_path)

    if args.headless:
        settings = dataclasses.replace(settings, headless=True)

    app = App(settings)
    try:
        app.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
