"""Entry point for AIRCTRL — Touchless AI Air Mouse."""

from src.app import AirCtrlApp


def main() -> None:
    """Launch the AIRCTRL desktop dashboard."""
    app = AirCtrlApp()
    app.mainloop()


if __name__ == "__main__":
    main()
