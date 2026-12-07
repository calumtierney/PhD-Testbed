"""`python -m viz.qml`: open the plan-review window (Qt Quick)."""
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle

from viz.qml.backend import ReviewBackend

UI_DIR = Path(__file__).resolve().parent / "ui"
MAIN_QML = UI_DIR / "Main.qml"


def create_engine(log_dir=None, main_qml: Optional[Path] = None):
    """The QML engine with the backend and the figure provider registered, and `Main.qml` loaded. Returns (engine, backend). The caller owns the
    `QGuiApplication` (tests make their own). The "Basic" style is chosen so that the look comes from `ui/Theme.qml`, not the platform."""
    if QQuickStyle.name() != "Basic":   # once per process: Qt refuses a change after Controls have loaded
        QQuickStyle.setStyle("Basic")
    engine = QQmlApplicationEngine()
    backend = ReviewBackend(log_dir=log_dir)
    backend.setParent(engine)   # the engine owns it: Python must not free it while QML bindings still read it (they would see null)
    engine.addImageProvider("figures", backend.images)
    engine.rootContext().setContextProperty("pythonBackend", backend)   # Main.qml prefers it to its design-time mock
    engine.load(QUrl.fromLocalFile(str(main_qml or MAIN_QML)))
    return engine, backend


def main() -> int:
    app = QGuiApplication(sys.argv)
    engine, backend = create_engine()
    if not engine.rootObjects():
        print("The QML interface did not load; the messages above say why.", file=sys.stderr)
        return 1
    app.aboutToQuit.connect(backend.shutdown)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
