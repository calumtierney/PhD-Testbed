"""`python -m viz.qt`: open the plan-review window."""
import sys

from PySide6.QtWidgets import QApplication

from viz.qt.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
