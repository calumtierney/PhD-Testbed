"""A table of strings for QML's `TableView`, and the figure pictures QML's `Image` asks for."""
import threading
from typing import Dict, List, Optional, Sequence

from PySide6.QtCore import Property, QAbstractTableModel, QModelIndex, Qt, Signal, Slot
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider


class TableModel(QAbstractTableModel):
    """Headers and rows of text. One column may be editable (a QML delegate sets `edit`), which is how the Scene tab's cluster names are changed.
    `columnWidth(c)` gives a width from the text in the column, so the header and the cells agree without QML measuring every cell."""

    headersChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._headers: List[str] = []
        self._rows: List[List[str]] = []
        self._editable: Optional[int] = None

    def set_table(self, headers: Sequence[str], rows: Sequence[Sequence[str]], editable_column: Optional[int] = None) -> None:
        self.beginResetModel()
        self._headers, self._rows, self._editable = list(headers), [list(r) for r in rows], editable_column
        self.endResetModel()
        self.headersChanged.emit()

    def rows(self) -> List[List[str]]:
        return [list(r) for r in self._rows]

    # -- QAbstractTableModel ------------------------------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._headers)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return None
        return self._rows[index.row()][index.column()]

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole) -> bool:
        if not index.isValid() or role != Qt.ItemDataRole.EditRole or index.column() != self._editable:
            return False
        self._rows[index.row()][index.column()] = str(value)
        self.dataChanged.emit(index, index, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole])
        return True

    def flags(self, index):
        base = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        return base | Qt.ItemFlag.ItemIsEditable if index.column() == self._editable else base

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal and 0 <= section < len(self._headers):
            return self._headers[section]
        return None

    def roleNames(self):
        return {Qt.ItemDataRole.DisplayRole: b"display", Qt.ItemDataRole.EditRole: b"edit"}

    # -- for QML ---------------------------------------------------------------------------------
    @Property("QStringList", notify=headersChanged)
    def headers(self):
        return self._headers

    @Property(int, notify=headersChanged)
    def editableColumn(self):
        return -1 if self._editable is None else self._editable

    @Slot(int, result=int)
    def columnWidth(self, column: int) -> int:
        if not 0 <= column < len(self._headers):
            return 0
        longest = max([len(self._headers[column])] + [len(r[column]) for r in self._rows])
        return int(min(max(8 * longest + 28, 64), 460))

    @Slot(int, int, result=str)
    def text(self, row: int, column: int) -> str:
        return self._rows[row][column] if 0 <= row < len(self._rows) and 0 <= column < len(self._headers) else ""


class FigureImageProvider(QQuickImageProvider):
    """Serves PNG bytes by name: `image://figures/<name>?rev=<n>` (the revision makes QML reload)."""

    def __init__(self):
        super().__init__(QQuickImageProvider.ImageType.Image)
        self._lock = threading.Lock()
        self._png: Dict[str, bytes] = {}

    def set_png(self, name: str, data: bytes) -> None:
        with self._lock:
            self._png[name] = data

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._png

    def requestImage(self, image_id, size, requested_size):
        with self._lock:
            data = self._png.get(str(image_id).split("?")[0])
        image = QImage.fromData(data, "PNG") if data else QImage(1, 1, QImage.Format.Format_ARGB32)
        return image
