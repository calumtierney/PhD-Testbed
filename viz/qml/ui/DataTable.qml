import QtQuick
import QtQuick.Controls

// A table of text from a Python TableModel (headers and rows). If the model has an editable column its cells are text fields.
Item {
    id: root
    property var dataModel
    implicitHeight: 220

    HorizontalHeaderView {
        id: header
        syncView: table
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        clip: true
        delegate: Rectangle {
            implicitHeight: 32
            implicitWidth: 80
            color: Theme.headerBg
            border.color: Theme.border
            Label {
                anchors.fill: parent
                anchors.leftMargin: 8
                anchors.rightMargin: 8
                verticalAlignment: Text.AlignVCenter
                text: model.display
                font.bold: true
                font.pixelSize: Theme.fontSize - 1
                color: Theme.text
                elide: Text.ElideRight
            }
        }
    }

    TableView {
        id: table
        objectName: "table"
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        model: root.dataModel
        columnWidthProvider: function (column) { return (root.dataModel && root.dataModel.columnWidth) ? root.dataModel.columnWidth(column) : 140 }
        ScrollBar.horizontal: ScrollBar { }
        ScrollBar.vertical: ScrollBar { }
        delegate: Rectangle {
            implicitHeight: 30
            implicitWidth: 80
            color: row % 2 === 1 ? Theme.stripe : Theme.surface
            border.color: Theme.border
            border.width: 0.5
            readonly property bool editable: !!root.dataModel && root.dataModel.editableColumn !== undefined && column === root.dataModel.editableColumn
            Label {
                visible: !parent.editable
                anchors.fill: parent
                anchors.leftMargin: 8
                anchors.rightMargin: 8
                verticalAlignment: Text.AlignVCenter
                text: model.display
                elide: Text.ElideRight
                font.pixelSize: Theme.fontSize - 1
                color: Theme.text
            }
            TextField {
                visible: parent.editable
                anchors.fill: parent
                anchors.margins: 2
                text: model.display
                font.pixelSize: Theme.fontSize - 1
                onEditingFinished: model.edit = text
            }
        }
        Connections {
            target: root.dataModel
            function onHeadersChanged() { table.forceLayout() }
        }
    }
}
