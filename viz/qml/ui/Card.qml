import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// A titled panel. Put the content inside it.
Rectangle {
    id: card
    default property alias content: body.data
    property string title: ""
    Layout.fillWidth: true
    color: Theme.surface
    border.color: Theme.border
    radius: Theme.radius
    implicitHeight: column.implicitHeight + 2 * Theme.pad

    ColumnLayout {
        id: column
        anchors.fill: parent
        anchors.margins: Theme.pad
        spacing: Theme.spacing
        Label {
            text: card.title
            font.bold: true
            font.pixelSize: Theme.headingSize
            color: Theme.text
            visible: card.title !== ""
        }
        ColumnLayout {
            id: body
            Layout.fillWidth: true
            spacing: Theme.spacing
        }
    }
}
