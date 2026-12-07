import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// A short message in a coloured box: kind is "warn", "error" or "info". Hidden when there is no text.
Rectangle {
    id: note
    property string kind: "info"
    property alias text: label.text
    Layout.fillWidth: true
    visible: label.text !== ""
    radius: Theme.radius
    color: kind === "warn" ? Theme.warnBg : (kind === "error" ? Theme.errorBg : Theme.stripe)
    border.color: kind === "warn" ? Theme.warnText : (kind === "error" ? Theme.errorText : Theme.border)
    implicitHeight: label.implicitHeight + 16
    Label {
        id: label
        anchors.fill: parent
        anchors.margins: 8
        wrapMode: Text.WordWrap
        font.pixelSize: Theme.fontSize - 1
        color: note.kind === "warn" ? Theme.warnText : (note.kind === "error" ? Theme.errorText : Theme.muted)
    }
}
