import QtQuick
import QtQuick.Controls

// A tab in the interface's look: the selected tab is the surface it opens onto.
TabButton {
    id: control
    implicitHeight: 36
    font.pixelSize: Theme.fontSize
    contentItem: Text {
        text: control.text
        font: control.font
        color: control.checked ? Theme.accent : Theme.muted
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
    background: Rectangle {
        color: control.checked ? Theme.surface : (control.hovered ? Theme.stripe : Theme.headerBg)
        border.color: Theme.border
        Rectangle { visible: control.checked; anchors.top: parent.top; width: parent.width; height: 3; color: Theme.accent }
    }
}
