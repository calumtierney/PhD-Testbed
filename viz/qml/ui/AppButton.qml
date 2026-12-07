import QtQuick
import QtQuick.Controls

// A button in the interface's look. `primary` is the one action of a panel.
Button {
    id: control
    property bool primary: false
    implicitHeight: Theme.controlHeight
    font.pixelSize: Theme.fontSize
    leftPadding: 14
    rightPadding: 14
    contentItem: Text {
        text: control.text
        font: control.font
        color: !control.enabled ? Theme.disabledText : (control.primary ? Theme.accentText : Theme.text)
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    background: Rectangle {
        radius: Theme.radius
        color: !control.enabled ? Theme.headerBg
               : control.primary ? (control.down || control.hovered ? Theme.accentHover : Theme.accent)
               : (control.down ? Theme.headerBg : (control.hovered ? Theme.stripe : Theme.surface))
        border.color: control.primary && control.enabled ? Theme.accent : Theme.border
    }
}
