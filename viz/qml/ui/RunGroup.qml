import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// 5. Review: Run waits until a scene is built, the instrument model and role are chosen, and a plan exists. No Cancel: a search cannot be stopped part-way.
Card {
    id: group
    property var backend
    title: "5. Review"

    AppButton {
        objectName: "runButton"
        text: "Review the plans"
        primary: true
        Layout.fillWidth: true
        enabled: backend.state.canRun
        onClicked: backend.runReview()
    }
    ProgressBar {
        objectName: "progressBar"
        Layout.fillWidth: true
        from: 0
        to: 1
        value: backend.progress
        visible: backend.busy
    }
    Label {
        objectName: "statusLabel"
        text: backend.status
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
        color: Theme.muted
        font.pixelSize: Theme.fontSize - 1
    }
}
