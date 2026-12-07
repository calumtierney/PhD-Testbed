import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// The reviewer's choice among the compared plans, and why; logged as written.
ColumnLayout {
    spacing: Theme.spacing
    property var backend
    Label { text: "Which plan would you sign off?"; color: Theme.text }
    ComboBox {
        id: choice
        objectName: "signoffChoice"
        Layout.fillWidth: true
        model: backend.lists.signoffChoices
        currentIndex: -1
        displayText: currentIndex < 0 ? "Choose a plan" : currentText
        onModelChanged: currentIndex = -1   // no plan is preselected
    }
    Label { text: "Why (logged as written)"; color: Theme.text }
    ScrollView {
        Layout.fillWidth: true
        Layout.preferredHeight: 140
        TextArea {
            id: reason
            objectName: "signoffReason"
            wrapMode: TextEdit.Wrap
            background: Rectangle { color: Theme.surface; border.color: Theme.border; radius: Theme.radius }
        }
    }
    AppButton {
        objectName: "signoffButton"
        text: "Record the sign-off"
        primary: true
        enabled: backend.state.hasRun
        onClicked: backend.signOff(choice.currentIndex, reason.text)
    }
    Note { objectName: "signoffStatus"; kind: "info"; text: backend.texts.signoffStatus }
    Item { Layout.fillHeight: true }
}
