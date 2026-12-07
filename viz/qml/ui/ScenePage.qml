import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// What was read from the file and what each characteristic is priced as; the Cluster column is the engineer's to edit.
ColumnLayout {
    spacing: Theme.spacing
    property var backend
    Label { text: "Read from the file and planned. Edit a Cluster to pool characteristics into one process (the default is a rule):"; color: Theme.text
            wrapMode: Text.WordWrap; Layout.fillWidth: true; font.pixelSize: Theme.fontSize - 1 }
    DataTable { objectName: "plannedTable"; Layout.fillWidth: true; Layout.fillHeight: true; Layout.preferredHeight: 260; dataModel: backend.plannedModel }
    AppButton {
        objectName: "applyClusters"
        text: "Rebuild the scene with the cluster names edited above"
        enabled: backend.state.isQifScene && !backend.busy
        onClicked: backend.applyClusterEdits()
    }
    Label { text: "Not planned, with the reason:"; color: Theme.text; font.pixelSize: Theme.fontSize - 1 }
    DataTable { objectName: "skippedTable"; Layout.fillWidth: true; Layout.preferredHeight: 110; dataModel: backend.skippedModel }
    Label { text: "Scene notes:"; color: Theme.text; font.pixelSize: Theme.fontSize - 1 }
    ScrollView {
        Layout.fillWidth: true
        Layout.preferredHeight: 130
        TextArea {
            objectName: "sceneNotes"
            readOnly: true
            wrapMode: TextEdit.Wrap
            text: backend.texts.sceneNotes
            font.pixelSize: Theme.fontSize - 1
            background: Rectangle { color: Theme.surface; border.color: Theme.border; radius: Theme.radius }
        }
    }
}
