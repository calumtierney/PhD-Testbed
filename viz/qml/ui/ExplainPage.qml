import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// How each figure of one plan is obtained, link by link, with independent checks. Runs on the worker thread.
ColumnLayout {
    spacing: Theme.spacing
    property var backend
    GridLayout {
        columns: 2
        columnSpacing: Theme.spacing
        rowSpacing: Theme.spacing
        Layout.fillWidth: true
        Label { text: "Plan"; color: Theme.muted }
        ComboBox { id: planCombo; objectName: "explainPlan"; Layout.fillWidth: true; model: backend.lists.explainPlans; onActivated: backend.selectExplainPlan(currentIndex) }
        Label { text: "Characteristic"; color: Theme.muted }
        ComboBox { id: charCombo; objectName: "explainChar"; Layout.fillWidth: true; model: backend.lists.explainChars }
        Label { text: "Whole-chain Monte Carlo trials (0 = skip)"; color: Theme.muted; wrapMode: Text.WordWrap; Layout.preferredWidth: 220 }
        TextField { id: trials; objectName: "explainTrials"; Layout.fillWidth: true; text: "0"; validator: IntValidator { bottom: 0; top: 100000 } }
    }
    AppButton {
        objectName: "explainButton"
        text: "Explain the numbers"
        primary: true
        enabled: backend.state.canExplain && planCombo.count > 0
        onClicked: backend.explain(Math.max(planCombo.currentIndex, 0), Math.max(charCombo.currentIndex, 0), parseInt(trials.text) || 0)
    }
    ScrollView {
        Layout.fillWidth: true
        Layout.fillHeight: true
        TextArea {
            objectName: "explainText"
            readOnly: true
            wrapMode: TextEdit.NoWrap
            text: backend.texts.explain
            font.family: Theme.mono
            font.pixelSize: Theme.fontSize - 1
            background: Rectangle { color: Theme.surface; border.color: Theme.border; radius: Theme.radius }
        }
    }
}
