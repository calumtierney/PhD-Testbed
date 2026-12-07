import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

// The plan-review window. Inputs on the left, the result on the right. All behaviour is in Python (`backend`); this file only lays things out.
ApplicationWindow {
    id: window
    objectName: "mainWindow"

    // Python provides `pythonBackend` (viz/qml/__main__.py). Without it (Qt Design Studio, Qt Creator's QML preview) a mock stands in, so the
    // pages render with plausible state. Every page below is handed this one object; none reads a global.
    readonly property var backend: typeof pythonBackend !== "undefined" ? pythonBackend : mock
    MockBackend { id: mock }

    width: 1440
    height: 880
    minimumWidth: 1000
    minimumHeight: 640
    visible: true
    title: "LVM measurement-plan review"
    color: Theme.window
    font.pixelSize: Theme.fontSize

    header: Rectangle {
        height: 48
        color: Theme.surface
        border.color: Theme.border
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: Theme.pad
            anchors.rightMargin: Theme.pad
            Label { text: "LVM measurement-plan review"; font.bold: true; font.pixelSize: 17; color: Theme.text }
            Label { text: "goal-oriented planning testbed"; color: Theme.muted; Layout.leftMargin: 6 }
            Item { Layout.fillWidth: true }
            Label {
                objectName: "headerStatus"
                text: backend.busy ? backend.status : ""
                color: Theme.accent
                elide: Text.ElideRight
                Layout.maximumWidth: 520
            }
            BusyIndicator { running: backend.busy; visible: backend.busy; implicitHeight: 28; implicitWidth: 28 }
        }
    }

    footer: Rectangle {
        height: 28
        color: Theme.surface
        border.color: Theme.border
        Label {
            objectName: "logMessage"
            anchors.fill: parent
            anchors.leftMargin: Theme.pad
            verticalAlignment: Text.AlignVCenter
            text: backend.texts.logMessage
            color: Theme.muted
            font.pixelSize: Theme.fontSize - 2
            elide: Text.ElideMiddle
        }
    }

    SplitView {
        anchors.fill: parent
        anchors.margins: Theme.spacing
        orientation: Qt.Horizontal

        ScrollView {
            id: inputs
            SplitView.preferredWidth: 480
            SplitView.minimumWidth: 400
            contentWidth: availableWidth
            clip: true
            ColumnLayout {
                width: inputs.availableWidth - Theme.spacing
                spacing: Theme.spacing
                SceneGroup { backend: window.backend }
                SettingsGroup { backend: window.backend }
                PlansGroup { backend: window.backend }
                CounterpartsGroup { backend: window.backend }
                RunGroup { backend: window.backend }
                Item { Layout.preferredHeight: Theme.spacing }
            }
        }

        ColumnLayout {
            SplitView.fillWidth: true
            spacing: 0
            TabBar {
                id: tabs
                objectName: "tabs"
                Layout.fillWidth: true
                Repeater {
                    model: ["Comparison", "Characteristics", "Plan view", "Risk by characteristic", "Scene", "Explain", "Sign-off"]
                    AppTabButton { text: modelData; width: implicitWidth + 16 }
                }
            }
            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: Theme.surface
                border.color: Theme.border
                StackLayout {
                    anchors.fill: parent
                    anchors.margins: Theme.pad
                    currentIndex: tabs.currentIndex
                    ComparisonPage { backend: window.backend }
                    CharacteristicsPage { backend: window.backend }
                    FigurePage { backend: window.backend; figureName: "plan_view" }
                    FigurePage { backend: window.backend; figureName: "risk" }
                    ScenePage { backend: window.backend }
                    ExplainPage { backend: window.backend }
                    SignOffPage { backend: window.backend }
                }
            }
        }
    }

    // File > Export, as buttons on the result: one place, always visible once there is a result.
    FileDialog { id: jsonDialog; title: "Export comparison"; fileMode: FileDialog.SaveFile; nameFilters: ["JSON (*.json)"]; onAccepted: backend.exportJson(selectedFile) }
    FileDialog { id: planPngDialog; title: "Export plan view"; fileMode: FileDialog.SaveFile; nameFilters: ["PNG (*.png)", "SVG (*.svg)"]; onAccepted: backend.exportFigure("plan_view", selectedFile) }
    FileDialog { id: riskPngDialog; title: "Export risk figure"; fileMode: FileDialog.SaveFile; nameFilters: ["PNG (*.png)", "SVG (*.svg)"]; onAccepted: backend.exportFigure("risk", selectedFile) }
    menuBar: MenuBar {
        Menu {
            title: "&File"
            MenuItem { text: "Export comparison (JSON) ..."; enabled: backend.state.hasRun; onTriggered: jsonDialog.open() }
            MenuItem { text: "Export plan view (PNG or SVG) ..."; enabled: backend.state.hasRun; onTriggered: planPngDialog.open() }
            MenuItem { text: "Export risk figure (PNG or SVG) ..."; enabled: backend.state.hasRun; onTriggered: riskPngDialog.open() }
            MenuSeparator { }
            MenuItem { text: "&Quit"; onTriggered: Qt.quit() }
        }
    }

    Dialog {
        id: errorDialog
        objectName: "errorDialog"
        title: "Plan review"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: Math.min(560, window.width - 80)
        standardButtons: Dialog.Ok
        visible: backend.error !== ""
        onAccepted: backend.clearError()
        onRejected: backend.clearError()
        contentItem: Label { text: backend.error; wrapMode: Text.WordWrap; color: Theme.errorText }
    }
}
