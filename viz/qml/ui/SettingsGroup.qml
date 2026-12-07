import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// 2. Settings. The instrument model and the reviewer's role have no default: they start empty and the Run button waits for them.
Card {
    id: group
    property var backend
    title: "2. Settings"
    readonly property var s: backend.state

    GridLayout {
        columns: 2
        columnSpacing: Theme.spacing
        rowSpacing: Theme.spacing
        Layout.fillWidth: true

        Label { text: "Instrument model"; color: Theme.muted }
        ComboBox {
            objectName: "trackerCombo"
            Layout.fillWidth: true
            model: backend.constants.trackerLabels
            currentIndex: group.s.trackerIndex
            displayText: currentIndex < 0 ? "Choose the instrument model (required)" : currentText
            onActivated: backend.setValue("trackerIndex", currentIndex)
        }

        Label { text: "Decision rule"; color: Theme.muted }
        ComboBox {
            objectName: "ruleCombo"
            Layout.fillWidth: true
            model: backend.constants.ruleLabels
            currentIndex: group.s.ruleIndex
            onActivated: backend.setValue("ruleIndex", currentIndex)
        }

        Label { text: "Systematic floor [µm]"; color: Theme.muted }
        TextField {
            Layout.fillWidth: true
            text: String(group.s.floorUm)
            validator: DoubleValidator { bottom: 0; top: 50 }
            onEditingFinished: backend.setValue("floorUm", parseFloat(text) || 0)
        }

        CheckBox {
            Layout.columnSpan: 2
            text: "Read the cell's process statistics as from n builds (built-in cell)"
            enabled: group.s.isFactory
            checked: group.s.useBuilds
            onToggled: backend.setValue("useBuilds", checked)
        }
        Label { text: "n builds"; color: Theme.muted; visible: group.s.useBuilds && group.s.isFactory }
        TextField {
            Layout.fillWidth: true
            visible: group.s.useBuilds && group.s.isFactory
            text: String(group.s.nBuilds)
            validator: IntValidator { bottom: 2; top: 1000 }
            onEditingFinished: backend.setValue("nBuilds", parseInt(text) || 5)
        }

        CheckBox {
            Layout.columnSpan: 2
            text: "A characteristic no station measures makes the plan infeasible"
            checked: group.s.requireAll
            onToggled: backend.setValue("requireAll", checked)
        }

        Label { text: "Elevation limits"; color: Theme.muted }
        ComboBox {
            Layout.fillWidth: true
            model: backend.constants.elevationLabels
            currentIndex: group.s.elevationIndex
            onActivated: backend.setValue("elevationIndex", currentIndex)
        }

        Label { text: "Reviewer role"; color: Theme.muted }
        ComboBox {
            objectName: "roleCombo"
            Layout.fillWidth: true
            model: backend.constants.roles
            currentIndex: group.s.roleIndex
            displayText: currentIndex < 0 ? "Choose your role (required)" : currentText
            onActivated: backend.setValue("roleIndex", currentIndex)
        }

        Label { text: "Name"; color: Theme.muted }
        TextField {
            Layout.fillWidth: true
            placeholderText: "optional; recorded only if you give one"
            text: group.s.name
            onEditingFinished: backend.setValue("name", text)
        }

        CheckBox {
            Layout.columnSpan: 2
            text: "Keep the scene's names in the log"
            checked: group.s.logNames
            onToggled: backend.setValue("logNames", checked)
        }
    }
}
