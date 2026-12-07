import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// 4. Algorithm counterparts (optional, slow): the testbed's own search for the same job, one optimiser, one seed.
Card {
    id: group
    property var backend
    title: "4. Algorithm counterparts (optional, slow)"
    readonly property var s: backend.state

    CheckBox {
        objectName: "counterpartsCheck"
        text: "Search algorithm plans for one of the plans above"
        checked: group.s.cpEnabled
        onToggled: backend.setValue("cpEnabled", checked)
    }
    GridLayout {
        columns: 2
        columnSpacing: Theme.spacing
        rowSpacing: Theme.spacing
        Layout.fillWidth: true
        visible: group.s.cpEnabled

        Label { text: "Counterparts of"; color: Theme.muted }
        ComboBox {
            Layout.fillWidth: true
            model: backend.lists.plans
            currentIndex: group.s.cpTarget
            onActivated: backend.setValue("cpTarget", currentIndex)
        }
        Label { text: "Objectives"; color: Theme.muted }
        RowLayout {
            Repeater {
                model: backend.constants.objectives
                CheckBox {
                    objectName: "objective_" + modelData
                    text: modelData
                    checked: group.s.cpObjectives.indexOf(modelData) >= 0
                    onToggled: backend.setObjective(modelData, checked)
                }
            }
        }
        Label { text: "Generations"; color: Theme.muted }
        TextField { Layout.fillWidth: true; text: String(group.s.cpMaxiter); validator: IntValidator { bottom: 1; top: 1000 }
                    onEditingFinished: backend.setValue("cpMaxiter", parseInt(text) || 60) }
        Label { text: "Population"; color: Theme.muted }
        TextField { Layout.fillWidth: true; text: String(group.s.cpPopsize); validator: IntValidator { bottom: 2; top: 500 }
                    onEditingFinished: backend.setValue("cpPopsize", parseInt(text) || 15) }
        Label { text: "Seed"; color: Theme.muted }
        TextField { Layout.fillWidth: true; text: String(group.s.cpSeed); validator: IntValidator { bottom: 0 }
                    onEditingFinished: backend.setValue("cpSeed", parseInt(text) || 0) }
    }
    Note { objectName: "cpWarning"; kind: "warn"; text: backend.texts.cpWarning }
}
