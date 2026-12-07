import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

// 3. Plans: JSON plan files, or the synthetic demonstration plan.
Card {
    id: group
    property var backend
    title: "3. Plans"
    readonly property var s: backend.state

    RowLayout {
        Layout.fillWidth: true
        AppButton { objectName: "addPlans"; text: "Add plan files (JSON) ..."; Layout.fillWidth: true; onClicked: plansDialog.open() }
        AppButton { objectName: "removePlan"; text: "Remove selected"; enabled: planList.currentIndex >= 0 && planList.currentIndex < backend.lists.plans.length - (group.s.demo ? 1 : 0)
                    onClicked: backend.removePlan(planList.currentIndex) }
    }
    CheckBox {
        objectName: "demoCheck"
        text: "Add the synthetic demonstration plan (NOT an engineer's plan)"
        enabled: group.s.sceneReady
        checked: group.s.demo
        onToggled: backend.setValue("demo", checked)
    }
    ListView {
        id: planList
        objectName: "planList"
        Layout.fillWidth: true
        Layout.preferredHeight: Math.min(Math.max(contentHeight, 32), 120)
        clip: true
        model: backend.lists.plans
        currentIndex: -1
        delegate: ItemDelegate {
            width: planList.width
            height: 28
            highlighted: ListView.isCurrentItem
            text: modelData
            font.pixelSize: Theme.fontSize - 1
            onClicked: planList.currentIndex = index
        }
        Label { anchors.centerIn: parent; visible: planList.count === 0; text: "No plans yet."; color: Theme.muted }
    }
    FileDialog { id: plansDialog; title: "Plan files"; fileMode: FileDialog.OpenFiles; nameFilters: ["Plan files (*.json)"]; onAccepted: backend.addPlanFiles(selectedFiles) }
}
