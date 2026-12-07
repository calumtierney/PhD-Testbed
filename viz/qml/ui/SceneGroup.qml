import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

// 1. Scene: the built-in cell, or a QIF part with an optional STL, the cell's real reference nests and the part's scope.
Card {
    id: group
    property var backend
    title: "1. Scene"
    readonly property var s: backend.state
    readonly property bool qif: s.source === "qif"

    GridLayout {
        columns: 2
        columnSpacing: Theme.spacing
        rowSpacing: Theme.spacing
        Layout.fillWidth: true

        Label { text: "Scene"; color: Theme.muted }
        ComboBox {
            objectName: "sourceCombo"
            Layout.fillWidth: true
            model: ["Built-in factory cell (synthetic)", "QIF file"]
            currentIndex: group.qif ? 1 : 0
            onActivated: backend.setValue("source", currentIndex === 1 ? "qif" : "factory")
        }

        Label { text: "Placeholder process"; color: Theme.muted; visible: !group.qif }
        ComboBox {
            objectName: "marginalCombo"
            Layout.fillWidth: true
            visible: !group.qif
            model: backend.constants.marginalLabels
            currentIndex: backend.constants.marginalKeys.indexOf(group.s.marginal)
            onActivated: backend.setValue("marginal", backend.constants.marginalKeys[currentIndex])
        }

        AppButton { objectName: "qifButton"; text: "Choose QIF file ..."; visible: group.qif; onClicked: qifDialog.open() }
        Label { text: backend.texts.qifLabel || "(none)"; visible: group.qif; elide: Text.ElideMiddle; Layout.fillWidth: true; color: Theme.text }

        AppButton { objectName: "stlButton"; text: "Choose STL (optional) ..."; visible: group.qif; onClicked: stlDialog.open() }
        Label { text: backend.texts.stlLabel || "(none)"; visible: group.qif; elide: Text.ElideMiddle; Layout.fillWidth: true; color: Theme.text }

        Label { text: "STL metres per unit"; color: Theme.muted; visible: group.qif }
        TextField {
            Layout.fillWidth: true
            visible: group.qif
            placeholderText: "0 = the QIF file's unit"
            text: group.s.stlScale ? String(group.s.stlScale) : ""
            validator: DoubleValidator { bottom: 0 }
            onEditingFinished: backend.setValue("stlScale", parseFloat(text) || 0)
        }

        Label { text: "Which file axis is vertical"; color: Theme.muted; visible: group.qif }
        ComboBox {
            Layout.fillWidth: true
            visible: group.qif
            model: ["z", "y", "x"]
            currentIndex: model.indexOf(group.s.upAxis)
            onActivated: backend.setValue("upAxis", model[currentIndex])
        }

        Label { text: "Part frame"; color: Theme.muted; visible: group.qif }
        ComboBox {
            Layout.fillWidth: true
            visible: group.qif
            model: ["auto", "datums", "best_fit"]
            currentIndex: model.indexOf(group.s.alignment)
            onActivated: backend.setValue("alignment", model[currentIndex])
        }

        Label { text: "Part or assembly"; color: Theme.muted; visible: group.qif }
        ComboBox {
            id: scopeCombo
            objectName: "scopeCombo"
            Layout.fillWidth: true
            visible: group.qif
            enabled: count > 1
            model: backend.lists.scopes
            onActivated: backend.setValue("scopeIndex", currentIndex)
            Binding { target: scopeCombo; property: "currentIndex"; value: group.s.scopeIndex }
        }

        AppButton { objectName: "nestsButton"; text: "Load reference nests (CSV) ..."; visible: group.qif; onClicked: nestsDialog.open() }
        ComboBox {
            Layout.fillWidth: true
            visible: group.qif
            model: ["m", "mm", "um"]
            currentIndex: model.indexOf(group.s.nestsUnit)
            onActivated: backend.setValue("nestsUnit", model[currentIndex])
        }

        Label { text: backend.texts.nestsLabel; visible: group.qif; wrapMode: Text.WordWrap; Layout.fillWidth: true; color: Theme.muted }
        AppButton { objectName: "nestsClear"; text: "Use placeholder network"; visible: group.qif; enabled: group.s.hasNests; onClicked: backend.clearNests() }
    }

    AppButton {
        objectName: "buildButton"
        text: "Build scene"
        primary: true
        Layout.fillWidth: true
        enabled: group.s.canBuild
        onClicked: backend.buildScene()
    }
    Label {
        objectName: "sceneSummary"
        text: backend.texts.sceneSummary
        visible: text !== ""
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
        color: Theme.text
        font.pixelSize: Theme.fontSize - 1
    }
    Note { objectName: "sceneWarning"; kind: "warn"; text: backend.texts.sceneWarning }

    FileDialog { id: qifDialog; title: "QIF file"; nameFilters: ["QIF (*.qif *.QIF *.xml)"]; onAccepted: backend.loadQif(selectedFile) }
    FileDialog { id: stlDialog; title: "Part shape (STL)"; nameFilters: ["STL (*.stl *.STL)"]; onAccepted: backend.loadStl(selectedFile) }
    FileDialog { id: nestsDialog; title: "Reference nests (CSV: x, y, z[, nx, ny, nz])"; nameFilters: ["CSV (*.csv *.txt)"]; onAccepted: backend.loadNests(selectedFile) }
}
