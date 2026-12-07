import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// The result: which model and rule it was computed with (printed above every result), what to distrust, and the side-by-side table.
ColumnLayout {
    spacing: Theme.spacing
    property var backend

    Label {
        objectName: "provenanceLabel"
        Layout.fillWidth: true
        text: backend.texts.provenance
        textFormat: Text.RichText
        wrapMode: Text.WordWrap
        color: Theme.text
        font.pixelSize: Theme.fontSize - 1
    }
    Note { objectName: "resultWarnings"; kind: "warn"; text: backend.texts.warnings }
    DataTable {
        objectName: "comparisonTable"
        Layout.fillWidth: true
        Layout.fillHeight: true
        dataModel: backend.comparisonModel
    }
}
