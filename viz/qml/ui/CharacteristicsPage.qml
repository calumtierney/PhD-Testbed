import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Each characteristic under each plan: uncertainty (both sigmas for a round hole zone) and risk.
ColumnLayout {
    spacing: Theme.spacing
    property var backend
    DataTable { objectName: "characteristicsTable"; Layout.fillWidth: true; Layout.fillHeight: true; dataModel: backend.characteristicsModel }
    Label {
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        color: Theme.muted
        font.pixelSize: Theme.fontSize - 1
        text: "u in µm: for a round hole zone, the larger / smaller across-axis standard deviation. * not measured: priced at its process prior as accepted or rejected unseen."
    }
}
