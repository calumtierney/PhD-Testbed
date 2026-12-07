pragma Singleton
import QtQuick

// Every colour, size and font of the interface. Change a look here, not in the pages.
QtObject {
    readonly property color window: "#f3f5f8"
    readonly property color surface: "#ffffff"
    readonly property color stripe: "#f7f9fb"
    readonly property color headerBg: "#e8edf3"
    readonly property color border: "#d3d9e1"
    readonly property color text: "#1b2733"
    readonly property color muted: "#5d6b7a"
    readonly property color disabledText: "#9aa5b1"
    readonly property color accent: "#0b5fa5"
    readonly property color accentHover: "#094c84"
    readonly property color accentText: "#ffffff"
    readonly property color warnBg: "#fff4e0"
    readonly property color warnText: "#7a4a00"
    readonly property color errorBg: "#fdecea"
    readonly property color errorText: "#a1260f"
    readonly property color okText: "#14683a"

    readonly property int radius: 6
    readonly property int pad: 12
    readonly property int spacing: 8
    readonly property int labelWidth: 150
    readonly property int controlHeight: 32
    readonly property int fontSize: 13
    readonly property int headingSize: 15
    readonly property string mono: "monospace"
}
