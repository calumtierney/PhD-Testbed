import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// A figure from Python (`viz.review_figures`) shown as a picture, scaled to the pane. Exports use the figure as built, not this picture.
Item {
    id: page
    property var backend
    property string figureName: "plan_view"
    Flickable {
        id: flick
        anchors.fill: parent
        contentWidth: width
        contentHeight: Math.max(image.height, 1)
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        ScrollBar.vertical: ScrollBar { }
        Image {
            id: image
            objectName: "figureImage"
            width: flick.width
            height: implicitWidth > 0 ? implicitHeight * width / implicitWidth : 0
            fillMode: Image.PreserveAspectFit
            cache: false
            asynchronous: false
            source: backend.figureRevision > 0 ? "image://figures/" + page.figureName + "?rev=" + backend.figureRevision : ""
        }
    }
    Label {
        anchors.centerIn: parent
        visible: backend.figureRevision === 0
        text: "Run a review to see the figure."
        color: Theme.muted
    }
}
