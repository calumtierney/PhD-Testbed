"""The QML front end to the plan review (`python -m viz.qml`).

The interface is Qt Quick (QML, in `ui/`), designed to be edited in Qt Design Studio or Qt Creator. Python provides one object, `backend`
(`backend.ReviewBackend`), that QML reads and calls; everything it does is `viz.review_session` (no UI toolkit) and `src/review`.
`viz/qt/` is the Widgets front end over the same session module; both are kept, and neither imports the other. Needs PySide6.
"""
