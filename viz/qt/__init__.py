"""The Qt Widgets front end to the plan review (`python -m viz.qt`).

A thin layer: `viz.review_session` decides what a run does and how results are laid out, `src/review` computes, `viz.review_figures`
draws. Nothing in `src/` imports Qt. Needs PySide6 (`pip install PySide6`); the core and the Streamlit app do not.
"""
