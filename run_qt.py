"""Launcher for tools that run a script file rather than a module (Qt Creator): the same as `python -m viz.qt`.

Run from the repository root with the virtual environment's interpreter (SETUP.md). The packages in `src/` come from
`pip install -e .`; `viz` is found because this file's folder is the repository root.
"""
from viz.qt.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
