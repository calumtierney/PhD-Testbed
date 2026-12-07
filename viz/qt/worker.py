"""Run a slow call off the interface thread.

Scene building, the review (a round-zone risk table or the conformance-probability rule takes minutes), the counterpart searches and the
explainer all block for longer than a window should. `BackgroundTask` runs one callable on a `QThread` and reports back by signal; the
callable is handed a `progress(fraction, text)` function. It cannot be interrupted part-way: differential evolution cannot be cancelled
inside a search, so "cancel" takes effect only between searches (docs/plan_review.md, "Porting to Qt"), and this class offers none rather
than pretend. Figures are never drawn here (matplotlib on the main thread only).

**Garbage collection is kept off the worker thread.** Python's cycle collector runs on whichever thread happens to allocate; if it finalises a
wrapper of a Qt object (an engine, a backend, a finished task) on the worker thread, Qt aborts the process ("destroyed from another thread"). That
was seen as an intermittent abort in the test suite, with `Garbage-collecting` as the top frame of the worker. So the collector is disabled while a
task runs and run once, on the main thread, when it ends. Cost: cyclic garbage made during a long task is held until it finishes.
"""
import gc
import sys
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QThread, Signal, Slot


class _Runner(QObject):
    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[Callable[[float, str], None]], Any]):
        super().__init__()
        self._fn = fn

    @Slot()
    def run(self) -> None:
        try:
            result = self._fn(lambda fraction, text: self.progress.emit(float(fraction), str(text)))
        except (ValueError, KeyError) as error:          # what the core raises for a bad request: show its words
            self.failed.emit(str(error.args[0] if isinstance(error, KeyError) and error.args else error))
        except Exception as error:                       # anything else is a bug: say so, and keep the traceback on stderr
            traceback.print_exc(file=sys.stderr)
            self.failed.emit(f"{type(error).__name__}: {error} (unexpected; the traceback is on the console)")
        else:
            self.finished.emit(result)


class _Collector:
    """Turns the cycle collector off while any task runs, and back on (with one collection, on the calling thread) after the last."""

    running = 0
    was_enabled = True

    @classmethod
    def task_started(cls) -> None:
        if cls.running == 0:
            cls.was_enabled = gc.isenabled()
            gc.disable()
        cls.running += 1

    @classmethod
    def task_ended(cls) -> None:
        cls.running = max(cls.running - 1, 0)
        if cls.running == 0 and cls.was_enabled:
            gc.enable()
            gc.collect()


class BackgroundTask(QObject):
    """One slow call on its own thread. Connect `progress`, `finished` and `failed` before `start()`; `done` fires after either."""

    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str)
    done = Signal()

    def __init__(self, fn: Callable[[Callable[[float, str], None]], Any], parent=None):
        super().__init__(parent)
        self._thread = QThread(self)
        self._runner = _Runner(fn)
        self._runner.moveToThread(self._thread)
        self._thread.started.connect(self._runner.run)
        self._runner.progress.connect(self.progress)
        self._runner.finished.connect(self._on_finished)
        self._runner.failed.connect(self._on_failed)

    def start(self) -> None:
        _Collector.task_started()
        self._thread.start()

    def _stop(self) -> None:
        self._thread.quit()
        self._thread.wait()
        _Collector.task_ended()                       # on the thread that called us: the main thread, from a queued signal

    def _on_finished(self, result: Any) -> None:
        self._stop()
        self.finished.emit(result)
        self.done.emit()

    def _on_failed(self, message: str) -> None:
        self._stop()
        self.failed.emit(message)
        self.done.emit()
