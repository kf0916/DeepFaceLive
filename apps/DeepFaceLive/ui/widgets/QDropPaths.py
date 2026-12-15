from pathlib import Path
from typing import Callable, List, Union

from localization import L
from xlib import qt as qtx


def get_dropped_paths(mime_data : 'qtx.QMimeData') -> List[Path]:
    """
    Extract the list of existing local paths from a drag-and-drop mime data.
    """
    result = []

    if mime_data.hasUrls():
        for url in mime_data.urls():
            if not url.isLocalFile():
                continue
            try:
                path = Path(url.toLocalFile())
            except ValueError:
                continue
            if path.exists():
                result.append(path)

    if len(result) == 0 and mime_data.hasText():
        # some applications provide the path as a plain (sometimes quoted) text
        text = mime_data.text().strip().strip('"').strip()
        path = None
        if len(text) != 0:
            try:
                path = Path(text)
            except ValueError:
                path = None
        if path is not None and path.exists():
            result.append(path)

    return result


class QDropPaths(qtx.QObject):
    """
    Makes a widget accept the drag-and-drop of local files and directories.

    arguments:

        widget              QWidget       widget which will accept the drops

        on_paths            callable      called on_paths( [Path, ...] ) on accepted drop

        accept_files(True)  bool          accept dropped files

        accept_dirs(True)   bool          accept dropped directories

        feedback_lineedit(None) QLineEdit shows the drop hint while dragging over

        is_active(None)     callable      called to check if drops are currently allowed

        exclusive(False)    bool          disable drops of all child widgets,
                                          so any drop inside the widget is handled here
    """
    def __init__(self, widget : 'qtx.QWidget',
                       on_paths : Callable[[List[Path]], None],
                       accept_files : bool = True,
                       accept_dirs : bool = True,
                       feedback_lineedit : Union['qtx.QLineEdit', None] = None,
                       is_active : Union[Callable[[], bool], None] = None,
                       exclusive : bool = False):
        super().__init__(parent=widget)

        self._on_paths = on_paths
        self._accept_files = accept_files
        self._accept_dirs = accept_dirs
        self._feedback_lineedit = feedback_lineedit
        self._is_active = is_active
        self._drop_feedback = False
        self._placeholder_backup = None
        self._drop_paths = []

        widget.setAcceptDrops(True)

        if exclusive:
            for child in widget.findChildren(qtx.QWidget):
                child.setAcceptDrops(False)

        widget.installEventFilter(self)

    def set_options(self, accept_files : bool = None, accept_dirs : bool = None):
        """allow to change the accepted drop types at runtime"""
        if accept_files is not None:
            self._accept_files = accept_files
        if accept_dirs is not None:
            self._accept_dirs = accept_dirs

    def eventFilter(self, obj, ev) -> bool:
        ev_type = ev.type()

        if ev_type in (qtx.QEvent.Type.DragEnter, qtx.QEvent.Type.DragMove):
            paths = []
            if self._is_active is None or self._is_active():
                paths = self._choose_paths( get_dropped_paths(ev.mimeData()) )

            self._drop_paths = paths
            self._set_feedback(len(paths) != 0)

            if len(paths) != 0:
                ev.acceptProposedAction()
            else:
                ev.ignore()
            return True

        elif ev_type == qtx.QEvent.Type.DragLeave:
            self._drop_paths = []
            self._set_feedback(False)
            return False

        elif ev_type == qtx.QEvent.Type.Drop:
            paths = self._drop_paths
            if len(paths) == 0 and (self._is_active is None or self._is_active()):
                paths = self._choose_paths( get_dropped_paths(ev.mimeData()) )

            self._drop_paths = []
            self._set_feedback(False)

            if len(paths) != 0:
                ev.acceptProposedAction()
                self._on_paths(paths)
                return True

            ev.ignore()
            return True

        return super().eventFilter(obj, ev)

    def _choose_paths(self, paths : List[Path]) -> List[Path]:
        result = []
        for path in paths:
            if path.is_dir():
                if self._accept_dirs:
                    result.append(path)
            elif path.is_file():
                if self._accept_files:
                    result.append(path)
        return result

    def _set_feedback(self, is_active : bool):
        if self._drop_feedback == is_active:
            return
        self._drop_feedback = is_active

        lineedit = self._feedback_lineedit
        if lineedit is None:
            return

        if is_active:
            self._placeholder_backup = lineedit.placeholderText()
            lineedit.setPlaceholderText(L('@QDropPaths.drop_here'))
        else:
            if self._placeholder_backup is not None:
                lineedit.setPlaceholderText(self._placeholder_backup)
                self._placeholder_backup = None
