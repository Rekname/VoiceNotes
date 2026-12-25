import os

__version__ = "1.0.0"

if os.name == "nt":
    from pathlib import Path

    import PySide6

    _qt_dll_directory = os.add_dll_directory(str(Path(PySide6.__file__).parent))
