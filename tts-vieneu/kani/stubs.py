"""Stub cac goi chi phuc vu ASR/diarization cua NeMo (khong dung cho TTS, khong build duoc tren Windows khong co MSVC)."""
import sys, types, importlib.abc, importlib.machinery
from unittest.mock import MagicMock

STUB_ROOTS = ("texterrors", "pyannote")


class _Loader(importlib.abc.Loader):
    def create_module(self, spec):
        m = MagicMock(name=spec.name)
        m.__path__ = []
        m.__spec__ = spec
        m.__name__ = spec.name
        return m

    def exec_module(self, module):
        pass


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUB_ROOTS:
            return importlib.machinery.ModuleSpec(name, _Loader(), is_package=True)
        return None


sys.meta_path.insert(0, _Finder())
