# flake8: noqa
import importlib
import sys
import types


__version__ = "1.8.0"

_UTILS_EXPORTS = (
    "get_download_provider",
    "make_process_pipelines",
    "set_download_dir",
    "set_download_provider",
    "set_log_level",
    "setup_seed",
)

_SUBPACKAGES = ("analysis", "datasets", "evaluations", "paradigms", "pipelines", "utils")

__all__ = ["__version__", "benchmark", *_UTILS_EXPORTS]


class _MoabbModule(types.ModuleType):
    """Keep ``moabb.benchmark`` as the function even if the submodule loads first."""

    def __getattribute__(self, name):
        if name == "benchmark":
            val = super().__getattribute__("__dict__").get("benchmark")
            if not callable(val):
                mod = importlib.import_module("moabb.benchmark")
                val = getattr(mod, "benchmark")
                super().__getattribute__("__dict__")["benchmark"] = val
            return val
        return super().__getattribute__(name)


sys.modules[__name__].__class__ = _MoabbModule


def __getattr__(name):
    if name in _UTILS_EXPORTS:
        utils = importlib.import_module("moabb.utils")
        val = getattr(utils, name)
        globals()[name] = val
        return val
    if name in _SUBPACKAGES:
        mod = importlib.import_module(f"moabb.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(
        set(globals()) | {"benchmark"} | set(_UTILS_EXPORTS) | set(_SUBPACKAGES)
    )
