"""Optional dependencies: which extra brings which package, and a clear error when it is missing."""
import importlib

EXTRA = {"pandas": "ml", "sklearn": "ml", "matplotlib": "eda", "seaborn": "eda", "jinja2": "eda",
         "onnxruntime": "search", "tokenizers": "search", "yaml": "nollm", "Stemmer": "nollm"}
PIP = {"sklearn": "scikit-learn", "yaml": "PyYAML", "Stemmer": "PyStemmer"}


def missing(name, what="this", extra=None):
    """the ImportError to raise when `name` is not installed"""
    return ImportError(hint(name, what, extra), name=name)


def hint(missing, what="this", extra=None):
    top = (missing or "").split(".")[0]
    return (f"{what} needs {PIP.get(top, top)}: pip install 'bitskitten[{extra or EXTRA.get(top, 'all')}]' "
            f"(or pip install {PIP.get(top, top)})")


def need(module, what="this"):
    """import an optional module or raise ImportError naming the extra to install"""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        raise ImportError(hint(e.name or module, what), name=e.name or module) from e
