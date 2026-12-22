"""tex2ldraw: convert flat raster textures into LDraw pattern geometry."""
import os
import re


def _version() -> str:
    """pyproject.toml is the one place the version lives: read there in a source checkout (an
    editable install's metadata keeps the version it was installed at), else the package's."""
    try:
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml"),
                  encoding="utf-8") as f:
            m = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M)
        if m:
            return m.group(1)
    except OSError:  # installed, or a frozen app
        pass
    from importlib.metadata import PackageNotFoundError, version  # ~0.1 s to import: only when installed
    try:
        return version("tex2ldraw")
    except PackageNotFoundError:  # a frozen app built without its metadata
        return "0+unknown"


__version__ = _version()
