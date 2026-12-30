"""Make ``import mockingbird`` work when a benchmark runs as a bare script.

A checkout that is not installed keeps the package in ``src/``, thus
``python3 benchmarks/bench_muon.py`` cannot see it. Call
``ensure_mockingbird_importable()`` before an import from mockingbird.

``python3 benchmarks/bench_muon.py`` puts ``benchmarks/`` at ``sys.path[0]``, thus
``from _bootstrap import ...`` resolves. Run the scripts that way, not with ``-m``.
"""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"


def ensure_mockingbird_importable() -> None:
    """Import mockingbird, with ``src/`` on ``sys.path`` if necessary, or exit.

    The function fails at the start on purpose. An ImportError inside the try block
    of one measurement would show as a result of that measurement. A setup error must
    not look like a result.

    Raises:
        SystemExit: If mockingbird cannot be imported from ``sys.path`` or from ``src/``
    """
    try:
        import mockingbird  # noqa: F401

        return
    except ImportError:
        pass

    if SRC.is_dir():
        sys.path.insert(0, str(SRC))

    try:
        import mockingbird  # noqa: F401
    except ImportError as exc:
        sys.exit(
            f"cannot import mockingbird: {exc}\n"
            f"  tried sys.path plus {SRC}\n"
            "  install it first:  pip install -e '.[test]'\n"
            "  (this is a setup error: nothing was measured or compared)"
        )
