"""agents30: the shared kit and the thirty agents of the course notebook."""

__version__ = "1.0.0"

import os as _os
from pathlib import Path as _Path

# tau2-bench reads its data from beside its own source unless told where it is. The repository installs it from
# vendor/tau2-bench as a package, so it is pointed at that copy's data before any module of the course imports it.
_os.environ.setdefault("TAU2_DATA_DIR", str(_Path(__file__).resolve().parent.parent / "vendor" / "tau2-bench" / "data"))
