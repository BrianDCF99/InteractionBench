"""Where the migrated evaluator tests find the evaluator's resources.

The evaluator was a source checkout; its configs, web pages, tools and third-party files are now
package data of the
installed `evalkit` package. `PKG` is that installed folder (it plays the part of the old checkout
root for those
resources), `REPO` is this repository (for .gitignore and documentation checks) and `README` the
evaluator guide.
"""

from pathlib import Path

import evalkit

PKG = Path(evalkit.__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
README = REPO / "docs" / "evaluator" / "README.md"
