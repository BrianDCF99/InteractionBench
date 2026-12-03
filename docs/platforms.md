# Platform requirements

The core Python API/CLI, CoDance demo, saved Outcome reader, static scenes and Godot pose
viewer are intended for Windows, Linux and macOS with Python 3.12 or 3.13. The repository's
CI runs built-wheel regression tests and the downloaded CoDance humanoid workflow on
all three operating systems. See the actual Actions result for the commit you use;
a configured CI matrix alone is not evidence that a run passed.

## CoDance and visualization

The [quick start](../README.md#run-codance) installs CPU inference, MuJoCo and visual mesh
export dependencies through pip. Models are bundled. First use needs Internet access
to download 6.3 MB of pinned policy/motion inputs; subsequent verified runs reuse them.
Godot 4 is an installed dependency for live/replay viewing; `--headless` runs the same
simulation without the viewer. The demo and registry's `godot` command resolve `GODOT`,
`godot`/`godot4` on PATH and standard macOS application locations. On Windows, `GODOT` can
point directly to the extracted console executable, including a path with spaces.
The operating system must support the Python dependencies' published binary wheels.

## Other integrations

| Integration | Additional requirements |
| --- | --- |
| InterHuman PKL preparation | Blender and the user's licensed SMPL Blender add-on/model data. Pass `--blender PATH` for a non-PATH installation on any OS. |
| YAHMP | Separate released policy/motions and the prepared G1 model; see its [guide](../integrations/yahmp/README.md). |
| GMR | Pinned upstream checkout and solver dependencies in the active Python environment. Prepared-reference fixtures do not establish a fresh full solver pass on every OS. |
| OmniRetarget | Separate patched upstream solver environment; the solver's own platform requirements apply. |
| Interaction Graph salsa | Docker running Linux amd64 containers and a POSIX shell for `setup_salsa.sh`. On Windows use Git Bash or WSL2 for setup. ARM hosts need Docker's amd64 emulation. |

A successful core or CoDance check does not establish native Windows support for every
optional upstream solver or training environment. Salsa remains an amd64 Linux worker
inside Docker on all hosts. MuJoCo/Bullet contact models and CPU/library versions can
give different numerical traces; cross-platform checks validate declared behavior,
completion, receipts and assets rather than promise bit-for-bit numerical equality.
