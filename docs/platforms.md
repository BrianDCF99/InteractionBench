# Platform requirements

The core Python API/CLI, CoDance demo, saved Outcome reader, static scenes and Godot pose
viewer are intended for Windows, Linux and macOS with Python 3.12 or 3.13. The repository's
CI runs built-wheel regression tests and the downloaded CoDance humanoid workflow on
all three operating systems. See the actual Actions result for the commit you use;
a configured CI matrix alone is not evidence that a run passed.

## Install Godot

Download the **Standard** build of [Godot 4.4.1](https://godotengine.org/download/archive/4.4.1-stable/)
for your OS and CPU architecture, and extract the ZIP. This is the version exercised
by CI. The examples below use the x86_64 Windows/Linux downloads; use the executable
name from your download if you selected another architecture.

### macOS

Move `Godot.app` into `/Applications` or `~/Applications`. The demo and replay commands
find either location automatically. For the `/Applications` location, check it with:

```sh
"/Applications/Godot.app/Contents/MacOS/Godot" --version
```

If the app is elsewhere, set `GODOT` to its executable inside the application bundle:

```sh
export GODOT="$HOME/Tools/Godot.app/Contents/MacOS/Godot"
"$GODOT" --version
```

### Windows PowerShell

Extract the ZIP into `C:\Tools\Godot` so the executable is directly inside that folder.
Set and check its path in the terminal where you will run InteractionBench:

```powershell
$env:GODOT = "C:\Tools\Godot\Godot_v4.4.1-stable_win64_console.exe"
& $env:GODOT --version
```

Use the actual extracted file path if you chose another folder. Setting `GODOT` avoids
renaming the executable or editing the system `PATH`.

### Linux

Extract the archive into `$HOME/Tools/Godot` so the executable is directly inside it:

```sh
export GODOT="$HOME/Tools/Godot/Godot_v4.4.1-stable_linux.x86_64"
chmod +x "$GODOT"
"$GODOT" --version
```

The version check should print a Godot version. Keep using that terminal: these `GODOT`
settings last for the current shell session. An executable named `godot` or `godot4`
on `PATH` is also detected.

### Start the simulation

Return to the cloned InteractionBench folder, activate the Python environment described
in the [README](../README.md#install), and run:

```sh
python -m pip install . './integrations/codance[demo]'
python -m interactionbench_codance.demo --run-id waltz
```

The command prepares the real humanoid inputs and opens the Godot viewer automatically.
The window shows two G1s performing the released waltz; the terminal prints a completed
Outcome after 1,940 ticks. MuJoCo runs the physics through Python, and Godot displays its
poses. The Godot editor can stay closed: no project import or editor Play button is needed.
For later trials, omit `--run-id` to generate a new ID. See the
[CoDance guide](../integrations/codance/README.md#quick-start) for inspect/replay commands.

If the executable cannot be found, check that the archive is extracted and `GODOT`
points to the executable file, not its folder. Re-run the version check above. Adding
`--headless` runs the same simulation without installing or launching Godot.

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

Code blocks labelled `sh` or `bash` use POSIX shell syntax. On Windows, use Git Bash
for those shell commands or adapt them to PowerShell. Linux-only upstream environments
require their own supported host or WSL setup; the core's Windows CI does not certify them.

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
