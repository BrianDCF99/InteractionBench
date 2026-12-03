"""Import raw paired InterHuman PKL motion for the GMR and OmniRetarget retargeters.

Public API::

    from interactionbench.motion_import import import_interhuman, write_retarget_setup

    result = import_interhuman("clip.pkl", "runs/clip/import")
    write_retarget_setup(
        result.directory, Path("runs/clip"), retargeter="gmr", model="g1/g1.xml"
    )

The retargeter and the tracking controller are chosen independently: pass
``controller="yahmp", controller_settings={"model": "policies/g1_yahmp.onnx"},
grouping="per_actor"`` (or any registered controller) instead of the default PD.

Reading and validating a PKL needs only NumPy. The conversion needs Blender with the
user's SMPL-X add-on and checks the generated model with MuJoCo, which is imported only
when the conversion runs. See ``docs/motion-import.md``.
"""

from .interhuman import InterHumanClip, MotionImportError, PersonMotion, load_interhuman
from .pipeline import (
    Conversion,
    Extracted,
    ImportResult,
    convert,
    find_blender,
    import_interhuman,
    read_extracted,
    validate_joint_motion,
)
from .receipt import RECEIPT_SCHEMA, import_lineage, read_receipt
from .setups import write_retarget_setup

__all__ = [
    "RECEIPT_SCHEMA",
    "Conversion",
    "Extracted",
    "ImportResult",
    "InterHumanClip",
    "MotionImportError",
    "PersonMotion",
    "convert",
    "find_blender",
    "import_interhuman",
    "import_lineage",
    "load_interhuman",
    "read_extracted",
    "read_receipt",
    "validate_joint_motion",
    "write_retarget_setup",
]
