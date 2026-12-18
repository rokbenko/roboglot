"""An arm's cell: where everything on the arm and its table is, read from one file per arm that a
person fills in at the arm, and never from CaaP's simulator.

`load_cell` reads and checks a cell, `skills_inputs` turns one into what the skills and the
planner take, `CellSenses` is what the arm senses with no camera, `inspect_cell` says everything
about one for `roboglot caap cell show`, `new_cell` writes the template, and `fit_marks` fits the
chain's offsets from marks on the table. The format is in `roboglot_caap.cell.read`'s docstring.
"""

from roboglot_caap.cell.fit import Fit, MarkFit, fit_marks
from roboglot_caap.cell.read import (
    Bowl,
    Cell,
    CellError,
    CellReport,
    Mark,
    Placed,
    Problem,
    SkillsInputs,
    Spot,
    cap_speed,
    cell_path,
    inspect_cell,
    load_cell,
    skills_inputs,
)
from roboglot_caap.cell.senses import CellSenses
from roboglot_caap.cell.template import new_cell, template

__all__ = [
    "Bowl",
    "Cell",
    "CellError",
    "CellReport",
    "CellSenses",
    "Fit",
    "Mark",
    "MarkFit",
    "Placed",
    "Problem",
    "SkillsInputs",
    "Spot",
    "cap_speed",
    "cell_path",
    "fit_marks",
    "inspect_cell",
    "load_cell",
    "new_cell",
    "skills_inputs",
    "template",
]
