#!/usr/bin/env python3
"""
Cut the lattice unit that addfix stacks under a slab out of the slab itself.

    python cut_unit.py slab.xyz unit.xyz [height]

The unit is the bottom `height` Angstrom of the slab: one repeat of the crystal
along z, with the slab's lateral cell. Without `height`, it is read from the
slab file (unit_height=... in its header; build_examples.py writes it).

The slab must be the bulk repeated along z, at bulk positions, as the example
slabs are. For a slab whose bottom is relaxed or reconstructed, write the unit
file yourself and give it as ADDFIX_STRUCTURE.
"""
import sys

import numpy as np
from ase.io import read, write


def cut_unit(slab, height=None):
    """The bottom `height` Angstrom of `slab` as an Atoms object with cell height `height`."""
    if height is None:
        if "unit_height" not in slab.info:
            raise ValueError(
                "the slab file has no unit_height in its header: give the height of one "
                "lattice unit along z (ADDFIX_UNIT_HEIGHT in run.sh), or a unit file of "
                "your own (ADDFIX_STRUCTURE)")
        height = float(slab.info["unit_height"])
    thickness = slab.cell.array[2, 2]
    n_units = thickness / height
    if abs(n_units - round(n_units)) > 1e-3:
        raise ValueError(f"the cell height of the slab ({thickness:.4f} A) is not a whole "
                         f"number of units of {height:.4f} A")
    expected = len(slab) / round(n_units)
    # The unit is the first cell of the repeat: heights from 0 to `height` in the slab's
    # own cell, where the slab is the bulk cell repeated from z = 0 (as build_examples.py
    # writes it), or else measured from its lowest atom. An atom can sit within rounding
    # error of the boundary, so the boundary is tried a hair lower and higher.
    unit = None
    for z0 in (0.0, slab.positions[:, 2].min()):
        z = slab.positions[:, 2] - z0
        for eps in (0.0, 1e-6, -1e-6, 1e-3, -1e-3):
            pick = (z >= -eps) & (z < height - eps)
            if pick.sum() == expected:
                unit = slab[pick]
                break
        if unit is not None:
            break
    if unit is None:
        raise ValueError(f"no cut of {height:.4f} A at the slab bottom holds {expected:g} atoms: "
                         "the slab is not a clean repeat of the unit along z")
    cell = slab.cell.array.copy()
    cell[2] = [0.0, 0.0, height]
    unit.set_cell(cell, scale_atoms=False)
    unit.pbc = True
    return unit


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    slab = read(sys.argv[1])
    unit = cut_unit(slab, float(sys.argv[3]) if len(sys.argv) == 4 else None)
    write(sys.argv[2], unit)
    print(f"Addfix unit cut from {sys.argv[1]}: {len(unit)} atoms, "
          f"{unit.cell.array[2, 2]:.3f} A high -> {sys.argv[2]}")
