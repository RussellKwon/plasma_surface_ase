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

from ase import Atoms
from ase.io import read, write
from ase.neighborlist import neighbor_list


def _same_atoms_shifted(slab, lower, upper, height, tol=0.05):
    """True when the atoms in `upper` are the atoms in `lower` moved up by `height`
    (same elements, positions within `tol` Angstrom, periodic in x and y)."""
    if lower.sum() != upper.sum():
        return False
    shifted = Atoms(numbers=slab.numbers[lower], positions=slab.positions[lower] + [0, 0, height],
                    cell=slab.cell, pbc=[True, True, False])
    target = Atoms(numbers=slab.numbers[upper], positions=slab.positions[upper],
                   cell=slab.cell, pbc=[True, True, False])
    both = shifted + target
    n = len(shifted)
    i, j = neighbor_list("ij", both, tol)
    partner = {int(a): int(b) for a, b in zip(i, j) if a < n <= b and both.numbers[a] == both.numbers[b]}
    return len(partner) == n and len(set(partner.values())) == n


def cut_unit(slab, height=None):
    """The bottom `height` Angstrom of `slab` as an Atoms object with cell height `height`."""
    if height is None:
        if "unit_height" not in slab.info:
            raise ValueError(
                "the slab file has no unit_height in its header: give the height of one "
                "lattice unit along z (ADDFIX_UNIT_HEIGHT in run.sh), or a unit file of "
                "your own (ADDFIX_STRUCTURE)")
        height = float(slab.info["unit_height"])
    # The unit is the first repeat of the crystal: heights from 0 to `height`, counted
    # from z = 0 of the slab's cell (where build_examples.py starts the bulk cell) or,
    # failing that, from the lowest atom. An atom can sit within rounding error of the
    # boundary, so the boundary is tried a hair lower and higher. A cut is accepted
    # when the repeat above it is the same atoms moved up by `height`. Only the atoms
    # are used, never the cell height, so vacuum above the slab changes nothing.
    unit = None
    for z0 in (0.0, slab.positions[:, 2].min()):
        z = slab.positions[:, 2] - z0
        for eps in (0.0, 1e-6, -1e-6, 1e-3, -1e-3):
            pick = (z >= -eps) & (z < height - eps)
            above = (z >= height - eps) & (z < 2 * height - eps)
            if pick.any() and _same_atoms_shifted(slab, pick, above, height):
                unit = slab[pick]
                break
        if unit is not None:
            break
    if unit is None:
        raise ValueError(
            f"the bottom {height:.4f} A of the slab is not repeated in the {height:.4f} A "
            "above it: the slab is not the bulk repeated along z at bulk positions (it needs "
            "at least two repeats), or the unit height is wrong")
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
