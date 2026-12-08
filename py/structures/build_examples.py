#!/usr/bin/env python3
"""
Build the example slabs in this folder: Si(100), W(100), diamond C(100) and
alpha-quartz SiO2(0001).

For each material:
1. build the bulk cell with ASE (an orthogonal cell, z along the surface normal);
2. relax the cell and the atoms with the calculator the MD uses (the model in
   simulation_config.py, with D3 only if use_d3 is on there);
3. repeat it nx x ny x nz times and write <name>.xyz (the slab);
4. write <name>_unit.xyz: nx x ny x 1, one lattice unit along z, for addfix.

The slab is the bulk repeated, cut at bulk positions, so the unit continues it
downward exactly. The free surface is not relaxed here: the equilibration at the
start of a run does that.

Run from the repository directory, where the model is available (GPU node):
    python py/structures/build_examples.py            # all of them
    python py/structures/build_examples.py Si100 W100 # some of them

To add a material, add one entry to EXAMPLES.
"""
import os
import sys

import numpy as np
from ase.build import bulk, make_supercell
from ase.filters import FrechetCellFilter
from ase.io import write
from ase.optimize import BFGS
from ase.spacegroup import crystal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def quartz():
    """Alpha-quartz in an orthogonal cell (a, a*sqrt(3), c): 6 Si and 12 O, c along z."""
    hexagonal = crystal(
        ["Si", "O"],
        basis=[(0.4697, 0.0, 2.0 / 3.0), (0.4135, 0.2669, 0.7858)],
        spacegroup=154,
        cellpar=[4.916, 4.916, 5.405, 90, 90, 120],
    )
    assert hexagonal.get_chemical_formula() == "O6Si3", hexagonal.get_chemical_formula()
    return make_supercell(hexagonal, [[1, 0, 0], [1, 2, 0], [0, 0, 1]])


# name: (bulk cell, repeats (nx, ny, nz), True = cubic cell, relaxed by volume only)
EXAMPLES = {
    "Si100": (lambda: bulk("Si", "diamond", a=5.47, cubic=True), (3, 3, 4), True),
    "W100": (lambda: bulk("W", "bcc", a=3.17, cubic=True), (5, 5, 6), True),
    "C100_diamond": (lambda: bulk("C", "diamond", a=3.57, cubic=True), (4, 4, 3), True),
    "SiO2_quartz0001": (quartz, (3, 2, 3), False),
}


def relax_bulk(atoms, calculator, cubic, fmax=0.02, steps=300):
    """Relax the cell and the atoms. A cubic cell changes its volume only; any other
    cell changes its three lengths and stays orthogonal."""
    atoms.calc = calculator
    if cubic:
        cell_filter = FrechetCellFilter(atoms, hydrostatic_strain=True)
    else:
        cell_filter = FrechetCellFilter(atoms, mask=[1, 1, 1, 0, 0, 0])
    BFGS(cell_filter, logfile=None).run(fmax=fmax, steps=steps)
    relaxed = atoms.copy()
    relaxed.wrap()
    return relaxed


def main():
    from simulation_config import SimulationConfig
    from md_engine import MDEngine

    names = sys.argv[1:] or list(EXAMPLES)
    config = SimulationConfig()
    calculator = None
    for name in names:
        make_bulk, (nx, ny, nz), cubic = EXAMPLES[name]
        cell = make_bulk()
        if calculator is None:
            calculator = MDEngine(config, cell.copy(), []).calculator
        before = cell.cell.lengths()
        cell = relax_bulk(cell, calculator, cubic)
        after = cell.cell.lengths()
        print(f"{name}: bulk cell {np.round(before, 3).tolist()} -> {np.round(after, 3).tolist()} A, "
              f"{len(cell)} atoms")

        slab = cell.repeat((nx, ny, nz))
        unit = cell.repeat((nx, ny, 1))
        for atoms in (slab, unit):
            atoms.pbc = True
            atoms.calc = None
        write(os.path.join(HERE, f"{name}.xyz"), slab)
        write(os.path.join(HERE, f"{name}_unit.xyz"), unit)
        lx, ly, lz = slab.cell.lengths()
        print(f"  {name}.xyz: {len(slab)} atoms, {lx:.2f} x {ly:.2f} A, {lz:.2f} A thick; "
              f"{name}_unit.xyz: {len(unit)} atoms, {unit.cell.lengths()[2]:.2f} A high")


if __name__ == "__main__":
    main()
