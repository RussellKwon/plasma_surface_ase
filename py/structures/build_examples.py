#!/usr/bin/env python3
"""
Build the example slabs in this folder: Si(100), W(100), diamond C(100),
alpha-quartz SiO2(0001), beta-Si3N4(0001), 3C-SiC(100), Al(100), Cu(100), TiN(100),
GaAs(100), InP(100) and wurtzite GaN(0001). These are the crystalline substrates of
docs/references.md whose bulk has a small orthogonal cell with z along the surface
normal. Amorphous films (SiO2, SiNx:H, a-Si:H, carbon, low-k), resists, HfO2
(monoclinic) and Al2O3 (a 13 A lattice unit along c) are not built here.

For each material:
1. build the bulk cell with ASE (an orthogonal cell, z along the surface normal);
2. relax the cell and the atoms with the calculator the MD uses (the model in
   simulation_config.py, with D3 only if use_d3 is on there);
3. repeat it nx x ny x nz times and write <name>.xyz (the slab). The height of one
   lattice unit along z goes into the file header (unit_height), which is what
   addfix needs to cut the unit it stacks under the slab (cut_unit.py);
4. do 3 again with the small repeats: <name>_small.xyz, slabs of about 100 to 170
   atoms for runs whose frames will be labeled with DFT (training data). They are
   about 11 A wide, so a collision cascade interacts with its periodic image, and an
   ion's energy heats their few atoms much more: use the larger slabs for yields and
   at high ion energies (README, Example substrates).

The slab is the bulk repeated, cut at bulk positions, so its bottom unit continues it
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


def orthohexagonal(hexagonal):
    """The orthogonal cell (a, a*sqrt(3), c) of a hexagonal cell with a along x and c
    along z: twice the atoms."""
    a1, a2 = hexagonal.cell.array[:2]
    b = [1, 2, 0] if np.dot(a1, a2) < 0 else [-1, 2, 0]   # gamma 120 or 60 degrees
    ortho = make_supercell(hexagonal, [[1, 0, 0], b, [0, 0, 1]])
    assert np.allclose(ortho.cell.angles(), 90.0), ortho.cell.angles()
    return ortho


def quartz():
    """Alpha-quartz in an orthogonal cell (a, a*sqrt(3), c): 6 Si and 12 O, c along z."""
    hexagonal = crystal(
        ["Si", "O"],
        basis=[(0.4697, 0.0, 2.0 / 3.0), (0.4135, 0.2669, 0.7858)],
        spacegroup=154,
        cellpar=[4.916, 4.916, 5.405, 90, 90, 120],
    )
    assert hexagonal.get_chemical_formula() == "O6Si3", hexagonal.get_chemical_formula()
    return orthohexagonal(hexagonal)


def beta_si3n4():
    """Beta-Si3N4 (P6_3/m) in an orthogonal cell: 12 Si and 16 N, c along z. Atomic
    positions from Borgen and Seip, Acta Chem. Scand. 15, 1789 (1961)."""
    hexagonal = crystal(
        ["Si", "N", "N"],
        basis=[(0.1733, 0.7694, 0.25), (0.3323, 0.0314, 0.25), (1.0 / 3.0, 2.0 / 3.0, 0.25)],
        spacegroup=176,
        cellpar=[7.607, 7.607, 2.911, 90, 90, 120],
    )
    assert hexagonal.get_chemical_formula() == "N8Si6", hexagonal.get_chemical_formula()
    return orthohexagonal(hexagonal)


def wurtzite_gan():
    """Wurtzite GaN (P6_3mc) in an orthogonal cell: 4 Ga and 4 N, c along z. N sits at
    z = 0, so the faces of the cell cut the single Ga-N bond along c and every surface
    atom keeps three bonds. With Ga at z = 0 they would cut through a Ga-N bilayer,
    leaving surface atoms with one bond."""
    hexagonal = crystal(
        ["Ga", "N"],
        basis=[(1.0 / 3.0, 2.0 / 3.0, 1.0 - 0.377), (1.0 / 3.0, 2.0 / 3.0, 0.0)],
        spacegroup=186,
        cellpar=[3.189, 3.189, 5.185, 90, 90, 120],
    )
    assert hexagonal.get_chemical_formula() == "Ga2N2", hexagonal.get_chemical_formula()
    return orthohexagonal(hexagonal)


# name: (bulk cell, repeats (nx, ny, nz), small repeats, True = cubic cell, relaxed by volume only)
# The starting lattice constants are room-temperature experimental values; the bulk
# relaxation replaces them with the model's own.
EXAMPLES = {
    "Si100": (lambda: bulk("Si", "diamond", a=5.47, cubic=True), (3, 3, 4), (2, 2, 3), True),
    "W100": (lambda: bulk("W", "bcc", a=3.17, cubic=True), (5, 5, 6), (4, 4, 4), True),
    "C100_diamond": (lambda: bulk("C", "diamond", a=3.57, cubic=True), (4, 4, 3), (3, 3, 2), True),
    "SiO2_quartz0001": (quartz, (3, 2, 3), (2, 2, 2), False),
    "Si3N4_beta0001": (beta_si3n4, (2, 1, 6), (2, 1, 3), False),
    "SiC100_3C": (lambda: bulk("SiC", "zincblende", a=4.36, cubic=True), (4, 4, 3), (3, 3, 2), True),
    "Al100": (lambda: bulk("Al", "fcc", a=4.05, cubic=True), (4, 4, 5), (3, 3, 3), True),
    "Cu100": (lambda: bulk("Cu", "fcc", a=3.615, cubic=True), (4, 4, 5), (3, 3, 3), True),
    "TiN100": (lambda: bulk("TiN", "rocksalt", a=4.24, cubic=True), (4, 4, 3), (3, 3, 2), True),
    "GaAs100": (lambda: bulk("GaAs", "zincblende", a=5.653, cubic=True), (3, 3, 4), (2, 2, 3), True),
    "InP100": (lambda: bulk("InP", "zincblende", a=5.869, cubic=True), (3, 3, 4), (2, 2, 3), True),
    "GaN0001": (wurtzite_gan, (5, 3, 3), (4, 2, 2), False),
}


def relax_bulk(atoms, calculator, cubic, fmax=0.02, steps=300):
    """Relax the cell and the atoms. A cubic cell changes its volume only; any other
    cell changes its three lengths and stays orthogonal. The relaxed atoms are put back
    in the cell with whole atomic planes, the lowest atom at z = 0."""
    atoms.calc = calculator
    if cubic:
        cell_filter = FrechetCellFilter(atoms, hydrostatic_strain=True)
    else:
        cell_filter = FrechetCellFilter(atoms, mask=[1, 1, 1, 0, 0, 0])
    BFGS(cell_filter, logfile=None).run(fmax=fmax, steps=steps)
    relaxed = atoms.copy()
    # A plain wrap() moves an atom that drifted just below z = 0 to the top of the
    # cell, which splits that atomic plane between the bottom and the top of the slab.
    # So an atom up to 0.1 A below a face of the cell stays at that face, and then the
    # lowest atom goes to z = 0: system_setup.py wraps a slab that has an atom below
    # z = 0, which would split the plane again.
    frac = relaxed.get_scaled_positions(wrap=False)
    frac -= np.floor(frac + 0.1 / relaxed.cell.lengths())
    relaxed.set_scaled_positions(frac)
    relaxed.positions[:, 2] -= relaxed.positions[:, 2].min()
    return relaxed


def main():
    from simulation_config import SimulationConfig
    from md_engine import MDEngine

    names = sys.argv[1:] or list(EXAMPLES)
    config = SimulationConfig()
    calculator = None
    for name in names:
        make_bulk, repeats, small_repeats, cubic = EXAMPLES[name]
        cell = make_bulk()
        if calculator is None:
            calculator = MDEngine(config, cell.copy(), []).calculator
        before = cell.cell.lengths()
        cell = relax_bulk(cell, calculator, cubic)
        after = cell.cell.lengths()
        print(f"{name}: bulk cell {np.round(before, 3).tolist()} -> {np.round(after, 3).tolist()} A, "
              f"{len(cell)} atoms")

        for label, (nx, ny, nz) in ((name, repeats), (f"{name}_small", small_repeats)):
            slab = cell.repeat((nx, ny, nz))
            slab.pbc = True
            slab.calc = None
            slab.info = {"unit_height": float(cell.cell.array[2, 2])}
            write(os.path.join(HERE, f"{label}.xyz"), slab)
            lx, ly, lz = slab.cell.lengths()
            print(f"  {label}.xyz: {len(slab)} atoms, {lx:.2f} x {ly:.2f} A, {lz:.2f} A thick; "
                  f"lattice unit {len(slab) // nz} atoms, {slab.info['unit_height']:.2f} A high")


if __name__ == "__main__":
    main()
