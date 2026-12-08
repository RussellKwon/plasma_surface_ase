#!/usr/bin/env python3
"""
Generate WS2 slab structure using pymatgen and relax with the simulation's machine learning interatomic potential.

Workflow:
1. Build bulk 2H-WS2 unit cell (P6_3/mmc) using pymatgen
2. VC-relax the bulk cell with the calculator of the run: the model, the weights and
   the D3 setting of simulation_config.py, built by the same code as for the impacts
3. Construct a slab with the desired number of layers and supercell dimensions
4. Optionally create an exposed-edge structure (partial top layer)
5. Add vacuum padding and save as extended XYZ
"""
import argparse
import os
import sys
import numpy as np

# Ensure the core modules (simulation_config, one level up) are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Structure generation
# ---------------------------------------------------------------------------

def build_bulk_ws2(mp_id="mp-224"):
    """Load bulk 2H-WS2 structure from cached Materials Project data.

    The structure JSON ships next to this script so compute nodes without
    internet can read it offline.
    """
    from pymatgen.core import Structure

    cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "WS2_mp-224.json")

    if os.path.exists(cache_path):
        print(f"Loading {mp_id} from cached file: {cache_path}")
        structure = Structure.from_file(cache_path)
    else:
        print(f"Cache not found. Fetching {mp_id} from Materials Project API...")
        from mp_api.client import MPRester
        with MPRester() as mpr:
            structure = mpr.get_structure_by_material_id(mp_id)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        structure.to(filename=cache_path)
        print(f"  Cached to {cache_path}")

    print(f"Built bulk 2H-WS2: {len(structure)} atoms")
    print(f"  Lattice: a = {structure.lattice.a:.4f} A, c = {structure.lattice.c:.4f} A")
    for sp in set(structure.species):
        n = sum(1 for s in structure.species if s == sp)
        print(f"  {sp}: {n}")

    return structure


# ---------------------------------------------------------------------------
# Calculator
# ---------------------------------------------------------------------------

def setup_calculator(atoms):
    """The calculator of the impact run, built by MDEngine from simulation_config.py:
    the same model family, weights (checkpoint or custom calculator file) and D3
    setting. run.sh writes the settings of the run into simulation_config.py before it
    calls this script, so the slab is relaxed with the potential that then runs the
    impacts. ZBL is left out: it acts on noble-gas atoms only, and the slab has none.
    """
    from simulation_config import SimulationConfig
    from md_engine import MDEngine

    config = SimulationConfig()
    config.use_zbl = False
    print(f"Setting up calculator: model_family={config.model_family}, "
          f"use_d3={config.use_d3}, checkpoint={config.checkpoint_path}")
    calculator = MDEngine(config, atoms, []).calculator
    return calculator, config


# ---------------------------------------------------------------------------
# VC-relax
# ---------------------------------------------------------------------------

def relax_bulk(structure, calculator, fmax=0.01, max_steps=500):
    """Variable-cell relaxation of the bulk unit cell."""
    from pymatgen.io.ase import AseAtomsAdaptor
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calculator
    atoms.set_pbc([True, True, True])

    print(f"\nVC-relax (fmax = {fmax} eV/A, max {max_steps} steps) ...")
    print(f"  Initial energy : {atoms.get_potential_energy():.4f} eV")
    print(f"  Initial max |F|: {np.max(np.abs(atoms.get_forces())):.4f} eV/A")

    ecf = FrechetCellFilter(atoms)
    opt = BFGS(ecf, logfile="-")
    opt.run(fmax=fmax, steps=max_steps)

    relaxed_structure = AseAtomsAdaptor.get_structure(atoms)

    print(f"\nRelaxation complete ({opt.nsteps} steps):")
    print(f"  Final energy: {atoms.get_potential_energy():.4f} eV")
    print(
        f"  Relaxed lattice: a = {relaxed_structure.lattice.a:.4f} A, "
        f"c = {relaxed_structure.lattice.c:.4f} A"
    )

    return relaxed_structure


# ---------------------------------------------------------------------------
# Slab construction
# ---------------------------------------------------------------------------

def build_slab(relaxed_bulk, nx, ny, nz, vacuum_top, exposed=False, top_nx=None):
    """Construct a WS2 slab from the relaxed bulk cell.

    Parameters
    ----------
    relaxed_bulk : pymatgen.core.Structure
        Relaxed bulk 2H-WS2 (6 atoms, 2 layers per cell).
    nx, ny : int
        In-plane supercell dimensions (number of primitive cells).
    nz : int
        Number of WS2 monolayers.
    vacuum_top : float
        Vacuum padding above the slab (Angstrom).
    exposed : bool
        If True, create a partial top layer (3 edges touching the
        simulation box, 1 exposed step edge).
    top_nx : int or None
        Number of unit cells to keep in the top layer along a1.
        Defaults to nx (full layer) when not specified.
    """
    from pymatgen.io.ase import AseAtomsAdaptor
    from ase import Atoms

    structure = relaxed_bulk.copy()

    # Each bulk conventional cell contains 2 monolayers (2H polytype).
    n_bulk_z = (nz + 1) // 2  # number of bulk cells needed in z

    if n_bulk_z > 1:
        structure.make_supercell([1, 1, n_bulk_z])

    # If nz is odd we have one excess layer -> remove the topmost 3 atoms
    if nz % 2 == 1:
        z_cart = [site.coords[2] for site in structure]
        top_indices = sorted(
            range(len(structure)), key=lambda i: z_cart[i], reverse=True
        )[:3]
        structure.remove_sites(top_indices)

    # In-plane supercell
    structure.make_supercell([nx, ny, 1])

    full_count = len(structure)
    print(f"\nSlab: {nx}x{ny}x{nz} -> {full_count} atoms")

    # Convert to ASE
    atoms = AseAtomsAdaptor.get_atoms(structure)

    # --- Exposed-edge mode ---------------------------------------------------
    if exposed and nz >= 2:
        positions = atoms.get_positions()
        z_coords = positions[:, 2]
        z_mid = (z_coords.min() + z_coords.max()) / 2.0
        top_mask = z_coords > z_mid

        frac = atoms.get_scaled_positions()

        n_keep_a1 = top_nx if top_nx is not None else nx
        keep = np.ones(len(atoms), dtype=bool)
        for i in range(len(atoms)):
            if top_mask[i]:
                col = int(np.floor(frac[i, 0] * nx + 1e-6)) % nx
                if col >= n_keep_a1:
                    keep[i] = False

        kept_symbols = [atoms[i].symbol for i in range(len(atoms)) if keep[i]]
        kept_positions = positions[keep]

        atoms = Atoms(
            symbols=kept_symbols,
            positions=kept_positions,
            cell=atoms.get_cell(),
            pbc=[True, True, True],
        )

        print(
            f"  Exposed mode: removed {full_count - len(atoms)} top-layer atoms "
            f"(base {nx}x{ny}, top {n_keep_a1}x{ny})"
        )

    print(f"  Total atoms: {len(atoms)}")

    # --- Adjust cell for vacuum ----------------------------------------------
    positions = atoms.get_positions()
    cell = atoms.get_cell().array.copy()

    z_min = positions[:, 2].min()
    z_max = positions[:, 2].max()
    slab_thickness = z_max - z_min

    c_vec = cell[2]
    c_len = np.linalg.norm(c_vec)
    c_dir = c_vec / max(c_len, 1e-12)
    new_c_len = slab_thickness + vacuum_top
    cell[2] = c_dir * new_c_len
    atoms.set_cell(cell, scale_atoms=False)

    # Shift slab so bottom sits at z = 0
    positions[:, 2] -= z_min
    atoms.set_positions(positions)

    atoms.set_pbc([True, True, True])

    print(f"  Slab thickness: {slab_thickness:.3f} A")
    print(f"  Vacuum top    : {vacuum_top:.1f} A")
    print(f"  Cell height   : {new_c_len:.3f} A")

    return atoms


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def save_extended_xyz(atoms, filepath):
    """Write an OVITO-compatible extended XYZ file."""
    positions = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()
    cell = atoms.get_cell()

    with open(filepath, "w") as fh:
        fh.write(f"{len(atoms)}\n")

        lattice_str = " ".join(f"{x:.6f}" for x in cell.flatten())
        pbc_str = " ".join("T" if p else "F" for p in atoms.get_pbc())
        fh.write(
            f'Lattice="{lattice_str}" '
            f'Properties=species:S:1:pos:R:3 pbc="{pbc_str}"\n'
        )

        for sym, pos in zip(symbols, positions):
            fh.write(f"{sym:2s} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f}\n")

    # Summary
    species_count = {}
    for s in symbols:
        species_count[s] = species_count.get(s, 0) + 1
    print(f"\nSaved {filepath}  ({len(atoms)} atoms)")
    for s, n in sorted(species_count.items()):
        print(f"  {s}: {n}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate and vc-relax a WS2 slab structure"
    )
    parser.add_argument("--nx", type=int, default=5,
                        help="Supercell replication along a1 (default: 5)")
    parser.add_argument("--ny", type=int, default=5,
                        help="Supercell replication along a2 (default: 5)")
    parser.add_argument("--nz", type=int, default=2,
                        help="Number of WS2 monolayers (default: 2)")
    parser.add_argument("--vacuum-top", type=float, default=None,
                        help="Vacuum above slab in A (default: from config)")
    parser.add_argument("--output", default="initial_structure.xyz",
                        help="Output XYZ file path")
    parser.add_argument("--fmax", type=float, default=0.01,
                        help="Force convergence for vc-relax (eV/A)")
    parser.add_argument("--exposed", action="store_true",
                        help="Create exposed-edge structure "
                             "(partial top layer on nx x ny base)")
    parser.add_argument("--top-nx", type=int, default=None,
                        help="Top layer size along a1 (default: same as nx). "
                             "Implies --exposed.")
    args = parser.parse_args()

    # --top-nx implies --exposed
    if args.top_nx is not None:
        args.exposed = True

    # Fall back to config value for vacuum if not given on CLI
    if args.vacuum_top is None:
        from simulation_config import SimulationConfig
        args.vacuum_top = SimulationConfig().vacuum_padding_z_top

    print("=" * 60)
    print("WS2 Structure Generation & VC-Relax")
    print("=" * 60)
    print(f"  Supercell : {args.nx} x {args.ny} x {args.nz}")
    print(f"  Vacuum    : {args.vacuum_top} A")
    print(f"  Exposed   : {args.exposed}")
    print(f"  fmax      : {args.fmax} eV/A")
    print(f"  Output    : {args.output}")

    # 1. Build bulk 2H-WS2
    bulk = build_bulk_ws2()

    # 2. Set up calculator & vc-relax
    from pymatgen.io.ase import AseAtomsAdaptor
    calculator, config = setup_calculator(AseAtomsAdaptor.get_atoms(bulk))
    relaxed_bulk = relax_bulk(bulk, calculator, fmax=args.fmax)

    # 3. Build slab from relaxed bulk
    slab = build_slab(
        relaxed_bulk, args.nx, args.ny, args.nz,
        args.vacuum_top, exposed=args.exposed, top_nx=args.top_nx,
    )

    # 4. Save
    save_extended_xyz(slab, args.output)

    print("\nStructure generation complete.")


if __name__ == "__main__":
    main()
