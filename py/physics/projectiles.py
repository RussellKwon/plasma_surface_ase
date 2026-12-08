"""Projectile (incoming species) registry for bombardment simulations.

This is where the ions of your plasma are logged: for the etchant gas you model,
list the species it breaks into (for example Cl and Cl2 for a Cl2 plasma, BCl2 for
a BCl3 plasma). Each entry holds the elements, total mass and geometry of one
species. Any element symbol that is not listed is a monatomic projectile with its
standard mass (see get_projectile), so only molecules need an entry in PROJECTILES.
"""
from dataclasses import dataclass

import numpy as np
from ase import Atoms


@dataclass(frozen=True)
class Projectile:
    """An incoming projectile species.

    name        : registry key, e.g. "O2", "Cl".
    elements    : tuple of element symbols, e.g. ("O","O"), ("B","Cl"), ("Cl",).
    total_mass  : summed mass in amu (used to convert impact energy -> speed).
    bond_length : Å between the two atoms of a diatomic (0.0 for monatomic).
    inert       : noble-gas flag; no projectile in this package sets it
                  (informational only).
    geometry    : (N,3) COM-centered local coordinates for a polyatomic
                  (None for mono-/diatomics, which are built from bond_length).
    """
    name: str
    elements: tuple
    total_mass: float
    bond_length: float = 0.0
    inert: bool = False
    geometry: object = None

    @property
    def formula(self):
        return "".join(self.elements)

    @property
    def is_diatomic(self):
        return len(self.elements) == 2

    @property
    def is_polyatomic(self):
        return len(self.elements) > 2


def _bent_ab2(bond_length, angle_deg, mass_a, mass_b):
    """COM-centered coordinates of a bent A-B2 molecule, apex A on top (+z)."""
    half = np.radians(angle_deg) / 2.0
    dx, dz = bond_length * np.sin(half), bond_length * np.cos(half)
    pos = np.array([[0.0, 0.0, 0.0], [dx, 0.0, -dz], [-dx, 0.0, -dz]])
    masses = np.array([mass_a, mass_b, mass_b])
    return pos - (masses[:, None] * pos).sum(axis=0) / masses.sum()


PROJECTILES = {
    "O":   Projectile("O",   ("O",),       total_mass=15.999),
    "O2":  Projectile("O2",  ("O", "O"),   total_mass=31.998, bond_length=1.21),
    "Cl":  Projectile("Cl",  ("Cl",),      total_mass=35.453),
    "Cl2": Projectile("Cl2", ("Cl", "Cl"), total_mass=70.906, bond_length=1.99),
    "B":   Projectile("B",   ("B",),       total_mass=10.811),
    "BCl": Projectile("BCl", ("B", "Cl"),  total_mass=46.264, bond_length=1.72),
    # BCl2 is the dominant ion of a BCl3 plasma (QMS, Sha & Chang 2003; inferred
    # by Wang & Donnelly 2008) and, with Cl, one of its two main neutral fragments. Simulated neutral like
    # every other projectile here (the MLIP has no charge). Bent X(2A1) molecule:
    # B-Cl 1.74 Å (the BCl3 gas-phase value) and Cl-B-Cl 125°, injected rigid.
    "BCl2": Projectile("BCl2", ("B", "Cl", "Cl"), total_mass=81.717,
                       bond_length=1.74,
                       geometry=_bent_ab2(1.74, 125.0, 10.811, 35.453)),
    # BCl3, the parent molecule: the majority neutral of a BCl3 plasma, and BCl3+ is
    # ~1/5 of BCl2+ by the 15 eV ionization cross sections (Sha & Chang 2003 Table II).
    # Planar D3h, B-Cl 1.74 Å, injected rigid; B is the COM by symmetry.
    "BCl3": Projectile("BCl3", ("B", "Cl", "Cl", "Cl"), total_mass=117.170,
                       bond_length=1.74,
                       geometry=np.array([[0.0, 0.0, 0.0]] +
                                         [[1.74 * np.cos(a), 1.74 * np.sin(a), 0.0]
                                          for a in np.radians([0.0, 120.0, 240.0])])),
}


def get_projectile(name):
    """Look up a Projectile by name, with a helpful error on typos."""
    if name in PROJECTILES:
        return PROJECTILES[name]
    # any other element symbol is a monatomic projectile with its standard mass
    from ase.data import atomic_masses, atomic_numbers
    if name in atomic_numbers:
        return Projectile(name, (name,), total_mass=float(atomic_masses[atomic_numbers[name]]))
    raise ValueError(
        f"Unknown projectile {name!r}. Use an element symbol or one of "
        f"{sorted(PROJECTILES)} (add molecules to PROJECTILES)."
    )


def build_atoms(projectile, com_xyz, orientation_dir=None, orientation_rot=None):
    """Build the incoming projectile as an ASE Atoms object centered at com_xyz.

    For a monatomic projectile the single atom sits at com_xyz. For a diatomic
    the two atoms straddle the COM along ``orientation_dir`` (a 3-vector; it is
    normalized internally), each at its mass-weighted distance from it:
    first element at com + L·m2/(m1+m2)·d, second at com − L·m1/(m1+m2)·d. A polyatomic is
    placed at its stored ``geometry`` turned by ``orientation_rot`` (a 3x3
    rotation matrix), which is the polyatomic analogue of orientation_dir.

    Returns (Atoms, list_of_local_indices).
    """
    com = np.asarray(com_xyz, dtype=float)
    if projectile.is_polyatomic:
        if orientation_rot is None:
            raise ValueError(
                f"Polyatomic projectile {projectile.name!r} needs an orientation_rot"
            )
        rot = np.asarray(orientation_rot, dtype=float)
        positions = com + np.asarray(projectile.geometry, dtype=float) @ rot.T
        atoms = Atoms(projectile.formula, positions=positions)
        return atoms, list(range(len(projectile.elements)))

    if not projectile.is_diatomic:
        atoms = Atoms(projectile.formula, positions=[com])
        return atoms, [0]

    if orientation_dir is None:
        raise ValueError(f"Diatomic projectile {projectile.name!r} needs an orientation_dir")
    d = np.asarray(orientation_dir, dtype=float)
    d = d / np.linalg.norm(d)
    # Each atom is offset from the center of mass by the other atom's share of the
    # total mass, so a heteronuclear molecule (BCl) has its center of mass, not its
    # bond midpoint, at com_xyz. For a homonuclear one both shares are one half.
    atoms = Atoms(projectile.formula, positions=[com, com])
    m1, m2 = atoms.get_masses()
    length = projectile.bond_length
    atoms.positions[0] = com + length * m2 / (m1 + m2) * d
    atoms.positions[1] = com - length * m1 / (m1 + m2) * d
    return atoms, [0, 1]
