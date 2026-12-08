"""Projectile (incoming species) registry for bombardment simulations.

This is where the ions of your plasma are logged: for the etchant gas you model,
list the species it breaks into (for example Cl and Cl2 for a Cl2 plasma, BCl2 for
a BCl3 plasma). Each entry holds the elements, total mass and geometry of one
species. Any element symbol that is not listed is a monatomic projectile with its
standard mass (see get_projectile), so only molecules need an entry in PROJECTILES.

The molecules below are the main ions of the common processing gases (see
docs/references.md for which gas forms which ion, and the sources). Every projectile
is simulated as the neutral molecule (the potential carries no charge), injected rigid,
at its gas-phase equilibrium geometry; bond lengths and angles are rounded experimental
values of the neutral molecules (NIST Computational Chemistry Comparison and Benchmark
Database) unless a comment says otherwise. An ion that has no stable neutral form, such
as H3+, has no entry: simulate it as its atoms, each with its share of the energy.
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


def _mass(elements):
    """Summed standard atomic masses (amu) of a tuple of element symbols."""
    from ase.data import atomic_masses, atomic_numbers
    return float(sum(atomic_masses[atomic_numbers[e]] for e in elements))


def _com_centered(elements, pos):
    """Shift positions so the center of mass of `elements` is at the origin."""
    from ase.data import atomic_masses, atomic_numbers
    pos = np.asarray(pos, dtype=float)
    masses = np.array([atomic_masses[atomic_numbers[e]] for e in elements])
    return pos - (masses[:, None] * pos).sum(axis=0) / masses.sum()


def _diatomic(name, a, b, bond_length):
    """A diatomic A-B (built from bond_length by build_atoms)."""
    return Projectile(name, (a, b), total_mass=_mass((a, b)), bond_length=bond_length)


def _bent(name, a, b, bond_length, angle_deg):
    """A bent A-B2 molecule, B-A-B angle `angle_deg`."""
    elements = (a, b, b)
    return Projectile(name, elements, total_mass=_mass(elements), bond_length=bond_length,
                      geometry=_com_centered(elements, _bent_ab2(bond_length, angle_deg, 1.0, 1.0)))


def _pyramid_b3(bond_length, angle_deg):
    """The three B positions of an A-B3 group with A at the origin and the B below it
    (-z), three equal bonds and B-A-B angles `angle_deg` (planar at 120 degrees)."""
    # angle between each bond and the -z axis: cos(angle) = 1 - 1.5 sin^2(tilt)
    sin_tilt = min(1.0, np.sqrt((1.0 - np.cos(np.radians(angle_deg))) / 1.5))
    cos_tilt = np.sqrt(1.0 - sin_tilt ** 2)
    return [[bond_length * sin_tilt * np.cos(phi), bond_length * sin_tilt * np.sin(phi),
             -bond_length * cos_tilt] for phi in np.radians([0.0, 120.0, 240.0])]


def _ab3(name, a, b, bond_length, angle_deg):
    """An A-B3 molecule with three equal bonds and B-A-B angles `angle_deg`: planar at
    120 degrees, a pyramid with A on top (+z) below that."""
    pos = [[0.0, 0.0, 0.0]] + _pyramid_b3(bond_length, angle_deg)
    elements = (a, b, b, b)
    return Projectile(name, elements, total_mass=_mass(elements), bond_length=bond_length,
                      geometry=_com_centered(elements, pos))


def _ab4_tetrahedral(name, a, b, bond_length):
    """A tetrahedral A-B4 molecule, A at the center."""
    d = bond_length / np.sqrt(3.0)
    pos = [[0.0, 0.0, 0.0], [d, d, d], [d, -d, -d], [-d, d, -d], [-d, -d, d]]
    elements = (a,) + (b,) * 4
    return Projectile(name, elements, total_mass=_mass(elements), bond_length=bond_length,
                      geometry=_com_centered(elements, pos))


def _ab5_square_pyramid(name, a, b, bond_length):
    """An A-B5 square pyramid (an octahedral AB6 with one B removed), A at the center."""
    L = bond_length
    pos = [[0.0, 0.0, 0.0], [0.0, 0.0, L], [L, 0.0, 0.0], [-L, 0.0, 0.0],
           [0.0, L, 0.0], [0.0, -L, 0.0]]
    elements = (a,) + (b,) * 5
    return Projectile(name, elements, total_mass=_mass(elements), bond_length=bond_length,
                      geometry=_com_centered(elements, pos))


def _molecule(name, elements, pos):
    """Any polyatomic from explicit coordinates (Angstrom; atom 1 bonded to atom 0),
    centered on its center of mass."""
    elements = tuple(elements)
    pos = np.asarray(pos, dtype=float)
    return Projectile(name, elements, total_mass=_mass(elements),
                      bond_length=float(np.linalg.norm(pos[1] - pos[0])),
                      geometry=_com_centered(elements, pos))


def _staggered_a2b6(r_aa, r_ab, angle_baa_deg):
    """Coordinates of a staggered A2B6 molecule (ethane-like): A1 at the origin, A2 on
    -z, then the three B of A1 and the three B of A2, with B-A-A angles angle_baa_deg."""
    t = np.radians(180.0 - angle_baa_deg)    # angle of each A1-B bond from +z
    pos = [[0.0, 0.0, 0.0], [0.0, 0.0, -r_aa]]
    for phi in np.radians([0.0, 120.0, 240.0]):
        pos.append([r_ab * np.sin(t) * np.cos(phi), r_ab * np.sin(t) * np.sin(phi),
                    r_ab * np.cos(t)])
    for phi in np.radians([60.0, 180.0, 300.0]):
        pos.append([r_ab * np.sin(t) * np.cos(phi), r_ab * np.sin(t) * np.sin(phi),
                    -r_aa - r_ab * np.cos(t)])
    return np.array(pos)


def _rotated(u, angle_deg):
    """The 2D vector u (x, y) turned by angle_deg in the xy plane, as an (x, y, 0) array."""
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c, 0.0])


def _c2f4(r_cc, r_cf, fcf_deg):
    """Planar CF2=CF2: C, C, then the two F of each C."""
    x, h = r_cc / 2.0, np.radians(fcf_deg / 2.0)
    return np.array([[x, 0.0, 0.0], [-x, 0.0, 0.0],
                     [x + r_cf * np.cos(h), r_cf * np.sin(h), 0.0],
                     [x + r_cf * np.cos(h), -r_cf * np.sin(h), 0.0],
                     [-x - r_cf * np.cos(h), r_cf * np.sin(h), 0.0],
                     [-x - r_cf * np.cos(h), -r_cf * np.sin(h), 0.0]])


def _allyl_x5(r_cc, ccc_deg, r_cx, xcx_deg):
    """Planar allyl skeleton C3X5: the central C, the two end C, the X of the central C
    (on the outer bisector), then the two X of each end C (X-C-X angle xcx_deg, both
    C-C-X angles equal, so each end group is planar)."""
    h = np.radians(ccc_deg / 2.0)
    c2 = np.zeros(3)
    c1 = r_cc * np.array([np.sin(h), -np.cos(h), 0.0])
    c3 = r_cc * np.array([-np.sin(h), -np.cos(h), 0.0])
    pos = [c2, c1, c3, [0.0, r_cx, 0.0]]
    ccx = (360.0 - xcx_deg) / 2.0
    for end in (c1, c3):
        u = (c2 - end) / r_cc
        pos += [end + r_cx * _rotated(u, ccx), end + r_cx * _rotated(u, -ccx)]
    return np.array(pos)


def _sf4_seesaw(r_ax, r_eq, ax_deg, eq_deg):
    """SF4 (seesaw): S, the two axial F (bent away from the lone pair on +x), then the
    two equatorial F."""
    a = np.radians((180.0 - ax_deg) / 2.0)   # tilt of each axial bond toward -x
    e = np.radians(eq_deg / 2.0)
    return np.array([[0.0, 0.0, 0.0],
                     [-r_ax * np.sin(a), 0.0, r_ax * np.cos(a)],
                     [-r_ax * np.sin(a), 0.0, -r_ax * np.cos(a)],
                     [-r_eq * np.cos(e), r_eq * np.sin(e), 0.0],
                     [-r_eq * np.cos(e), -r_eq * np.sin(e), 0.0]])


def _linear(name, elements, bond_lengths):
    """A linear polyatomic, atoms along z in the order of `elements`."""
    z = np.concatenate([[0.0], np.cumsum(bond_lengths)])
    pos = [[0.0, 0.0, zi] for zi in z]
    return Projectile(name, tuple(elements), total_mass=_mass(elements),
                      bond_length=float(bond_lengths[0]), geometry=_com_centered(elements, pos))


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

    # Fluorocarbon plasmas (CF4, C2F6, c-C4F8, CHF3): CF3+ dominates at low plasma
    # density; CF2+, CF+ (and C+, F+) at high density. CHF2+ from CHF3 and C2F6,
    # C2F5+ in CF4 and C2F6 ion spectra, C2F4+ and C3F5+ from c-C4F8.
    "CF":   _diatomic("CF", "C", "F", 1.27),
    "CF2":  _bent("CF2", "C", "F", 1.30, 105.0),
    "CF3":  _ab3("CF3", "C", "F", 1.32, 111.0),       # pyramidal radical
    # CHF2: CHF3 without one F (C-H 1.10 Å, C-F 1.33 Å, F-C-F 108.8°, the CHF3 values).
    "CHF2": _molecule("CHF2", ("C", "H", "F", "F"),
                      [[0.0, 0.0, 0.0], [0.0, 0.0, 1.10]] + _pyramid_b3(1.33, 108.8)[:2]),
    # C2F5: C2F6 without one F (staggered; C-C 1.55 Å, C-F 1.33 Å, F-C-C 110°, the
    # C2F6 values).
    "C2F5": _molecule("C2F5", ("C", "C") + ("F",) * 5,
                      np.delete(_staggered_a2b6(1.55, 1.33, 110.0), 2, axis=0)),
    # C2F4, a stable molecule: planar, C=C 1.31 Å, C-F 1.32 Å, F-C-F 112.4°.
    "C2F4": _molecule("C2F4", ("C", "C") + ("F",) * 4, _c2f4(1.31, 1.32, 112.4)),
    # C3F5, the perfluoroallyl radical, has no measured structure. Approximated as the
    # planar allyl skeleton (C-C 1.39 Å, C-C-C 124.6°, the C3H5 values) with the C-F
    # 1.32 Å and F-C-F 112° of C2F4.
    "C3F5": _molecule("C3F5", ("C", "C", "C") + ("F",) * 5,
                      _allyl_x5(1.39, 124.6, 1.32, 112.0)),
    # SF6 plasmas: SF5+ is the main positive ion, then SF3+. Neutral SF5 approximated as
    # SF6 without one F (S-F 1.56 Å, the SF6 value; 90° angles).
    "SF5":  _ab5_square_pyramid("SF5", "S", "F", 1.56),
    # SF3: SF4 without one equatorial F (S-F axial 1.65 Å and equatorial 1.55 Å,
    # F-S-F axial 173.1°, the SF4 values).
    "SF3":  _molecule("SF3", ("S", "F", "F", "F"),
                      _sf4_seesaw(1.65, 1.55, 173.1, 101.6)[:4]),
    # NF3 plasmas: NF2+, NF+.
    "NF":   _diatomic("NF", "N", "F", 1.32),
    "NF2":  _bent("NF2", "N", "F", 1.35, 103.0),
    # Halogen and hydrogen halide gases: HF, F2, Br2, HBr.
    "HF":   _diatomic("HF", "H", "F", 0.92),
    "F2":   _diatomic("F2", "F", "F", 1.41),
    "Br2":  _diatomic("Br2", "Br", "Br", 2.28),
    "HBr":  _diatomic("HBr", "H", "Br", 1.41),
    # Nitrogen and hydrogen gases: N2, H2, NH3 and NH2.
    "N2":   _diatomic("N2", "N", "N", 1.10),
    "H2":   _diatomic("H2", "H", "H", 0.74),
    "NH2":  _bent("NH2", "N", "H", 1.02, 103.0),
    "NH3":  _ab3("NH3", "N", "H", 1.01, 107.0),
    # Hydrocarbon gases: CH4 gives CHx+ (x = 0 to 5) and C2Hx+, C2H5+ the main one at
    # higher pressure. CH5+ has no stable neutral form (simulate it as its atoms).
    "CH4":  _ab4_tetrahedral("CH4", "C", "H", 1.09),
    "CH3":  _ab3("CH3", "C", "H", 1.08, 120.0),       # planar radical
    "CH2":  _bent("CH2", "C", "H", 1.08, 134.0),     # triplet ground state
    "CH":   _diatomic("CH", "C", "H", 1.12),
    # C2H5: C2H6 without one H (staggered; C-C 1.53 Å, C-H 1.09 Å, H-C-C 111°, the
    # C2H6 values).
    "C2H5": _molecule("C2H5", ("C", "C") + ("H",) * 5,
                      np.delete(_staggered_a2b6(1.53, 1.09, 111.0), 2, axis=0)),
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


# Light atoms. At normal incidence an H or He ion can go straight down an open channel of
# a crystalline slab and leave through the bottom with all of its energy (the MD has no
# electronic stopping, which slows light ions the most). When that happens, the run is
# deleted and run again with these atoms taken out of the ions (README, Example
# substrates; the restart is in run.sh).
LIGHT_ELEMENTS = ("H", "He")


def _ion_entries(spec):
    """The (name, weight) entries of an ion setting: "HF", or a mixture "H:1,F:1,HF:1"."""
    entries = []
    for pair in str(spec or "").split(","):
        name, _, weight = pair.strip().partition(":")
        if name.strip():
            entries.append((name.strip(), float(weight) if weight.strip() else 1.0))
    return entries


def has_light_atoms(spec):
    """True when an ion of the setting `spec` holds an H or He atom."""
    return any(set(get_projectile(name).elements) & set(LIGHT_ELEMENTS)
               for name, _ in _ion_entries(spec))


def without_light_atoms(spec):
    """
    The ion setting `spec` with the light atoms taken out of every ion.

    H and He ions are dropped, and a molecule loses its light atoms: HF becomes F, HBr
    becomes Br, CHF2 becomes CF2. Ions that become the same species add their weights
    ("H:1,F:1,HF:1" becomes "F"; "CF3:1,CHF2:1,CF2:1" becomes "CF3:1,CF2:2"). Returns ""
    when no ion is left. Raises ValueError when what is left of a molecule is neither one
    atom nor a molecule of PROJECTILES (add it there, or set the ions yourself).
    """
    from collections import Counter
    merged = {}
    for name, weight in _ion_entries(spec):
        rest = Counter(e for e in get_projectile(name).elements if e not in LIGHT_ELEMENTS)
        if not rest:
            continue
        if sum(rest.values()) == 1:
            new = next(iter(rest))
        else:
            matches = [key for key, p in PROJECTILES.items() if Counter(p.elements) == rest]
            if not matches:
                formula = "".join(f"{e}{n if n > 1 else ''}" for e, n in rest.items())
                raise ValueError(
                    f"{name} without its light atoms is {formula}, which is not in "
                    "PROJECTILES: add it there, or set the ions yourself")
            new = matches[0]
        merged[new] = merged.get(new, 0.0) + weight
    if len(merged) == 1:
        return next(iter(merged))
    return ",".join(f"{name}:{weight:g}" for name, weight in merged.items())
