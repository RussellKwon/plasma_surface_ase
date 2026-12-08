"""Hybrid UMA + ZBL calculator for noble-gas ions.

A machine learning interatomic potential has no training data for a noble-gas atom
inside a solid, and no data at all for the short distances of a hard collision, so on its
own it lets a fast noble-gas ion travel much too deep. Here the noble-gas atoms
interact with every other atom through the ZBL universal screened-Coulomb
repulsion only, and the potential (UMA, with D3 when it is on) is evaluated on
the other atoms alone:

    E = E_model(atoms without the noble gas)
        + sum over (noble gas, other atom) pairs of V_ZBL(r) * taper(r)

    V_ZBL(r) = KE2 * Z1 * Z2 / r * phi(r / a)
    phi(x)   = 0.1818 e^-3.2x + 0.5099 e^-0.9423x + 0.2802 e^-0.4029x + 0.02817 e^-0.2016x
    a        = 0.8854 a0 / (Z1^0.23 + Z2^0.23)

The taper is a cosine switch from 1 at r_inner to 0 at r_outer. Two noble-gas
atoms do not interact. A noble gas forms no bonds, so nothing chemical is lost;
ZBL is not applied to reactive ions (O, Cl, ...), whose bonding the model must
describe.

Units: distances in Angstrom, energies in eV, forces in eV/Angstrom.
"""

from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.data import atomic_numbers
from ase.neighborlist import neighbor_list

KE2 = 14.3996          # e^2 / (4 pi eps0) in eV * Angstrom
A0 = 0.529177          # Bohr radius in Angstrom
ZBL_A = np.array([0.1818, 0.5099, 0.2802, 0.02817])  # phi(x) prefactors
ZBL_B = np.array([3.2, 0.9423, 0.4029, 0.2016])      # phi(x) decay constants

NOBLE_GASES = ("He", "Ne", "Ar", "Kr", "Xe", "Rn")


def zbl_energy_and_derivative(r, z1, z2):
    """Untapered ZBL pair energy V(r) (eV) and dV/dr (eV/Angstrom); r, z1, z2 are arrays."""
    a = 0.8854 * A0 / (z1 ** 0.23 + z2 ** 0.23)
    x = (r / a)[:, None]
    terms = ZBL_A * np.exp(-ZBL_B * x)
    phi = terms.sum(axis=1)
    dphi = (-ZBL_B * terms).sum(axis=1)
    pref = KE2 * z1 * z2
    v = pref / r * phi
    dv = pref * (dphi / (a * r) - phi / r ** 2)
    return v, dv


def cosine_taper(r, r_inner, r_outer):
    """Taper f(r) and df/dr: 1 below r_inner, 0 above r_outer, half a cosine in between."""
    t = np.clip((r - r_inner) / (r_outer - r_inner), 0.0, 1.0)
    f = 0.5 * (1.0 + np.cos(np.pi * t))
    df = -0.5 * np.pi / (r_outer - r_inner) * np.sin(np.pi * t)
    return f, df


class HybridZBLCalculator(Calculator):
    """
    The model for all atoms except the noble gases, plus ZBL for noble-gas pairs.

    Parameters
    ----------
    model_calc
        The calculator for the atoms that are not noble gases (UMA, or UMA + D3).
    r_inner, r_outer
        Start and end of the cosine taper of the ZBL term (Angstrom).
    zbl_species
        Elements treated through ZBL only. Default: the noble gases.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, model_calc, r_inner=5.0, r_outer=6.0, zbl_species=NOBLE_GASES, **kwargs):
        super().__init__(**kwargs)
        self.model_calc = model_calc
        self.r_inner = float(r_inner)
        self.r_outer = float(r_outer)
        self.zbl_numbers = np.array([atomic_numbers[s] for s in zbl_species])

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        """Compute the energy (eV) and forces (eV/Angstrom) into self.results."""
        super().calculate(atoms, properties, system_changes)
        numbers = self.atoms.get_atomic_numbers()
        is_zbl = np.isin(numbers, self.zbl_numbers)
        other_idx = np.where(~is_zbl)[0]

        # The model sees only the atoms that are not noble gases (same cell and pbc).
        others = self.atoms[other_idx]
        others.calc = self.model_calc
        energy = others.get_potential_energy()
        forces = np.zeros((len(self.atoms), 3))
        forces[other_idx] = others.get_forces()

        if is_zbl.any():
            zbl_energy, zbl_forces = self._zbl(numbers, is_zbl)
            energy += zbl_energy
            forces += zbl_forces

        self.results["energy"] = float(energy)
        self.results["forces"] = forces

    def _zbl(self, numbers, is_zbl):
        """Tapered ZBL energy and forces of every (noble gas, other atom) pair within r_outer."""
        i, j, d, vec = neighbor_list("ijdD", self.atoms, self.r_outer)
        # each pair once: i is the noble gas, j the other atom (vec points from i to j)
        keep = is_zbl[i] & ~is_zbl[j] & (d > 1e-10)
        i, j, d, vec = i[keep], j[keep], d[keep], vec[keep]
        forces = np.zeros((len(self.atoms), 3))
        if len(d) == 0:
            return 0.0, forces
        v, dv = zbl_energy_and_derivative(d, numbers[i].astype(float), numbers[j].astype(float))
        f, df = cosine_taper(d, self.r_inner, self.r_outer)
        energy = float(np.sum(v * f))
        # force on j: -dE/dr along the unit vector from i to j; opposite on i
        f_on_j = (-(dv * f + v * df) / d)[:, None] * vec
        np.add.at(forces, j, f_on_j)
        np.add.at(forces, i, -f_on_j)
        return energy, forces
