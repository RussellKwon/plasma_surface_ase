"""When two atoms count as bonded: a bond length cutoff for every pair of elements.

physrm (the check after each cooling, see SystemSetup.remove_clusters_above_surface)
keeps a species only if it is bonded to the surface, through a chain of bonds to the
substrate. Two atoms are bonded when they are closer than bond_cutoff(a, b).

BOND_CUTOFFS lists every pair of elements in the example slabs and in the projectiles
of physics/projectiles.py, so the products of those systems are covered too (Si-F,
W-O, Al-Cl, Ga-Cl, C-F, ...). Each value is the sum of the two covalent radii of
Cordero et al., Dalton Trans. 2008, 2832 (the values in ase.data.covalent_radii) plus
BOND_TOLERANCE, which leaves room for thermal vibration and keeps van der Waals
contacts (3 A and more between heavy atoms) out. Three pairs are set by hand:
  Al-Al 3.30 A  the nearest-neighbor distance of the metal (2.86 A) is longer than
                twice the covalent radius;
  Si-Si 2.90 A  a strained bond in Si damaged by the ions (2.6 to 2.8 A) still counts,
                so damaged substrate is not taken for an unbonded species;
  F-F   1.80 A  the bond of F2 (1.41 A) is long for the covalent radius of F.
Edit a value here to change one pair.

A pair that is not listed gets the same rule from ase.data.covalent_radii. Noble gases
(He, Ne, Ar, Kr, Xe, Rn) form no bonds: a noble-gas atom is never bonded, and physrm
keeps it only when it is buried under the surface.
"""
NOBLE_GASES = {"He", "Ne", "Ar", "Kr", "Xe", "Rn"}
BOND_TOLERANCE = 0.45  # Angstrom, added to the sum of the covalent radii

# Angstrom
BOND_CUTOFFS = {
    ("H", "H"): 1.07, ("H", "B"): 1.60, ("H", "C"): 1.52, ("H", "N"): 1.47,
    ("H", "O"): 1.42, ("H", "F"): 1.33, ("H", "Al"): 1.97, ("H", "Si"): 1.87,
    ("H", "P"): 1.83, ("H", "S"): 1.81, ("H", "Cl"): 1.78, ("H", "Ti"): 2.36,
    ("H", "Cu"): 2.08, ("H", "Ga"): 1.98, ("H", "As"): 1.95, ("H", "Br"): 1.96,
    ("H", "In"): 2.18, ("H", "W"): 2.38,
    ("B", "B"): 2.13, ("B", "C"): 2.05, ("B", "N"): 2.00, ("B", "O"): 1.95,
    ("B", "F"): 1.86, ("B", "Al"): 2.50, ("B", "Si"): 2.40, ("B", "P"): 2.36,
    ("B", "S"): 2.34, ("B", "Cl"): 2.31, ("B", "Ti"): 2.89, ("B", "Cu"): 2.61,
    ("B", "Ga"): 2.51, ("B", "As"): 2.48, ("B", "Br"): 2.49, ("B", "In"): 2.71,
    ("B", "W"): 2.91,
    ("C", "C"): 1.97, ("C", "N"): 1.92, ("C", "O"): 1.87, ("C", "F"): 1.78,
    ("C", "Al"): 2.42, ("C", "Si"): 2.32, ("C", "P"): 2.28, ("C", "S"): 2.26,
    ("C", "Cl"): 2.23, ("C", "Ti"): 2.81, ("C", "Cu"): 2.53, ("C", "Ga"): 2.43,
    ("C", "As"): 2.40, ("C", "Br"): 2.41, ("C", "In"): 2.63, ("C", "W"): 2.83,
    ("N", "N"): 1.87, ("N", "O"): 1.82, ("N", "F"): 1.73, ("N", "Al"): 2.37,
    ("N", "Si"): 2.27, ("N", "P"): 2.23, ("N", "S"): 2.21, ("N", "Cl"): 2.18,
    ("N", "Ti"): 2.76, ("N", "Cu"): 2.48, ("N", "Ga"): 2.38, ("N", "As"): 2.35,
    ("N", "Br"): 2.36, ("N", "In"): 2.58, ("N", "W"): 2.78,
    ("O", "O"): 1.77, ("O", "F"): 1.68, ("O", "Al"): 2.32, ("O", "Si"): 2.22,
    ("O", "P"): 2.18, ("O", "S"): 2.16, ("O", "Cl"): 2.13, ("O", "Ti"): 2.71,
    ("O", "Cu"): 2.43, ("O", "Ga"): 2.33, ("O", "As"): 2.30, ("O", "Br"): 2.31,
    ("O", "In"): 2.53, ("O", "W"): 2.73,
    ("F", "F"): 1.80, ("F", "Al"): 2.23, ("F", "Si"): 2.13, ("F", "P"): 2.09,
    ("F", "S"): 2.07, ("F", "Cl"): 2.04, ("F", "Ti"): 2.62, ("F", "Cu"): 2.34,
    ("F", "Ga"): 2.24, ("F", "As"): 2.21, ("F", "Br"): 2.22, ("F", "In"): 2.44,
    ("F", "W"): 2.64,
    ("Al", "Al"): 3.30, ("Al", "Si"): 2.77, ("Al", "P"): 2.73, ("Al", "S"): 2.71,
    ("Al", "Cl"): 2.68, ("Al", "Ti"): 3.26, ("Al", "Cu"): 2.98, ("Al", "Ga"): 2.88,
    ("Al", "As"): 2.85, ("Al", "Br"): 2.86, ("Al", "In"): 3.08, ("Al", "W"): 3.28,
    ("Si", "Si"): 2.90, ("Si", "P"): 2.63, ("Si", "S"): 2.61, ("Si", "Cl"): 2.58,
    ("Si", "Ti"): 3.16, ("Si", "Cu"): 2.88, ("Si", "Ga"): 2.78, ("Si", "As"): 2.75,
    ("Si", "Br"): 2.76, ("Si", "In"): 2.98, ("Si", "W"): 3.18,
    ("P", "P"): 2.59, ("P", "S"): 2.57, ("P", "Cl"): 2.54, ("P", "Ti"): 3.12,
    ("P", "Cu"): 2.84, ("P", "Ga"): 2.74, ("P", "As"): 2.71, ("P", "Br"): 2.72,
    ("P", "In"): 2.94, ("P", "W"): 3.14,
    ("S", "S"): 2.55, ("S", "Cl"): 2.52, ("S", "Ti"): 3.10, ("S", "Cu"): 2.82,
    ("S", "Ga"): 2.72, ("S", "As"): 2.69, ("S", "Br"): 2.70, ("S", "In"): 2.92,
    ("S", "W"): 3.12,
    ("Cl", "Cl"): 2.49, ("Cl", "Ti"): 3.07, ("Cl", "Cu"): 2.79, ("Cl", "Ga"): 2.69,
    ("Cl", "As"): 2.66, ("Cl", "Br"): 2.67, ("Cl", "In"): 2.89, ("Cl", "W"): 3.09,
    ("Ti", "Ti"): 3.65, ("Ti", "Cu"): 3.37, ("Ti", "Ga"): 3.27, ("Ti", "As"): 3.24,
    ("Ti", "Br"): 3.25, ("Ti", "In"): 3.47, ("Ti", "W"): 3.67,
    ("Cu", "Cu"): 3.09, ("Cu", "Ga"): 2.99, ("Cu", "As"): 2.96, ("Cu", "Br"): 2.97,
    ("Cu", "In"): 3.19, ("Cu", "W"): 3.39,
    ("Ga", "Ga"): 2.89, ("Ga", "As"): 2.86, ("Ga", "Br"): 2.87, ("Ga", "In"): 3.09,
    ("Ga", "W"): 3.29,
    ("As", "As"): 2.83, ("As", "Br"): 2.84, ("As", "In"): 3.06, ("As", "W"): 3.26,
    ("Br", "Br"): 2.85, ("Br", "In"): 3.07, ("Br", "W"): 3.27,
    ("In", "In"): 3.29, ("In", "W"): 3.49,
    ("W", "W"): 3.69,
}


def bond_cutoff(a, b):
    """Largest distance (Angstrom) at which elements a and b count as bonded; 0 when
    either is a noble gas."""
    if a in NOBLE_GASES or b in NOBLE_GASES:
        return 0.0
    if (a, b) in BOND_CUTOFFS:
        return BOND_CUTOFFS[(a, b)]
    if (b, a) in BOND_CUTOFFS:
        return BOND_CUTOFFS[(b, a)]
    from ase.data import atomic_numbers, covalent_radii
    return float(covalent_radii[atomic_numbers[a]] + covalent_radii[atomic_numbers[b]]
                 + BOND_TOLERANCE)
