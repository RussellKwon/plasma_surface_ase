"""Incoming-projectile sources: what arrives at the surface at each impact.

A Source owns the per-impact random number generator and decides, for each
impact, which projectile arrives, with what kinetic energy, along what
direction, and at what lateral position:

  * FixedSource:   one ion species at a fixed energy.
  * MixtureSource: ion species drawn per impact with set weights (for example
                   Cl+ and Cl2+ from a Cl2 plasma), all at the same energy.

Both take the incidence angle from config.impact_angle_distribution (normal
incidence by default). make_source(config) picks the class from
config.source_mode. To add another kind of source (an energy distribution, for
example), subclass Source, implement next_impact, and register it in _SOURCES.

Radicals (optional, off by default). With config.radicals_per_ion > 0, radicals
arrive between the ions: species drawn from config.radical_spec (the radical
breakdown, same "species:weight" form as the ion mixture), each with a velocity
drawn from the flux of a Maxwell-Boltzmann gas at config.radical_temperature (the
cosine law in angle, mean energy 2 kT). Every arrival, ion or radical, is one impact
cycle. Which arrivals are ions is fixed by their number alone (see is_ion_arrival),
so a run has exactly the ion count it was given and a restart continues the same
sequence.

SystemSetup does the placement (center of mass from the fractional coordinates,
z = top atom + offset) and builds the Atoms with projectiles.build_atoms; the
Source only supplies the ImpactSpec.

Units: energies in eV, masses in amu. Velocities are in ASE internal units,
sqrt(eV/amu); multiply by ase.units.fs for A/fs.

Restarts: a run that resumes after N impacts draws and discards the first N
impacts (Source.skip_impacts), so impact N + 1 is the one an uninterrupted run
with the same seed would have drawn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import math
from fractions import Fraction

import numpy as np

from physics.projectiles import get_projectile

BOLTZMANN_EV = 8.617333262e-5  # eV/K

if TYPE_CHECKING:
    from ase import Atoms

    from physics.projectiles import Projectile
    from simulation_config import SimulationConfig


@dataclass
class ImpactSpec:
    """
    Everything SystemSetup needs to place one incoming projectile.

    SystemSetup.add_incoming_ion centers the projectile at frac_xy (fractions of
    the two in-plane cell vectors) and config.z_offset above the current surface,
    and gives every projectile atom the same `velocity` (no rotation or vibration).
    """

    projectile: object          # projectiles.Projectile
    energy_eV: float            # kinetic energy (for logging)
    velocity: np.ndarray        # 3-vector in ASE internal units (sqrt(eV/amu))
    frac_xy: tuple              # (frac_a, frac_b) for COM lateral placement
    orientation_dir: object = None  # unit 3-vector for diatomic, else None
    orientation_rot: object = None  # 3x3 rotation matrix for polyatomic, else None
    kind: str = "ion"           # "ion" or "radical"


def parse_spec(spec: str, what: str) -> tuple[list, np.ndarray]:
    """
    Parse a breakdown such as "Cl:3,Cl2:2" into (species, probabilities).

    Comma-separated "species:weight" entries; a missing weight counts as 1.0 and empty
    entries are skipped. Raises ValueError for an empty spec, an unknown species, or
    weights whose sum is not positive.
    """
    names, weights = [], []
    for pair in (spec or "").split(","):
        pair = pair.strip()
        if not pair:
            continue
        name, _, weight_text = pair.partition(":")
        name = name.strip()
        get_projectile(name)  # validate species exists (raises on typo)
        names.append(name)
        weights.append(float(weight_text) if weight_text.strip() else 1.0)
    weights = np.array(weights, dtype=float)
    if not names:
        raise ValueError(f"{what} is empty")
    if weights.sum() <= 0 or (weights < 0).any():
        raise ValueError(f"{what} weights must be positive: {spec!r}")
    return names, weights / weights.sum()


def radical_ratio(config: SimulationConfig) -> Fraction:
    """config.radicals_per_ion as an exact fraction (denominator at most 1000)."""
    ratio = Fraction(str(getattr(config, "radicals_per_ion", 0) or 0)).limit_denominator(1000)
    if ratio < 0:
        raise ValueError(f"radicals_per_ion must be 0 or more, not {ratio}")
    return ratio


def is_ion_arrival(k: int, ratio: Fraction) -> bool:
    """
    True when arrival k (1, 2, ...) is an ion, for `ratio` radicals per ion.

    The ions are spread evenly through the arrivals: with ratio = a/b, arrival k is an
    ion when floor(k b / (a + b)) steps up from arrival k - 1, so the first k arrivals
    hold floor(k b / (a + b)) ions. With 10 radicals per ion, arrivals 11, 22, 33 ...
    are the ions; with no radicals, every arrival is an ion. Integer arithmetic, so the
    schedule is exact.
    """
    a, b = ratio.numerator, ratio.denominator
    return (k * b) // (a + b) > ((k - 1) * b) // (a + b)


def arrivals_for_ions(n_ions: int, radicals_per_ion) -> int:
    """Number of arrivals whose last one is ion number n_ions (ceil(n_ions (1 + ratio)))."""
    ratio = Fraction(str(radicals_per_ion or 0)).limit_denominator(1000)
    return int(math.ceil(n_ions * (1 + ratio)))


class Source:
    """
    Base class: owns the per-impact RNG.

    Subclasses implement next_impact. The RNG is np.random.default_rng seeded with
    config.random_seed, so the sequence of impacts is reproducible from the seed. A
    restarted run continues that one sequence: make_source calls skip_impacts.
    """

    def __init__(self, config: SimulationConfig) -> None:
        """Keep the run's config, seed the per-impact RNG with config.random_seed, and
        read the radical settings (no radicals unless config.radicals_per_ion > 0)."""
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        self.arrivals = 0  # arrivals drawn so far, ions and radicals
        self.radical_ratio = radical_ratio(config)
        self._radical_species, self._radical_probs = [], None
        if self.radical_ratio > 0:
            self._radical_species, self._radical_probs = parse_spec(
                getattr(config, "radical_spec", ""), "radical_spec (the radical breakdown)")
            print(f"Radicals: {float(self.radical_ratio):g} per ion, "
                  f"{dict(zip(self._radical_species, np.round(self._radical_probs, 4)))}, "
                  f"thermal at {float(config.radical_temperature):g} K")

    def skip_impacts(self, n_impacts: int) -> None:
        """
        Draw and discard the next n_impacts impacts (fast-forward on a restart).

        A run that resumes after n_impacts completed impacts calls this once, before its
        first impact, so its first draw is impact n_impacts + 1 of the stream an uninterrupted
        run draws from the same seed. This is exact because every impact makes the same
        calls on self.rng whatever the atoms are (no source reads them), and
        SystemSetup.add_incoming_ion calls next_arrival exactly once per impact.

        Parameters
        ----------
        n_impacts
            Impacts completed before this restart (main.py's last_impact).
        """
        for _ in range(n_impacts):
            self._draw_impact()

    def _draw_impact(self) -> ImpactSpec:
        """Draw the next impact without printing anything (no source reads the atoms)."""
        return self.next_arrival(None)

    def next_arrival(self, atoms: Atoms) -> ImpactSpec:
        """
        The next arrival: an ion (next_impact of the subclass) or, between the ions
        when radicals are on, a radical (next_radical). SystemSetup calls this once per
        impact cycle.
        """
        self.arrivals += 1
        if self.radical_ratio == 0 or is_ion_arrival(self.arrivals, self.radical_ratio):
            return self.next_impact(atoms)
        return self.next_radical()

    def next_radical(self) -> ImpactSpec:
        """
        Draw a radical: species from the radical breakdown, velocity from the flux of a
        Maxwell-Boltzmann gas at config.radical_temperature.

        The molecules that cross a plane from a gas at temperature T have in-plane
        velocity components drawn from a normal distribution of standard deviation
        sigma = sqrt(kT/m), and a normal component drawn from a Rayleigh distribution
        of the same sigma. This gives the cosine law in angle and a mean energy of 2 kT
        (0.052 eV at 300 K). A molecule is injected rigid, without rotation or
        vibration, like an ion. Random numbers are drawn in this order: species,
        frac_a, frac_b, orientation, velocity (vx, vy, vz).
        """
        name = str(self.rng.choice(self._radical_species, p=self._radical_probs))
        projectile = get_projectile(name)
        frac_xy = (self.rng.random(), self.rng.random())
        orientation, rotation = self._random_pose(projectile)
        kt = BOLTZMANN_EV * float(self.config.radical_temperature)       # eV
        sigma = float(np.sqrt(kt / projectile.total_mass))               # sqrt(eV/amu)
        vx, vy = self.rng.normal(0.0, sigma, size=2)
        vz = -sigma * float(np.sqrt(-2.0 * np.log(1.0 - self.rng.random())))
        velocity = np.array([vx, vy, vz])
        energy = 0.5 * projectile.total_mass * float(velocity @ velocity)  # eV
        return ImpactSpec(projectile, energy, velocity, frac_xy, orientation, rotation,
                          kind="radical")

    @staticmethod
    def _speed(energy_eV: float, mass_amu: float) -> float:
        """Speed sqrt(2 E / m) in ASE units, sqrt(eV/amu), for E in eV and m in amu."""
        # ASE internal velocity unit is sqrt(eV/amu); KE = 0.5 m v^2 = energy.
        return float(np.sqrt(2.0 * energy_eV / mass_amu))

    def _incoming_velocity(self, speed: float, distribution: str, angle_deg: float,
                           spread_deg: float, azimuth_deg: float | None = None) -> np.ndarray:
        """
        Velocity of size `speed` pointing into the surface, with the polar angle
        (measured from the surface normal) drawn from `distribution`:

          "fixed"    every impact at angle_deg (0 = normal incidence).
          "gaussian" normal distribution with mean angle_deg and standard deviation
                     spread_deg (for example the narrow ion angular distribution of a
                     collisional sheath: mean 0, a few degrees wide).
          "uniform"  uniform between angle_deg - spread_deg and angle_deg + spread_deg.

        A drawn angle is reflected at 0 and capped at 89 degrees. The azimuth is
        azimuth_deg (degrees from the x axis), or uniformly random when it is None.
        At exactly normal incidence no azimuth is drawn.
        """
        if distribution == "fixed":
            theta_deg = float(angle_deg)
        elif distribution == "gaussian":
            theta_deg = self.rng.normal(angle_deg, spread_deg)
        elif distribution == "uniform":
            theta_deg = self.rng.uniform(angle_deg - spread_deg, angle_deg + spread_deg)
        else:
            raise ValueError(f"Unknown angle distribution {distribution!r}. "
                             f"Known: fixed, gaussian, uniform")
        theta_deg = min(abs(theta_deg), 89.0)
        if theta_deg == 0.0:
            return np.array([0.0, 0.0, -speed])
        if azimuth_deg is None:
            phi = 2.0 * np.pi * self.rng.random()
        else:
            phi = np.radians(float(azimuth_deg))
        theta = np.radians(theta_deg)
        return speed * np.array([np.sin(theta) * np.cos(phi),
                                 np.sin(theta) * np.sin(phi),
                                 -np.cos(theta)])

    def _ion_velocity(self, speed: float) -> np.ndarray:
        """Ion velocity from config.impact_angle_distribution, impact_angle,
        impact_angle_spread and impact_azimuth (default: fixed, normal incidence)."""
        c = self.config
        return self._incoming_velocity(
            speed,
            getattr(c, "impact_angle_distribution", "fixed"),
            float(getattr(c, "impact_angle", 0.0)),
            float(getattr(c, "impact_angle_spread", 0.0)),
            getattr(c, "impact_azimuth", None),
        )

    def _random_orientation(self) -> np.ndarray:
        """
        Isotropic random unit vector.

        phi uniform in [0, 2 pi) and cos(theta) uniform in [-1, 1], which is uniform
        over the unit sphere.
        """
        phi = self.rng.uniform(0, 2 * np.pi)
        costheta = self.rng.uniform(-1, 1)
        sintheta = np.sqrt(max(0.0, 1.0 - costheta * costheta))
        return np.array([sintheta * np.cos(phi),
                         sintheta * np.sin(phi),
                         costheta])

    def _random_rotation(self) -> np.ndarray:
        """
        Uniformly random 3x3 rotation (Shoemake's quaternion method).

        A bent polyatomic needs a full rotation, not just an axis: the isotropic
        unit vector above fixes a diatomic completely but leaves a triatomic free
        to spin about it.
        """
        # Shoemake: three uniform numbers in [0, 1) give a uniformly random unit
        # quaternion (qx, qy, qz, qw), qw its scalar part.
        u1, u2, u3 = self.rng.random(3)
        r1, r2 = np.sqrt(1.0 - u1), np.sqrt(u1)
        qx = r1 * np.sin(2 * np.pi * u2)
        qy = r1 * np.cos(2 * np.pi * u2)
        qz = r2 * np.sin(2 * np.pi * u3)
        qw = r2 * np.cos(2 * np.pi * u3)
        # Rotation matrix of that unit quaternion
        return np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ])

    def _random_pose(self, proj: Projectile) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        (orientation_dir, orientation_rot) for the projectile's shape.

        Polyatomic: (None, random rotation); diatomic: (random unit vector, None);
        monatomic: (None, None), drawing no random numbers.
        """
        if proj.is_polyatomic:
            return None, self._random_rotation()
        if proj.is_diatomic:
            return self._random_orientation(), None
        return None, None

    def next_impact(self, atoms: Atoms) -> ImpactSpec:
        """Return the ImpactSpec of the next impact (each subclass implements it)."""
        raise NotImplementedError


class FixedSource(Source):
    """
    Single species at a fixed energy.

    This is how an ion is modeled: a fast neutral at the ion energy. The incidence
    angle follows config.impact_angle_distribution (default: normal incidence).
    """

    def next_impact(self, atoms: Atoms) -> ImpactSpec:
        """
        Draw the next impact of config.ion_type at config.impact_energy.

        Parameters
        ----------
        atoms
            The current system (not used by this source).

        Returns
        -------
        ImpactSpec
            Speed v = sqrt(2 E / m), (0, 0, -v) at normal incidence; lateral position
            uniform in fractional coordinates; random orientation for a diatomic or
            polyatomic. Random numbers are drawn in this order: frac_a, frac_b,
            orientation, angle.
        """
        projectile = get_projectile(self.config.ion_type)
        energy = self.config.impact_energy  # eV
        speed = self._speed(energy, projectile.total_mass)
        frac_xy = (self.rng.random(), self.rng.random())
        orientation, rotation = self._random_pose(projectile)
        velocity = self._ion_velocity(speed)
        return ImpactSpec(projectile, energy, velocity, frac_xy, orientation, rotation)


class MixtureSource(Source):
    """
    Per-impact weighted species draw at a fixed energy.

    Models a multi-species ion flux, such as a Cl2 plasma that arrives as a mix of
    Cl+ and Cl2+: each impact independently draws a projectile from
    config.mixture_spec (e.g. "Cl:3,Cl2:2" -> Cl with prob 0.6, Cl2 with 0.4).
    Apart from the species draw this is identical to FixedSource. The drawn
    projectile's own mass sets the impact speed, so Cl2 arrives slower than Cl
    at the same energy.
    """

    def __init__(self, config: SimulationConfig) -> None:
        """
        Parse config.mixture_spec into the species list and their probabilities.

        mixture_spec is comma-separated "species:weight" entries; a missing weight
        counts as 1.0 and empty entries are skipped. Raises ValueError for an empty
        spec, an unknown species, or weights whose sum is not positive.
        """
        super().__init__(config)
        spec = (getattr(config, "mixture_spec", "") or "").strip()
        if not spec:
            raise ValueError(
                'source_mode="mixture" requires config.mixture_spec, e.g. "Cl:3,Cl2:2"'
            )
        self._species, self._probs = parse_spec(spec, "mixture_spec")
        print(f"MixtureSource: {dict(zip(self._species, np.round(self._probs, 4)))}")

    def next_impact(self, atoms: Atoms) -> ImpactSpec:
        """
        Draw the species with the mixture probabilities, then impact it as FixedSource.

        Parameters
        ----------
        atoms
            The current system (not used by this source).

        Returns
        -------
        ImpactSpec
            As FixedSource, for the drawn species. Random numbers are drawn in this
            order: species, frac_a, frac_b, orientation, angle.
        """
        name = str(self.rng.choice(self._species, p=self._probs))
        projectile = get_projectile(name)
        energy = self.config.impact_energy  # eV
        speed = self._speed(energy, projectile.total_mass)
        frac_xy = (self.rng.random(), self.rng.random())
        orientation, rotation = self._random_pose(projectile)
        velocity = self._ion_velocity(speed)
        return ImpactSpec(projectile, energy, velocity, frac_xy, orientation, rotation)


# config.source_mode -> Source class
_SOURCES = {
    "fixed": FixedSource,
    "mixture": MixtureSource,
}


def make_source(config: SimulationConfig) -> Source:
    """
    Build the Source selected by config.source_mode (default 'fixed'), fast-forwarded on a restart.

    "fixed" -> FixedSource, "mixture" -> MixtureSource; any other value raises ValueError. The source
    then skips config.impacts_done_before_start impacts (set by main.py on a restart,
    0 on a fresh run), so the next impact it draws is the one an uninterrupted run with
    the same config.random_seed would draw. Impacts count every arrival, ions and
    radicals.
    """
    mode = getattr(config, "source_mode", "fixed")
    try:
        source = _SOURCES[mode](config)
    except KeyError:
        raise ValueError(f"Unknown source_mode {mode!r}. Known: {sorted(_SOURCES)}")

    impacts_done = int(config.impacts_done_before_start)
    source.skip_impacts(impacts_done)
    if impacts_done > 0:
        print(
            f"Source RNG (seed {config.random_seed}): skipped the {impacts_done} impacts "
            f"done before this restart, next draw is impact {impacts_done + 1}"
        )
    return source
