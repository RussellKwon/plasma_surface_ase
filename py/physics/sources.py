"""Incoming-projectile sources: what arrives at the surface at each impact.

A Source owns the per-impact random number generator and decides, for each
impact, which projectile arrives, with what kinetic energy, along what
direction, and at what lateral position:

  * FixedSource:      one species, fixed energy, fixed incidence angle (an ion;
                      config.impact_angle from the normal, 0 by default).
  * ThermalSource:    one species, thermal energy (flux-weighted
                      Maxwell-Boltzmann, mean 2 kT) and cosine-law angle
                      (a neutral radical).
  * MixtureSource:    species drawn per impact with set weights (for example
                      Cl+ and Cl2+ from a Cl2 plasma), fixed energy, normal
                      incidence.
  * IonRadicalSource: one MixtureSource ion, then N thermal radicals, repeated
                      (an ion : radical flux ratio of 1 : N). Ions and radicals
                      each have their own NVE window and insertion height.

make_source(config) picks the class from config.source_mode. SystemSetup does
the placement (centre of mass from the fractional coordinates, z = top atom +
offset) and builds the Atoms with projectiles.build_atoms; the Source only
supplies the ImpactSpec.

Units: energies in eV, masses in amu, temperatures in K. Velocities are in ASE
internal units, sqrt(eV/amu); multiply by ase.units.fs for A/fs.

Restarts: a run that resumes after N impacts draws and discards the first N
impacts (Source.skip_impacts), so impact N + 1 is the one an uninterrupted run
with the same seed would have drawn, and the ion/radical pattern continues.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from ase import units

from physics.projectiles import get_projectile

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
    impact_duration_fs: float | None = None  # NVE window (fs); None = config.impact_duration
    z_offset_A: float | None = None  # height above the top atom (A); None = config.z_offset


class Source:
    """
    Base class: owns the per-impact RNG.

    Subclasses implement next_impact. The RNG is np.random.default_rng seeded with
    config.random_seed, so the sequence of impacts is reproducible from the seed. A
    restarted run continues that one sequence: make_source calls skip_impacts.
    """

    def __init__(self, config: SimulationConfig) -> None:
        """Keep the run's config and seed the per-impact RNG with config.random_seed."""
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)

    def skip_impacts(self, n_impacts: int) -> None:
        """
        Draw and discard the next n_impacts impacts (fast-forward on a restart).

        A run that resumes after n_impacts completed impacts calls this once, before its
        first impact, so its first draw is impact n_impacts + 1 of the stream an uninterrupted
        run draws from the same seed. This is exact because every impact makes the same
        calls on self.rng whatever the atoms are (no source reads them), and
        SystemSetup.add_incoming_ion calls next_impact exactly once per impact.

        Parameters
        ----------
        n_impacts
            Impacts completed before this restart (main.py's last_impact).
        """
        for _ in range(n_impacts):
            self._draw_impact()

    def _draw_impact(self) -> ImpactSpec:
        """Draw the next impact without printing anything (no source reads the atoms)."""
        return self.next_impact(None)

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
          "cosine"   cosine law, theta = arccos(sqrt(u)): the flux from an isotropic
                     gas (thermal radicals). angle_deg and spread_deg are not used.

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
        elif distribution == "cosine":
            theta_deg = np.degrees(np.arccos(np.sqrt(self.rng.random())))
        else:
            raise ValueError(f"Unknown angle distribution {distribution!r}. "
                             f"Known: fixed, gaussian, uniform, cosine")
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

    def _radical_velocity(self, speed: float) -> np.ndarray:
        """Radical velocity from config.radical_angle_distribution, radical_angle and
        radical_angle_spread (default: cosine law)."""
        c = self.config
        return self._incoming_velocity(
            speed,
            getattr(c, "radical_angle_distribution", "cosine"),
            float(getattr(c, "radical_angle", 0.0)),
            float(getattr(c, "radical_angle_spread", 0.0)),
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
    Single species, fixed energy, at config.impact_angle from the normal (default 0).

    This is how an ion is modelled: a fast neutral at the ion energy.
    """

    def next_impact(self, atoms: Atoms) -> ImpactSpec:
        """
        Draw the next impact of config.ion_type at config.impact_energy, straight down.

        Parameters
        ----------
        atoms
            The current system (not used by this source).

        Returns
        -------
        ImpactSpec
            Velocity (0, 0, -v) with v = sqrt(2 E / m); lateral position uniform in
            fractional coordinates; random orientation for a diatomic or polyatomic.
            Random numbers are drawn in this order: frac_a, frac_b, orientation.
        """
        projectile = get_projectile(self.config.ion_type)
        energy = self.config.impact_energy  # eV
        speed = self._speed(energy, projectile.total_mass)
        frac_xy = (self.rng.random(), self.rng.random())
        orientation, rotation = self._random_pose(projectile)
        velocity = self._ion_velocity(speed)
        return ImpactSpec(projectile, energy, velocity, frac_xy, orientation, rotation)


class ThermalSource(Source):
    """
    Thermal radical: flux-weighted Maxwell-Boltzmann energy + cosine-law incidence angle.

    Energy ~ kT · Gamma(2), mean 2 kT: the energy distribution of the molecules that
    strike a surface from a gas at T (the in-gas sqrt(E) exp(-E/kT), mean 1.5 kT,
    weighted by the speed). Incidence angle follows the cosine (Knudsen) law
    theta = arccos(sqrt(U)). Velocity points into the surface (vz < 0) with the
    lateral components set by the sampled (theta, phi).
    """

    def next_impact(self, atoms: Atoms) -> ImpactSpec:
        """
        Draw a thermal impact of config.ion_type at T = config.source_temperature.

        E = kT * g with g drawn from Gamma(shape 2, scale 1), so the mean energy is
        2 kT (k_B T in eV). theta = arccos(sqrt(u1)) (cosine law: cos^2(theta)
        uniform in [0, 1)) and phi = 2 pi u2, with u1, u2 uniform in [0, 1).

        Parameters
        ----------
        atoms
            The current system (not used by this source).

        Returns
        -------
        ImpactSpec
            Velocity v * (sin(theta) cos(phi), sin(theta) sin(phi), -cos(theta))
            with v = sqrt(2 E / m); lateral position uniform in fractional coordinates;
            random orientation for a diatomic or polyatomic. Random numbers are
            drawn in this order: g, u1, u2, frac_a, frac_b, orientation.
        """
        projectile = get_projectile(self.config.ion_type)
        kt_ev = units.kB * self.config.source_temperature  # eV
        # shape 2 = flux-weighted Maxwell-Boltzmann
        energy = kt_ev * self.rng.gamma(2.0)
        speed = self._speed(energy, projectile.total_mass)

        # direction: cosine law by default (config.radical_angle_distribution)
        velocity = self._radical_velocity(speed)

        frac_xy = (self.rng.random(), self.rng.random())
        orientation, rotation = self._random_pose(projectile)
        return ImpactSpec(projectile, energy, velocity, frac_xy, orientation, rotation)


class MixtureSource(Source):
    """
    Per-impact weighted species draw, fixed energy, normal incidence.

    Models a multi-species flux such as a BCl3 plasma that arrives as a mix of
    Cl and BCl: each impact independently draws a projectile from
    config.mixture_spec (e.g. "Cl:2,BCl:1" -> Cl with prob 2/3, BCl with 1/3).
    Apart from the species draw this is identical to FixedSource (fixed
    config.impact_energy, normal downward incidence). The drawn projectile's own
    mass sets the impact speed, so heavier BCl arrives slower than Cl at the
    same energy.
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
                'source_mode="mixture" requires config.mixture_spec, e.g. "Cl:2,BCl:1"'
            )
        names, weights = [], []
        for pair in spec.split(","):
            pair = pair.strip()
            if not pair:
                continue
            name, _, weight_text = pair.partition(":")
            name = name.strip()
            get_projectile(name)  # validate species exists (raises on typo)
            names.append(name)
            weights.append(float(weight_text) if weight_text.strip() else 1.0)
        weights = np.array(weights, dtype=float)
        if weights.sum() <= 0:
            raise ValueError(f"mixture_spec weights must be positive: {spec!r}")
        self._species = names
        self._probs = weights / weights.sum()  # normalized to probabilities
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
            order: species, frac_a, frac_b, orientation.
        """
        name = str(self.rng.choice(self._species, p=self._probs))
        projectile = get_projectile(name)
        energy = self.config.impact_energy  # eV
        speed = self._speed(energy, projectile.total_mass)
        frac_xy = (self.rng.random(), self.rng.random())
        orientation, rotation = self._random_pose(projectile)
        velocity = self._ion_velocity(speed)
        return ImpactSpec(projectile, energy, velocity, frac_xy, orientation, rotation)


class IonRadicalSource(MixtureSource):
    """
    Ions and thermal radicals in a fixed pattern: one ion, then config.radicals_per_ion radicals.

    Models a plasma whose ion and radical fluxes reach the surface in a set ratio, such as
    one Cl+ or Cl2+ ion per 10 Cl radicals. Impact k, counted from 1 over the whole run
    (restarts included), is an ion when k - 1 is a multiple of radicals_per_ion + 1, so with
    10 radicals per ion the impacts 1, 12, 23, ... are ions and all others radicals.

    Ion: species drawn from config.mixture_spec and impacted as MixtureSource does (fixed
    config.impact_energy, normal incidence), with an NVE window of config.impact_duration,
    placed config.z_offset above the highest atom.
    Radical: config.radical_species drawn as ThermalSource does (energy kT * Gamma(2) at
    config.source_temperature, cosine-law angle), with an NVE window of
    config.radical_impact_duration, placed config.radical_z_offset above the highest atom.
    """

    def __init__(self, config: SimulationConfig) -> None:
        """Parse the ion mixture (MixtureSource) and read the radical settings."""
        super().__init__(config)
        self._radicals_per_ion = int(config.radicals_per_ion)
        self._radical = get_projectile(config.radical_species)
        # impacts drawn so far, counted over the whole run: on a restart, make_source's
        # skip_impacts counts the impacts already done, so the pattern continues
        self._impact_number = 0
        print(
            f"IonRadicalSource: 1 ion then {self._radicals_per_ion} {self._radical.name} "
            f"radicals"
        )

    def next_impact(self, atoms: Atoms) -> ImpactSpec:
        """
        Return the next ion or radical impact of the pattern and print one line about it.

        Parameters
        ----------
        atoms
            The current system (not used by this source).

        Returns
        -------
        ImpactSpec
            For an ion, MixtureSource's spec; for a radical, ThermalSource's spec. Both
            carry their own impact_duration_fs and z_offset_A. Random numbers are drawn as
            in MixtureSource (ion) or ThermalSource (radical).
        """
        spec = self._draw_impact()
        if self._is_ion(self._impact_number):
            kind = "ion"
        else:
            kind = "radical"
        print(
            f"Impact {self._impact_number}: {kind} {spec.projectile.name}, "
            f"{spec.energy_eV:.4f} eV, window {spec.impact_duration_fs:.0f} fs"
        )
        return spec

    def _draw_impact(self) -> ImpactSpec:
        """Count the next impact and draw it, ion or radical, without printing."""
        self._impact_number += 1
        if self._is_ion(self._impact_number):
            spec = super().next_impact(None)  # MixtureSource's ion
            spec.impact_duration_fs = self.config.impact_duration
            spec.z_offset_A = self.config.z_offset
        else:
            spec = self._thermal_radical()
        return spec

    def _is_ion(self, impact_number: int) -> bool:
        """True if impact_number k (from 1) is an ion: (k - 1) % (radicals_per_ion + 1) == 0."""
        cycle_length = self._radicals_per_ion + 1
        return (impact_number - 1) % cycle_length == 0

    def _thermal_radical(self) -> ImpactSpec:
        """
        Draw one thermal radical, as ThermalSource.next_impact does for config.ion_type.

        E = kT * g with g from Gamma(shape 2, scale 1) at config.source_temperature, so the
        mean energy is 2 kT; theta = arccos(sqrt(u1)) (cosine law) and phi = 2 pi u2.
        Random numbers are drawn in this order: g, u1, u2, frac_a, frac_b, orientation.
        """
        projectile = self._radical
        kt_ev = units.kB * self.config.source_temperature  # eV
        energy = kt_ev * self.rng.gamma(2.0)
        speed = self._speed(energy, projectile.total_mass)

        velocity = self._radical_velocity(speed)

        frac_xy = (self.rng.random(), self.rng.random())
        orientation, rotation = self._random_pose(projectile)
        return ImpactSpec(
            projectile,
            energy,
            velocity,
            frac_xy,
            orientation,
            rotation,
            impact_duration_fs=self.config.radical_impact_duration,
            z_offset_A=self.config.radical_z_offset,
        )


# config.source_mode -> Source class
_SOURCES = {
    "fixed": FixedSource,
    "thermal": ThermalSource,
    "mixture": MixtureSource,
    "ion_radical": IonRadicalSource,
}


def make_source(config: SimulationConfig) -> Source:
    """
    Build the Source selected by config.source_mode (default 'fixed'), fast-forwarded on a restart.

    "fixed" -> FixedSource, "thermal" -> ThermalSource, "mixture" -> MixtureSource,
    "ion_radical" -> IonRadicalSource; any other value raises ValueError. The source
    then skips config.impacts_done_before_start impacts (set by main.py on a restart,
    0 on a fresh run), so the next impact it draws is the one an uninterrupted run with
    the same config.random_seed would draw.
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
