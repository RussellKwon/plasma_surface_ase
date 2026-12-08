"""
System setup: load the slab, fix the bottom, add projectiles, find and remove clusters
"""
import os
from collections import Counter, deque

import numpy as np
from ase import units
from ase import Atoms
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from physics.projectiles import LIGHT_ELEMENTS, build_atoms
from physics.sources import make_source


class SystemSetup:
    """Handle system initialization and atom management"""
    
    def __init__(self, config):
        self.config = config
        self.atoms = None
        self.fixed_indices = []
        self.simulation_cell = None
        self.z_surface = None  # Top of substrate, recalculated before each projectile insertion
        self.z_surface_initial = None  # Reference z_surface refreshed each impact, used for cluster removal
        # np.random seeds MaxwellBoltzmannDistribution (velocity init); per-impact
        # projectile sampling lives in the Source, which owns its own RNG.
        np.random.seed(config.random_seed)
        self.source = make_source(config)
        # Addfix bookkeeping (see track_depth and add_bottom_block)
        self.min_height_diff = np.inf   # closest approach of the current ion to the fixed layer
        self.penetrated = False         # an atom went below the slab bottom in this impact
        self.light_atoms_through = Counter()   # H and He atoms removed below the slab bottom
        self.n_addfix = 0               # blocks added in this run
        self._z_bottom = None
        self._z_fixed_top = None
    
    def load_initial_structure(self, xyz_file):
        """Load the initial slab from an XYZ file"""
        print(f"Loading initial structure from {xyz_file}")
        self.atoms = read(xyz_file)
        print(f"Loaded {len(self.atoms)} atoms")

        # Configure simulation cell: keep lateral lattice vectors identical to input,
        # extend only along the surface normal (c-vector) by adding vacuum padding.
        lateral_padding = getattr(self.config, "lateral_padding", 0.0)
        vacuum_padding_top = getattr(self.config, "vacuum_padding_z_top", 0.0)
        vacuum_padding_bottom = getattr(self.config, "vacuum_padding_z_bottom", 0.0)

        cell = self.atoms.get_cell().array.copy()
        a_vec, b_vec, c_vec = cell

        a_len = np.linalg.norm(a_vec)
        b_len = np.linalg.norm(b_vec)
        c_len = np.linalg.norm(c_vec)

        # Restart repair: stored z is never
        # wrapped during MD, so a coordinate that crossed a z face arrives
        # here unwrapped by a full cell (observed raw z=-79 A for an atom
        # physically inside the slab). Rebuilding the cell from such a span
        # balloons it and mis-anchors the fixed region. Wrap ALL coordinates
        # back into the cell BEFORE measuring the span; genuinely escaped
        # atoms land in vacuum and the escape/penetrator cuts remove them.
        if c_len > 0:
            _proj0 = self.atoms.get_positions() @ (c_vec / c_len)
            _n_out = int(((_proj0 < 0.0) | (_proj0 > c_len)).sum())
            if _n_out:
                print(f"Restart repair: wrapping {_n_out} atom(s) with "
                      f"out-of-cell z back into the box")
                self.atoms.set_pbc([True, True, True])
                self.atoms.wrap()

        # Optionally enlarge lateral directions while preserving lattice orientation
        if lateral_padding > 0.0:
            a_vec = a_vec / a_len * (a_len + lateral_padding)
            b_vec = b_vec / b_len * (b_len + lateral_padding)

        # Project atomic positions onto the c-vector to measure slab thickness
        c_dir = c_vec / (c_len if c_len > 0 else 1.0)
        positions = self.atoms.get_positions()
        projections = positions @ c_dir
        slab_min = projections.min()
        slab_max = projections.max()
        slab_thickness = max(slab_max - slab_min, 1e-6)

        new_c_len = slab_thickness + vacuum_padding_bottom + vacuum_padding_top
        c_vec = c_dir * new_c_len

        # Translate the structure so the bottom of the slab sits vacuum_padding_bottom above the cell origin
        shift_along_c = vacuum_padding_bottom - slab_min
        positions += c_dir * shift_along_c
        self.atoms.set_positions(positions)

        new_cell = np.array([a_vec, b_vec, c_vec])
        self.atoms.set_cell(new_cell, scale_atoms=False)

        # Ensure periodic boundary conditions are enabled in all directions (large vacuum prevents interactions)
        self.atoms.set_pbc([True, True, True])
        
        # Wrap only in x,y directions (not z) to prevent bottom atoms from wrapping to top
        # This is critical for surface simulations with fixed bottom layer
        self.atoms.wrap(pbc=[True, True, False])

        self.simulation_cell = self.atoms.get_cell()
        
        # Get atom types info
        symbols = self.atoms.get_chemical_symbols()
        unique_symbols = list(set(symbols))
        print(f"Atom types: {unique_symbols}")
        for symbol in unique_symbols:
            count = symbols.count(symbol)
            print(f"  {symbol}: {count} atoms")
        
        # Sanitize atoms.info values: convert numpy scalar types to native Python types
        # XYZ readers may store 'charge' as numpy.int64 which some calculators reject
        if hasattr(self.atoms, 'info') and self.atoms.info:
            for key, value in list(self.atoms.info.items()):
                if isinstance(value, np.generic):
                    # Convert numpy scalar to Python native type
                    self.atoms.info[key] = value.item()
                elif isinstance(value, np.ndarray):
                    # Convert numpy array to list
                    self.atoms.info[key] = value.tolist()
            
            # Explicitly ensure 'charge' is a Python int if present
            if 'charge' in self.atoms.info:
                self.atoms.info['charge'] = int(self.atoms.info['charge'])
    
    def setup_fixed_region(self):
        """Fix atoms in the bottom layer.

        Identity restore: after_cooling snapshots carry a
        per-atom fixed_flag column written from the live constraint set, so
        a restart re-fixes EXACTLY the same atoms regardless of geometry
        (immune to runaway/unwrapped coordinates). The z-threshold selection
        is the fresh-start / legacy-file fallback.
        """
        if "fixed_flag" in self.atoms.arrays:
            flags = np.asarray(self.atoms.arrays["fixed_flag"]).astype(int)
            self.fixed_indices = np.where(flags == 1)[0]
            print(f"Fixed {len(self.fixed_indices)} atoms restored by "
                  f"identity (fixed_flag column)")
        else:
            positions = self.atoms.get_positions()
            z_coords = positions[:, 2]
            z_min = np.min(z_coords)

            # Find atoms in the bottom layer
            bottom_threshold = z_min + self.config.fix_bottom_thickness
            self.fixed_indices = np.where(z_coords <= bottom_threshold)[0]

            print(f"Fixed {len(self.fixed_indices)} atoms in bottom layer")
            print(f"Bottom z range: {z_min:.3f} to {bottom_threshold:.3f} Angstrom")
        # Anchor guard: one runaway low atom used to hijack the
        # z_min+thickness band ("Fixed 1 atoms") leaving the slab unanchored
        # to drift under impacts. A corrupt anchor must kill the link.
        min_fixed = getattr(self.config, "min_fixed_atoms", 10)
        if len(self.fixed_indices) < min_fixed:
            raise SystemExit(
                f"FATAL: only {len(self.fixed_indices)} fixed atoms selected "
                f"(< min_fixed_atoms={min_fixed}): bottom anchor is corrupt "
                f"(runaway atom or damaged restart file). Refusing to run "
                f"with an unanchored slab.")

        return self.fixed_indices

    def initialize_velocities(self):
        """Set Maxwell-Boltzmann velocity distribution at target temperature"""
        print(f"Initializing velocities at {self.config.initial_temp} K")
        
        # Set velocities for all atoms
        MaxwellBoltzmannDistribution(self.atoms, temperature_K=self.config.initial_temp)
        
        # Zero velocities for fixed atoms
        velocities = self.atoms.get_velocities()
        velocities[self.fixed_indices] = 0.0
        self.atoms.set_velocities(velocities)
        
        # Calculate and print average temperature
        mobile_indices = [i for i in range(len(self.atoms)) if i not in self.fixed_indices]
        mobile_velocities = velocities[mobile_indices]
        if len(mobile_velocities) > 0:
            ke = 0.5 * np.sum(mobile_velocities**2 * self.atoms.get_masses()[mobile_indices].reshape(-1, 1))
            temp = 2 * ke / (3 * len(mobile_indices) * units.kB)
            print(f"Initial temperature of mobile atoms: {temp:.1f} K")
    
    def restore_velocities(self):
        """On a restart, take the velocities stored in the snapshot instead of drawing new ones.

        after_cooling_NNNN.xyz carries the velocities of the cooled system in its "vel"
        columns (ASE units). Returns False if the file has none (a structure file from
        elsewhere); the caller then draws Maxwell-Boltzmann velocities.
        """
        if "vel" not in self.atoms.arrays:
            return False
        velocities = np.array(self.atoms.arrays["vel"], dtype=float)
        velocities[self.fixed_indices] = 0.0
        self.atoms.set_velocities(velocities)
        for name in ("vel", "KE"):          # stale per-atom columns of the snapshot
            if name in self.atoms.arrays:
                del self.atoms.arrays[name]
        print("Velocities restored from the restart snapshot")
        return True

    def add_incoming_ion(self):
        """Add the next incoming projectile, an ion or (when on) a radical, above the system.

        The projectile species, energy, velocity direction, lateral position and
        (for molecules) orientation come from the configured Source (see
        physics/sources.py and physics/projectiles.py). The spec is kept as
        self.last_spec for the arrival log.
        """
        positions = self.atoms.get_positions()
        
        # Calculate z_surface (current top of the system, used for ion placement)
        z_coords = positions[:, 2]
        self.z_surface = np.max(z_coords)

        # Surface reference for cluster removal: the highest atom of the substrate
        # clusters, whatever its element. Detached fragments are not counted.
        clusters_for_ref = self.identify_clusters()
        substrate_z = [positions[m, 2]
                       for cid in self._substrate_cluster_ids(clusters_for_ref)
                       for m in clusters_for_ref[cid]]
        self.z_surface_initial = float(max(substrate_z)) if substrate_z else self.z_surface
        print(f"Z-surface reference (refreshed): {self.z_surface_initial:.3f} Å "
              f"(from {len(substrate_z)} substrate atoms)")

        # Placement height: ignore floaters far above the
        # substrate when choosing where to spawn the projectile: a bounced
        # ion lingering below the escape cut used to inflate the insertion
        # height so much that the next impact never reached the surface
        # within the impact window (silently missed dose).
        _sane = z_coords[z_coords <= self.z_surface_initial + 20.0]
        if len(_sane):
            self.z_surface = float(_sane.max())
        
        # Ask the configured Source for the next projectile (species, energy,
        # velocity, lateral position, orientation).
        spec = self.source.next_arrival(self.atoms)
        self.last_spec = spec
        proj = spec.projectile

        # Lateral position via fractional coordinates (correct for hexagonal
        # cells); z = current surface + offset. COM placement is shared across
        # all projectile types and sources.
        cell = self.atoms.get_cell()
        cart_xy = spec.frac_xy[0] * cell[0, :2] + spec.frac_xy[1] * cell[1, :2]
        x_impact = float(cart_xy[0])
        y_impact = float(cart_xy[1])
        z_impact = self.z_surface + self.config.z_offset
        com = (x_impact, y_impact, z_impact)

        print(f"Adding incoming {spec.kind} {proj.name} at "
              f"({x_impact:.3f}, {y_impact:.3f}, {z_impact:.3f})")
        print(f"Z-surface (before addition): {self.z_surface:.3f} Angstrom")

        # Build the projectile Atoms and append. All added atoms share the same
        # impact velocity (no initial rotation/vibration).
        new_atoms, local_indices = build_atoms(proj, com, spec.orientation_dir,
                                               spec.orientation_rot)
        n_added = len(local_indices)
        self.atoms += new_atoms
        added_indices = [len(self.atoms) - n_added + k for k in range(n_added)]

        velocities = self.atoms.get_velocities()
        for idx in added_indices:
            velocities[idx] = spec.velocity
        self.atoms.set_velocities(velocities)

        # Mark the atoms of this ion (the mark follows them through cluster removal)
        # and start the depth tracking of this impact.
        is_projectile = np.zeros(len(self.atoms), dtype=int)
        is_projectile[added_indices] = 1
        self.atoms.set_array("projectile", is_projectile)
        self.min_height_diff = np.inf
        self.penetrated = False
        fixed = np.asarray(self.fixed_indices, dtype=int)
        self._z_bottom = float(self.atoms.positions[fixed, 2].min()) if len(fixed) else None
        self._z_fixed_top = float(self.atoms.positions[fixed, 2].max()) if len(fixed) else None

        impact_vel_physical = float(np.linalg.norm(spec.velocity)) * units.fs  # Å/fs
        print(
            f"Impact velocity ({proj.name}): "
            f"{impact_vel_physical:.3f} Angstrom/fs ({spec.energy_eV:.3f} eV)"
        )

        return added_indices  # Return list of added indices
    
    def remove_clusters_above_surface(self, clusters=None, physisorbed=False):
        """
        Remove detached clusters from the system.

        The substrate is the cluster that holds the fixed bottom atoms (see
        _substrate_cluster_ids); it is never removed. Any other cluster is removed
        when its center of mass is above the highest substrate atom (plus
        config.cluster_removal_margin) and its center-of-mass velocity points up.
        The rule uses only connectivity, height and velocity, so it does not depend
        on the elements present.

        With physisorbed=True (the check after cooling, config.remove_physisorbed),
        the clusters are bonded groups (identify_clusters(bonds=True)), and every
        cluster that is not substrate is not bonded to the surface. It is removed
        whatever its velocity, unless it is buried: a substrate atom within
        config.physrm_lateral_radius of its center of mass (laterally) is higher than
        that center of mass, as for an Ar atom implanted under the surface, which
        cannot leave. A cluster with more than config.physrm_max_fraction of the
        mobile atoms is also kept and reported, since it can only be a substrate layer
        that was not recognized as one.

        The surface reference z_surface_initial is the highest substrate atom at
        the time of the check. Atoms far above the
        surface or below the slab are removed whatever cluster they are in.

        Parameters
        ----------
        clusters : dict, optional
            Pre-computed clusters. If None, clusters will be identified.

        Returns
        -------
        dict
            Removal information including total removed and species breakdown
        """
        if self.atoms is None or len(self.atoms) == 0:
            return {
                'total_removed': 0,
                'removed_counts': {},
                'removed_clusters': [],
                'cluster_details': [],
                'removed_indices': [],
                'z_surface': None,
            }

        n_atoms = len(self.atoms)
        positions = self.atoms.get_positions()
        velocities = self.atoms.get_velocities()
        masses = self.atoms.get_masses()
        symbols = self.atoms.get_chemical_symbols()

        # Step 1: Get clusters (either provided or compute them)
        if clusters is None:
            clusters = self.identify_clusters()
            print(f"\n=== Cluster-Based Removal ===")
            print(f"Cluster cutoff: {self.config.cluster_cutoff} Å")
            print(f"Found {len(clusters)} clusters")

        # Step 2: surface reference = highest atom of the substrate clusters right now
        atoms_to_remove = []
        removed_cluster_info = []
        fixed_set = set(self.fixed_indices)
        substrate_ids = self._substrate_cluster_ids(clusters)
        substrate_z = [positions[m, 2] for cid in substrate_ids for m in clusters[cid]]
        if substrate_z:
            self.z_surface_initial = float(max(substrate_z))
        elif self.z_surface_initial is None:
            self.z_surface_initial = float(positions[:, 2].max())
        z_surface = self.z_surface_initial
        print(f"Z-surface (top of the substrate): {z_surface:.2f} Å")
        print(f"Current max z: {positions[:, 2].max():.2f} Å")
        margin_z = z_surface + self.config.cluster_removal_margin
        n_mobile = n_atoms - len(fixed_set)
        physrm_limit = getattr(self.config, "physrm_max_fraction", 0.2) * n_mobile
        if physisorbed:
            substrate_idx = np.array([m for cid in substrate_ids for m in clusters[cid]],
                                     dtype=int)
            lateral_r = float(getattr(self.config, "physrm_lateral_radius", 3.5))
            cell = self.atoms.get_cell()

        for cid, members in clusters.items():
            if len(members) == 0:
                continue

            members_array = np.array(members, dtype=int)

            # Calculate cluster center of mass position and velocity
            cluster_masses = masses[members_array]
            cluster_positions = positions[members_array]
            cluster_velocities = velocities[members_array]
            total_mass = np.sum(cluster_masses)

            if total_mass > 0:
                com_z = np.average(cluster_positions[:, 2], weights=cluster_masses)
                com_vz = np.average(cluster_velocities[:, 2], weights=cluster_masses)
            else:
                com_z = np.mean(cluster_positions[:, 2])
                com_vz = np.mean(cluster_velocities[:, 2])

            # Substrate clusters stay; every other cluster that has left the surface
            # (above the margin and moving up) goes, whatever its elements.
            remove = cid not in substrate_ids and com_z > margin_z and com_vz > 0
            reason = (f"detached cluster ({len(members)} atoms, "
                      f"COM z={com_z:.2f} Å > {margin_z:.2f}, vz={com_vz:.4f})") if remove else ""
            if physisorbed and not remove and cid not in substrate_ids:
                if len(members) > physrm_limit:
                    print(f"  WARNING: cluster {cid} ({len(members)} atoms) is not bonded to the "
                          f"substrate but is too large to be a product; kept. For a layered "
                          f"slab set max_removable_atoms (MAX_REMOVABLE_ATOMS in run.sh).")
                elif self._buried(cluster_positions, cluster_masses, com_z, substrate_idx,
                                  positions, cell, lateral_r):
                    comp = " ".join(f"{s}:{c}" for s, c in
                                    sorted(Counter(symbols[i] for i in members).items()))
                    print(f"  Keeping cluster {cid} ({comp}): not bonded but buried under the "
                          f"surface (COM z={com_z:.2f} Å)")
                else:
                    remove = True
                    reason = (f"not bonded to the surface ({len(members)} atoms, "
                              f"COM z={com_z:.2f} Å)")

            if remove:
                removable_members = [m for m in members if m not in fixed_set]

                if len(removable_members) > 0:
                    atoms_to_remove.extend(removable_members)

                    cluster_symbols = Counter(symbols[idx] for idx in removable_members)
                    # Labeling extension (additive; existing consumers only read
                    # the original keys): identity + kinematics of the removed
                    # fragment at removal time, so per-impact labelers can score
                    # desorbed-product KE / exit angle and track atom identity.
                    rm_arr = np.array(removable_members, dtype=int)
                    rm_masses = masses[rm_arr]
                    rm_vels = velocities[rm_arr]
                    rm_total_mass = float(rm_masses.sum())
                    if rm_total_mass > 0:
                        rm_com_v = (rm_masses[:, None] * rm_vels).sum(axis=0) / rm_total_mass
                    else:
                        rm_com_v = rm_vels.mean(axis=0)
                    removed_cluster_info.append({
                        'cluster_id': cid,
                        'size': len(removable_members),
                        'symbols': cluster_symbols,
                        'com_z': com_z,
                        'reason': reason,
                        'members': [int(m) for m in removable_members],
                        'com_velocity': rm_com_v.tolist(),
                        'velocities': rm_vels.copy(),
                        'masses': rm_masses.copy(),
                        'ke_total_eV': float(0.5 * np.sum(rm_masses[:, None] * rm_vels ** 2)),
                        'ke_com_eV': float(0.5 * rm_total_mass * np.dot(rm_com_v, rm_com_v)),
                    })

                    cluster_comp = " ".join(f"{s}:{c}" for s, c in sorted(cluster_symbols.items()))
                    print(f"  Removing cluster {cid}: {len(removable_members)} atoms ({cluster_comp}), {reason}")

                    if len(removable_members) < len(members):
                        n_fixed_in_cluster = len(members) - len(removable_members)
                        print(f"    (Cluster contains {n_fixed_in_cluster} fixed atoms that will NOT be removed)")
                else:
                    print(f"  Skipping cluster {cid}: All {len(members)} atoms are fixed (cannot remove anchored atoms)")

        # Escaped/reflected-atom backstop (height-based, independent of clusters).
        # UMA forces 3D PBC, so the slab uses a large z-cell as a stand-in for the
        # intended open (vacuum) z-boundary. A reflected/sputtered atom that climbs
        # more than escape_height above the substrate has physically left the
        # surface, but because positions are never wrapped in z, the minimum-image
        # cluster finder folds it back onto the slab and never removes
        # it. It then accumulates, gets miscounted as chemisorbed, and balloons the
        # cell on the next restart (slab span recomputed from the runaway z). Catch
        # these by TRUE (unwrapped) height here, regardless of cluster or velocity.
        escape_h = getattr(self.config, "escape_height_above_surface", 80.0)
        escape_cut = z_surface + escape_h
        z_all = positions[:, 2]
        # Below-slab penetrator cut: the symmetric counterpart:
        # atoms driven through the slab into the bottom vacuum can never
        # return and previously survived forever (no lower bound existed),
        # poisoning the restart cell rebuild.
        if fixed_set:
            z_bottom = min(z_all[i] for i in fixed_set)
        else:
            z_bottom = float(z_all.min())
        low_cut = z_bottom - getattr(self.config, "below_slab_margin", 5.0)
        escaped = [i for i in range(n_atoms)
                   if (z_all[i] > escape_cut or z_all[i] < low_cut)
                   and i not in fixed_set]
        if escaped:
            esc_syms = Counter(symbols[i] for i in escaped)
            comp = " ".join(f"{s}:{c}" for s, c in sorted(esc_syms.items()))
            up = [i for i in escaped if z_all[i] > escape_cut]
            down = [i for i in escaped if z_all[i] < low_cut]
            if up:
                up_comp = " ".join(f"{s}:{c}" for s, c in
                                   sorted(Counter(symbols[i] for i in up).items()))
                print(f"  Removing {len(up)} escaped atom(s) above "
                      f"z_surface+{escape_h:.0f}={escape_cut:.1f} Å ({up_comp}); "
                      f"max z={z_all[up].max():.1f} Å")
            if down:
                # An H or He atom here stops the run when the ions hold light atoms
                # (ImpactSimulation._check_light_atoms; README, Example substrates).
                down_comp = " ".join(f"{s}:{c}" for s, c in
                                     sorted(Counter(symbols[i] for i in down).items()))
                print(f"  Removing {len(down)} atom(s) that went through the slab bottom "
                      f"({down_comp}); lowest z={z_all[down].min():.1f} Å, fixed "
                      f"bottom at z={z_bottom:.1f} Å")
                self.light_atoms_through.update(
                    symbols[i] for i in down if symbols[i] in LIGHT_ELEMENTS)
            # Labeling extension: synthetic record so escape-backstop removals
            # also carry identity + kinematics (cluster_id=-1 marks them).
            # Only atoms not already claimed by a removed-cluster record are
            # listed, so per-atom product records never double-count.
            already_flagged = set(atoms_to_remove)
            atoms_to_remove.extend(escaped)
            esc_new = [i for i in escaped if i not in already_flagged]
            esc_arr = np.array(esc_new, dtype=int) if esc_new else np.array([], dtype=int)
            if esc_new:
                esc_masses = masses[esc_arr]
                esc_vels = velocities[esc_arr]
                esc_total_mass = float(esc_masses.sum())
                if esc_total_mass > 0:
                    esc_com_v = (esc_masses[:, None] * esc_vels).sum(axis=0) / esc_total_mass
                    esc_com_z = float(np.average(positions[esc_arr, 2], weights=esc_masses))
                else:
                    esc_com_v = esc_vels.mean(axis=0)
                    esc_com_z = float(positions[esc_arr, 2].mean())
                removed_cluster_info.append({
                    'cluster_id': -1,
                    'size': len(esc_new),
                    'symbols': Counter(symbols[i] for i in esc_new),
                    'com_z': esc_com_z,
                    'reason': 'escape_backstop',
                    'members': [int(i) for i in esc_new],
                    'com_velocity': esc_com_v.tolist(),
                    'velocities': esc_vels.copy(),
                    'masses': esc_masses.copy(),
                    'ke_total_eV': float(0.5 * np.sum(esc_masses[:, None] * esc_vels ** 2)),
                    'ke_com_eV': float(0.5 * esc_total_mass * np.dot(esc_com_v, esc_com_v)),
                })

        # Apply removal if any atoms flagged
        if atoms_to_remove:
            atoms_to_remove = sorted(set(atoms_to_remove))
            print(f"\nTotal: Removing {len(atoms_to_remove)} atoms from {len(removed_cluster_info)} cluster(s)")

            keep_mask = np.ones(n_atoms, dtype=bool)
            keep_mask[atoms_to_remove] = False

            # Update fixed indices (adjust for removed atoms)
            new_fixed_indices = []
            for idx in self.fixed_indices:
                if not keep_mask[idx]:
                    print(f"WARNING: Fixed atom {idx} was marked for removal! This should never happen!")
                    continue
                new_idx = idx - np.sum(~keep_mask[:idx])
                new_fixed_indices.append(new_idx)
            self.fixed_indices = new_fixed_indices

            # Create new atoms object
            calculator = self.atoms.calc
            kept_atoms = self.atoms[keep_mask]
            cleaned_atoms = Atoms(
                symbols=kept_atoms.get_chemical_symbols(),
                positions=kept_atoms.get_positions(),
                cell=kept_atoms.get_cell(),
                pbc=kept_atoms.get_pbc(),
            )
            if 'momenta' in kept_atoms.arrays:
                cleaned_atoms.set_velocities(kept_atoms.get_velocities())
            # Preserve custom per-atom arrays through the rebuild. The
            # ASE slice above already subset them to the kept atoms.
            for _name, _arr in kept_atoms.arrays.items():
                if _name not in ('numbers', 'positions', 'momenta'):
                    cleaned_atoms.set_array(_name, _arr.copy())
            cleaned_atoms.calc = calculator
            self.atoms = cleaned_atoms

            symbol_counts = Counter(symbols[idx] for idx in atoms_to_remove)

            return {
                'total_removed': len(atoms_to_remove),
                'removed_counts': dict(symbol_counts),   # every element, {symbol: atoms}
                'removed_clusters': [info['cluster_id'] for info in removed_cluster_info],
                'cluster_details': removed_cluster_info,
                'removed_indices': list(atoms_to_remove),
                'z_surface': z_surface,
                'removal_threshold': None,
            }
        else:
            print("No clusters to remove")
            return {
                'total_removed': 0,
                'removed_counts': {},
                'removed_clusters': [],
                'cluster_details': [],
                'removed_indices': [],
                'z_surface': z_surface,
                'removal_threshold': None,
            }
    

    @staticmethod
    def _buried(cluster_positions, cluster_masses, com_z, substrate_idx, positions, cell,
                lateral_r):
        """True when a substrate atom within lateral_r (in x and y, periodic) of the
        cluster's center of mass is higher than that center of mass."""
        if len(substrate_idx) == 0:
            return False
        com_xy = np.average(cluster_positions[:, :2], axis=0, weights=cluster_masses)
        d = positions[substrate_idx, :2] - com_xy
        # minimum image in the plane, for any cell shape (fractional coordinates)
        frac = np.linalg.solve(cell.array[:2, :2].T, d.T).T
        frac -= np.round(frac)
        d = frac @ cell.array[:2, :2]
        near = np.einsum("ij,ij->i", d, d) < lateral_r ** 2
        return bool(np.any(positions[substrate_idx[near], 2] > com_z))

    def identify_clusters(self, bonds=False):
        """
        Identify all clusters in the system using BFS.

        Two atoms are connected when they are closer than config.cluster_cutoff (the
        default, used for the removal of fragments during and right after an impact and
        for the cooling groups), or, with bonds=True, when they are bonded: closer than
        the cutoff of their pair of elements in physics/bonds.py (used by physrm, which
        asks whether a species is bonded to the surface).

        Uses ASE's neighbor_list for correct minimum-image distances
        (handles non-orthorhombic / hexagonal cells properly).

        Returns
        -------
        dict
            Dictionary mapping cluster_id to list of atom indices
        """
        from ase.neighborlist import neighbor_list

        if self.atoms is None or len(self.atoms) == 0:
            return {}

        n_atoms = len(self.atoms)
        cutoff = self.config.cluster_cutoff
        if bonds:
            from physics.bonds import bond_cutoff
            elements = sorted(set(self.atoms.get_chemical_symbols()))
            pair_cut = {(a, b): bond_cutoff(a, b) for a in elements for b in elements}
            cutoff = max(max(pair_cut.values()), 0.1)

        # Build adjacency list using ASE neighbor_list (correct PBC for any cell shape).
        # Periodic in x and y only: the cell is periodic along z for the calculator, but
        # the top of the vacuum is not next to the slab bottom. With z periodic, an atom
        # leaving through the top of the cell would be bonded to the fixed layer, count
        # as substrate and never be removed.
        from ase import Atoms
        probe = Atoms(numbers=self.atoms.get_atomic_numbers(),
                      positions=self.atoms.get_positions(),
                      cell=self.atoms.get_cell(), pbc=[True, True, False])
        idx_i, idx_j, dist = neighbor_list('ijd', probe, cutoff)
        if bonds:
            symbols = self.atoms.get_chemical_symbols()
            keep = np.array([d < pair_cut[(symbols[i], symbols[j])]
                             for i, j, d in zip(idx_i, idx_j, dist)], dtype=bool)
            idx_i, idx_j = idx_i[keep], idx_j[keep]

        adjacency = [[] for _ in range(n_atoms)]
        for i, j in zip(idx_i, idx_j):
            adjacency[i].append(j)

        # Find all clusters using breadth-first search
        cluster_labels = -np.ones(n_atoms, dtype=int)
        clusters = {}
        cluster_id = 0

        for start_idx in range(n_atoms):
            if cluster_labels[start_idx] != -1:
                continue

            # Start a new cluster
            queue = deque([start_idx])
            cluster_labels[start_idx] = cluster_id
            members = []

            while queue:
                current = queue.popleft()
                members.append(current)

                for neighbor in adjacency[current]:
                    if cluster_labels[neighbor] == -1:
                        cluster_labels[neighbor] = cluster_id
                        queue.append(neighbor)

            clusters[cluster_id] = members
            cluster_id += 1

        return clusters

    def _substrate_cluster_ids(self, clusters):
        """Ids of the clusters that make up the substrate.

        The substrate is the cluster (or clusters) holding the fixed bottom atoms.
        Every other cluster is a candidate product: a sputtered atom, a volatile
        molecule, a projectile that bounced, or a chunk that has lifted off.

        Layered (van der Waals) substrates only: the gap between two layers can be
        wider than cluster_cutoff, so the upper layers form clusters of their own
        without fixed atoms. With config.max_removable_atoms > 0, a cluster with more
        atoms than that is also substrate if it is stacked on the substrate: its
        lowest atom is no more than config.substrate_stack_gap above the top of the
        substrate found so far, going upward.
        """
        if not clusters:
            return set()
        z = self.atoms.get_positions()[:, 2]
        fixed_set = set(int(i) for i in self.fixed_indices)
        substrate = {cid for cid, members in clusters.items()
                     if any(int(m) in fixed_set for m in members)}
        if not substrate:   # no fixed atoms at all: take the largest cluster
            substrate = {max(clusters, key=lambda c: len(clusters[c]))}
        max_atoms = int(getattr(self.config, "max_removable_atoms", 0) or 0)
        if max_atoms <= 0:
            return substrate
        top = max(z[m] for cid in substrate for m in clusters[cid])
        gap = self.config.substrate_stack_gap
        large = [cid for cid, members in clusters.items()
                 if cid not in substrate and len(members) > max_atoms]
        for cid in sorted(large, key=lambda c: min(z[m] for m in clusters[c])):
            members = clusters[cid]
            if min(z[m] for m in members) <= top + gap:
                substrate.add(cid)
                top = max(top, max(z[m] for m in members))
        return substrate

    def track_depth(self):
        """Follow how deep the current ion goes (called at every NVE step of an impact).

        min_height_diff is the smallest height of the ion above the fixed layer (its
        highest atom) seen so far in this impact. penetrated becomes True when any mobile atom is
        more than config.addfix_penetration_margin below the lowest fixed atom.
        """
        if self._z_bottom is None:
            return
        z = self.atoms.positions[:, 2]
        marks = self.atoms.arrays.get("projectile")
        if marks is not None and marks.any():
            self.min_height_diff = min(self.min_height_diff,
                                       float(z[marks == 1].min()) - self._z_fixed_top)
        if not self.penetrated:
            mobile = np.ones(len(z), dtype=bool)
            mobile[np.asarray(self.fixed_indices, dtype=int)] = False
            margin = self.config.addfix_penetration_margin
            if mobile.any() and z[mobile].min() < self._z_bottom - margin:
                self.penetrated = True

    def addfix_enabled(self):
        """True when addfix is switched on (config.use_addfix); it then needs a block file."""
        if not getattr(self.config, "use_addfix", False):
            return False
        path = getattr(self.config, "addfix_structure", None)
        if not path or not os.path.exists(path):
            raise FileNotFoundError(
                f"use_addfix is True but the block file addfix_structure={path!r} does not exist")
        return True

    def addfix_block_atoms(self):
        """Number of atoms one addfix addition puts under the slab."""
        block = read(self.config.addfix_structure)
        height = float(block.get_cell().array[2, 2])
        n_units = max(1, int(np.ceil(self.config.addfix_add_height / height - 1e-6)))
        return len(block) * n_units

    def add_bottom_block(self):
        """Addfix: put a block of bulk material under the slab and move the fixed layer down.

        The block is a whole number of copies of the lattice unit in
        config.addfix_structure (the smallest number whose height reaches
        config.addfix_add_height), so the lattice below the slab is a clean repeat;
        h is its total height. Every atom already present is moved up by h and the block takes the
        place the slab bottom had, so the slab bottom stays at the same z and all
        heights above it grow by h. The old fixed atoms get thermal velocities and
        become mobile; the block atoms within config.fix_bottom_thickness of its
        bottom are the new fixed layer, and the other block atoms get thermal
        velocities. The cell grows by h along z. The caller thermalizes afterwards.

        Returns
        -------
        float
            The height h added (Angstrom).
        """
        block = read(self.config.addfix_structure)
        cell = self.atoms.get_cell().array
        block_cell = block.get_cell().array
        if not np.allclose(block_cell[:2], cell[:2], atol=0.05):
            raise ValueError(
                "addfix_structure must have the lateral cell vectors of the slab.\n"
                f"  slab:  a = {cell[0]}, b = {cell[1]}\n"
                f"  block: a = {block_cell[0]}, b = {block_cell[1]}")
        height = float(block_cell[2, 2])
        if height <= 0 or abs(block_cell[2, 0]) > 1e-6 or abs(block_cell[2, 1]) > 1e-6:
            raise ValueError("addfix_structure needs its third cell vector along z; "
                             "its length is the thickness the block adds")
        block.wrap()
        # whole lattice units only: the smallest number that reaches addfix_add_height
        n_units = max(1, int(np.ceil(self.config.addfix_add_height / height - 1e-6)))
        if n_units > 1:
            block = block.repeat((1, 1, n_units))
            height *= n_units
        block_pos = block.get_positions()
        block_z = block_pos[:, 2] - block_pos[:, 2].min()
        n_block = len(block)

        old_fixed = np.asarray(self.fixed_indices, dtype=int)
        positions = self.atoms.get_positions()
        z_bottom = float(positions[old_fixed, 2].min())
        masses_old = self.atoms.get_masses()
        velocities = self.atoms.get_velocities()
        rng = np.random.default_rng([int(self.config.random_seed), len(self.atoms), self.n_addfix])
        kT = units.kB * self.config.substrate_temperature

        # the old fixed layer becomes mobile, at the substrate temperature
        velocities[old_fixed] = (rng.standard_normal((len(old_fixed), 3))
                                 * np.sqrt(kT / masses_old[old_fixed])[:, None])
        positions[:, 2] += height

        calculator = self.atoms.calc
        self.atoms.set_constraint()
        self.atoms.set_positions(positions)
        self.atoms.set_velocities(velocities)

        block_pos[:, 2] = block_z + z_bottom
        new_atoms = Atoms(block.get_chemical_symbols(), positions=block_pos)
        new_fixed_local = np.where(block_z <= self.config.fix_bottom_thickness)[0]
        block_vel = (rng.standard_normal((n_block, 3))
                     * np.sqrt(kT / new_atoms.get_masses())[:, None])
        block_vel[new_fixed_local] = 0.0
        n_old = len(self.atoms)
        self.atoms += new_atoms
        velocities = self.atoms.get_velocities()
        velocities[n_old:] = block_vel
        self.atoms.set_velocities(velocities)

        new_cell = cell.copy()
        new_cell[2, 2] += height
        self.atoms.set_cell(new_cell, scale_atoms=False)

        # Check the joint. The old fixed atoms never moved, so the shortest distance
        # between them and the block must be a normal bond length of the block itself.
        # Mobile atoms that an impact pushed to (or just below) the old bottom can sit
        # too close to a block atom; they are counted and reported.
        from ase.neighborlist import neighbor_list
        i_idx, j_idx, dist = neighbor_list("ijd", self.atoms, 4.0)
        was_fixed = np.zeros(len(self.atoms), dtype=bool)
        was_fixed[old_fixed] = True
        from_block = i_idx >= n_old
        to_fixed = from_block & was_fixed[j_idx]
        inside = from_block & (j_idx >= n_old)
        if to_fixed.any() and inside.any():
            d_joint, d_block = float(dist[to_fixed].min()), float(dist[inside].min())
            print(f"Addfix joint: shortest distance block to old fixed layer {d_joint:.2f} Å "
                  f"(shortest distance inside the block {d_block:.2f} Å)")
            if abs(d_joint - d_block) > 0.10 * d_block:
                print("WARNING: the block does not continue the slab bottom (wrong plane, "
                      "registry or lattice constant); check addfix_structure")
            crowded = from_block & (j_idx < n_old) & ~was_fixed[j_idx] & (dist < 0.8 * d_block)
            if crowded.any():
                print(f"WARNING: {len(set(j_idx[crowded]))} displaced atom(s) of the old slab "
                      f"are closer than {0.8 * d_block:.2f} Å to a block atom (shortest "
                      f"{dist[crowded].min():.2f} Å); the slab bottom was already damaged")
        else:
            print("WARNING: no block atom within 4 Å of the old fixed layer; "
                  "check addfix_structure")
        self.atoms.calc = calculator
        self.simulation_cell = self.atoms.get_cell()

        self.fixed_indices = n_old + new_fixed_local
        if self.z_surface_initial is not None:
            self.z_surface_initial += height
        if self.z_surface is not None:
            self.z_surface += height
        self._z_bottom = z_bottom
        self._z_fixed_top = float(self.atoms.positions[self.fixed_indices, 2].max())
        self.min_height_diff = np.inf
        self.penetrated = False
        self.n_addfix += 1
        print(f"Addfix: added {n_block} atoms ({n_units} lattice unit(s), {height:.2f} Å) under the slab; "
              f"{len(old_fixed)} atoms released, {len(self.fixed_indices)} atoms fixed; "
              f"cell height {new_cell[2, 2]:.2f} Å; {len(self.atoms)} atoms in total")
        return height

    def get_system_info(self):
        """Get current system information"""
        positions = self.atoms.get_positions()
        symbols = self.atoms.get_chemical_symbols()
        
        info = {
            'total_atoms': len(self.atoms),
            'fixed_atoms': len(self.fixed_indices),
            'mobile_atoms': len(self.atoms) - len(self.fixed_indices),
            'z_min': np.min(positions[:, 2]),
            'z_max': np.max(positions[:, 2]),
            'atom_types': {symbol: symbols.count(symbol) for symbol in set(symbols)}
        }
        
        return info