"""
System setup and initialization for oxygen bombardment simulation
"""
from collections import Counter, deque

import numpy as np
from ase import units
from ase import Atoms
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from physics.projectiles import build_atoms
from physics.sources import make_source


class SystemSetup:
    """Handle system initialization and atom management"""
    
    def __init__(self, config):
        self.config = config
        self.atoms = None
        self.fixed_indices = []
        self.simulation_cell = None
        self.z_surface = None  # Top of substrate, recalculated before each oxygen insertion
        self.z_surface_initial = None  # Reference z_surface refreshed each impact, used for cluster removal
        # np.random seeds MaxwellBoltzmannDistribution (velocity init); per-impact
        # projectile sampling lives in the Source, which owns its own RNG.
        np.random.seed(config.random_seed)
        self.source = make_source(config)
    
    def load_initial_structure(self, xyz_file):
        """Load the initial WS2 structure from XYZ file"""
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
                f"(< min_fixed_atoms={min_fixed}) — bottom anchor is corrupt "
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
        """Add the next incoming projectile above the system.

        The projectile species, energy, velocity direction, lateral position and
        (for diatomics and polyatomics) orientation come from the configured
        Source (see sources.py / projectiles.py). This replaced the old
        per-species if/elif ladder; behavior for O/O2/Cl/BCl under the default
        FixedSource is unchanged apart from the RNG stream (see consolidation
        plan).
        """
        positions = self.atoms.get_positions()
        
        # Calculate z_surface (current top of the system, used for ion placement)
        z_coords = positions[:, 2]
        self.z_surface = np.max(z_coords)

        # Recompute z_surface reference from W in the substrate. Two modes:
        #   "nW_protect" (default): W in any slab cluster (n_W >= 2). Stale lofted
        #       single-W fragments sit alone in n_W == 1 clusters and are excluded.
        #   "main_cluster_protect" (3D WO3): W in the MAIN fixed-anchored substrate
        #       cluster only, so lofted W-bearing ejecta can't inflate the reference.
        removal_mode = getattr(self.config, "removal_mode", "nW_protect")
        symbols_arr = np.array(self.atoms.get_chemical_symbols())
        w_mask = symbols_arr == "W"
        clusters_for_ref = self.identify_clusters()
        slab_w_z = []
        if removal_mode == "general":
            # any material: the highest atom of the substrate clusters, any element
            # (slab_w_z holds substrate z values here, not only W)
            for cid in self._substrate_cluster_ids(clusters_for_ref):
                slab_w_z.extend(positions[m, 2] for m in clusters_for_ref[cid])
        elif removal_mode == "main_cluster_protect":
            main_cid = self._identify_main_cluster_id(clusters_for_ref)
            if main_cid is not None:
                slab_w_z = [positions[m, 2] for m in clusters_for_ref[main_cid]
                            if symbols_arr[m] == "W"]
        elif removal_mode == "any_W_protect":
            # Reference = max-z over ALL W (matches the radical pipeline); a
            # pure-metal slab is one connected cluster, so single-W exclusion
            # is unnecessary here.
            if w_mask.any():
                slab_w_z = list(positions[w_mask, 2])
        else:
            for members in clusters_for_ref.values():
                n_W_in_cluster = sum(1 for m in members if symbols_arr[m] == "W")
                if n_W_in_cluster >= 2:
                    slab_w_z.extend(positions[m, 2] for m in members
                                    if symbols_arr[m] == "W")
        if slab_w_z:
            self.z_surface_initial = float(max(slab_w_z))
        elif w_mask.any():
            # Fallback: no qualifying substrate cluster (slab fully fragmented).
            # Use global max-z W. Indicates simulation is past meaningful range.
            self.z_surface_initial = float(positions[w_mask, 2].max())
            print("WARNING: no substrate cluster found; slab may have fragmented. "
                  "Reference falls back to global max-z W.")
        else:
            self.z_surface_initial = self.z_surface  # fallback if no W at all
        print(f"Z-surface reference (refreshed): {self.z_surface_initial:.3f} Å "
              f"(from {len(slab_w_z)} substrate atoms)")

        # Placement height: ignore floaters far above the
        # substrate when choosing where to spawn the projectile — a bounced
        # ion lingering below the escape cut used to inflate the insertion
        # height so much that the next impact never reached the surface
        # within the impact window (silently missed dose).
        _sane = z_coords[z_coords <= self.z_surface_initial + 20.0]
        if len(_sane):
            self.z_surface = float(_sane.max())
        
        # Ask the configured Source for the next projectile (species, energy,
        # velocity, lateral position, orientation).
        spec = self.source.next_impact(self.atoms)
        proj = spec.projectile

        # Lateral position via fractional coordinates (correct for hexagonal
        # cells); z = current surface + offset. COM placement is shared across
        # all projectile types and sources.
        cell = self.atoms.get_cell()
        cart_xy = spec.frac_xy[0] * cell[0, :2] + spec.frac_xy[1] * cell[1, :2]
        x_impact = float(cart_xy[0])
        y_impact = float(cart_xy[1])
        # a source may set its own height and NVE window per impact (ion_radical)
        z_offset = self.config.z_offset if spec.z_offset_A is None else spec.z_offset_A
        if spec.impact_duration_fs is None:
            self.impact_duration_fs = self.config.impact_duration  # read by the controller
        else:
            self.impact_duration_fs = spec.impact_duration_fs
        z_impact = self.z_surface + z_offset
        com = (x_impact, y_impact, z_impact)

        print(f"Adding incoming {proj.name} at ({x_impact:.3f}, {y_impact:.3f}, {z_impact:.3f})")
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

        impact_vel_physical = float(np.linalg.norm(spec.velocity)) * units.fs  # Å/fs
        print(
            f"Impact velocity ({proj.name}): "
            f"{impact_vel_physical:.3f} Angstrom/fs ({spec.energy_eV:.3f} eV)"
        )

        return added_indices  # Return list of added indices
    
    def remove_clusters_above_surface(self, clusters=None, require_departing=True):
        """
        Remove detached clusters from the system.

        require_departing : bool
            If True (default), a cluster must be moving upward ((com_vz > 0 or not require_departing)) to be
            removed. If False, the upward-velocity gate
            is dropped so floating clusters that have lost their velocity (e.g. a
            radical that bounced and was cooled) are still removed. Every caller
            in this package uses the default (True).

        Branch on W-count per cluster:
          n_W >= 2: slab layer (each WS2/WO3 monolayer has 36 W) -- never remove.
          n_W == 1: WOxCly etch product candidate -- remove if com_z > margin AND (com_vz > 0 or not require_departing).
          n_W == 0: bare BCl/Cl/O scatter -- remove if len < small_cluster_max AND com_z > margin AND (com_vz > 0 or not require_departing).

        Surface reference `z_surface_initial` is computed in `add_incoming_ion`
        as max-z over W atoms in clusters with n_W >= 2 (slab clusters), so
        stale lofted single-W fragments do not pollute it.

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
                'sputtered_W': 0,
                'sputtered_S': 0,
                'removed_O': 0,
                'removed_Cl': 0,
                'removed_B': 0,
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

        # Step 2: Use FIXED z_surface from first impact (not current/dynamic z_surface)
        if self.z_surface_initial is None:
            print("Warning: z_surface_initial not set, using current configuration")
            symbols_arr = np.array(symbols)
            w_mask = symbols_arr == "W"
            general = getattr(self.config, "removal_mode", "general") == "general"
            self.z_surface_initial = float(positions[w_mask, 2].max()) if (w_mask.any() and not general) \
                else float(positions[:, 2].max())

        z_surface = self.z_surface_initial
        print(f"Z-surface (refreshed this impact): {z_surface:.2f} Å")
        print(f"Current max z: {positions[:, 2].max():.2f} Å")

        # Slab protection: clusters with n_W >= 2 are treated as slab layers
        # and never removed. The reference (set in add_incoming_ion) is taken
        # from W in n_W >= 2 clusters only, so single-W stale fragments don't
        # inflate the bar. Height + departing-velocity gates filter transient
        # mid-impact single-W bond stretches.
        atoms_to_remove = []
        removed_cluster_info = []
        fixed_set = set(self.fixed_indices)

        # In "main_cluster_protect" mode we protect only the main fixed-anchored
        # substrate cluster and allow ANY other departing fragment to be removed
        # (including W-bearing WOxCly etch products and multi-W ejecta).
        removal_mode = getattr(self.config, "removal_mode", "nW_protect")
        main_cid = (self._identify_main_cluster_id(clusters)
                    if removal_mode == "main_cluster_protect" else None)
        substrate_ids = (self._substrate_cluster_ids(clusters)
                         if removal_mode == "general" else set())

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

            # Branch on W-count: clusters with n_W >= 2 are slab layers
            # (each WS2/WO3 monolayer has 36 W). Clusters with n_W <= 1 are
            # candidate etch products (WOxCly with one W, or BCl/Cl/O scatter
            # products with no W). The com_z + com_vz gates filter transient
            # mid-impact bond stretches that briefly satisfy n_W == 1.
            small_cluster_max = getattr(self.config, 'small_cluster_max_atoms', 5)
            max_removable_W = getattr(self.config, 'max_removable_W', 1)
            n_W_in_cluster = sum(1 for m in members if symbols[m] == 'W')
            margin_z = z_surface + self.config.cluster_removal_margin

            if removal_mode == "general":
                # Any material: substrate clusters stay, every other cluster that
                # has left the surface goes, whatever its elements.
                if cid in substrate_ids:
                    remove = False
                    reason = ""
                else:
                    remove = (com_z > margin_z and (com_vz > 0 or not require_departing))
                    reason = (f"detached cluster ({len(members)} atoms, "
                              f"COM z={com_z:.2f} Å > {margin_z:.2f}, vz={com_vz:.4f})") if remove else ""
            elif removal_mode == "main_cluster_protect":
                # Protect only the main substrate cluster; any other fragment that
                # has departed the surface is removable, regardless of W count.
                if cid == main_cid:
                    remove = False
                    reason = ""
                else:
                    remove = (com_z > margin_z and (com_vz > 0 or not require_departing))
                    reason = (f"departing fragment ({len(members)} atoms, "
                              f"{n_W_in_cluster} W, COM z={com_z:.2f} Å > {margin_z:.2f}, "
                              f"vz={com_vz:.4f})") if remove else ""
            elif removal_mode == "any_W_protect":
                # Protect ANY cluster containing W (n_W >= 1); only small W-free
                # scatter products that have departed are removable. Used for
                # pure-metal (W slab) and inert-Ar substrates where single-W
                # etch products should NOT leave (contrast with nW_protect).
                if n_W_in_cluster >= 1:
                    remove = False
                    reason = ""
                else:
                    remove = (
                        len(members) < small_cluster_max
                        and com_z > margin_z
                        and (com_vz > 0 or not require_departing)
                    )
                    reason = (f"departing fragment ({len(members)} atoms, "
                              f"COM z={com_z:.2f} Å > {margin_z:.2f}, vz={com_vz:.4f})") if remove else ""
            elif removal_mode == "volatile_W_etch":
                # Reactive (Cl/O) bombardment of a W-metal or oxide slab. Protect
                # the bare-metal substrate AND bare-W recoils (do not spuriously
                # etch metal), but REMOVE a departing VOLATILE tungsten compound
                # — exactly one W bonded to >=1 Cl or O (WClx / WOx) — since that
                # desorbing product IS the etch channel this study counts.
                # Connectivity guarantees only a detached fragment forms its own
                # small cluster; a still-bonded surface WClx stays inside the
                # n_W >= 2 slab cluster and is never seen here. Contrast
                # any_W_protect (retains WClx/WOx for uptake studies).
                has_cl_or_o = any(symbols[m] in ("Cl", "O") for m in members)
                if n_W_in_cluster == 1 and has_cl_or_o:
                    remove = (com_z > margin_z and (com_vz > 0 or not require_departing))
                    reason = (f"volatile WOxCly etch product ({n_W_in_cluster} W, "
                              f"{len(members)} atoms, COM z={com_z:.2f} Å > {margin_z:.2f}, "
                              f"vz={com_vz:.4f})") if remove else ""
                elif n_W_in_cluster >= 1:
                    # bare-W recoil or multi-W chunk — protect (keep the metal).
                    remove = False
                    reason = ""
                else:
                    # n_W == 0: bare Cl/O scatter product.
                    remove = (
                        len(members) < small_cluster_max
                        and com_z > margin_z
                        and (com_vz > 0 or not require_departing)
                    )
                    reason = (f"departing fragment ({len(members)} atoms, "
                              f"COM z={com_z:.2f} Å > {margin_z:.2f}, vz={com_vz:.4f})") if remove else ""
            elif n_W_in_cluster > max_removable_W:
                # Multi-W fragment above the removable cap — protect as (swollen)
                # substrate, never remove. Real volatile etch products are mono-/
                # di-nuclear in W; larger W-bearing clusters are condensed chunks the
                # connectivity graph split off (raise cluster_cutoff to reduce this),
                # not gas-phase molecules.
                remove = False
                reason = ""
            elif n_W_in_cluster >= 1:
                # WOxCly etch product candidate (1 <= n_W <= max_removable_W).
                # Remove if departing above margin.
                remove = (com_z > margin_z and (com_vz > 0 or not require_departing))
                reason = (f"WOxCly etch product ({n_W_in_cluster} W, {len(members)} atoms, "
                          f"COM z={com_z:.2f} Å > {margin_z:.2f}, vz={com_vz:.4f})") if remove else ""
            else:
                # n_W == 0: bare BCl/Cl/O scatter product.
                remove = (
                    len(members) < small_cluster_max
                    and com_z > margin_z
                    and (com_vz > 0 or not require_departing)
                )
                reason = (f"departing fragment ({len(members)} atoms, "
                          f"COM z={com_z:.2f} Å > {margin_z:.2f}, vz={com_vz:.4f})") if remove else ""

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
        # surface — but because positions are never wrapped in z, the minimum-image
        # cluster finder folds it back onto the slab (n_W >= 2) and never removes
        # it. It then accumulates, gets miscounted as chemisorbed, and balloons the
        # cell on the next restart (slab span recomputed from the runaway z). Catch
        # these by TRUE (unwrapped) height here, regardless of cluster or velocity.
        escape_h = getattr(self.config, "escape_height_above_surface", 80.0)
        escape_cut = z_surface + escape_h
        z_all = positions[:, 2]
        # Below-slab penetrator cut: the symmetric counterpart —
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
            print(f"  Removing {len(escaped)} escaped atom(s) above "
                  f"z_surface+{escape_h:.0f}={escape_cut:.1f} Å ({comp}); "
                  f"max z={z_all[escaped].max():.1f} Å")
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
            # Preserve custom per-atom arrays (e.g. orig_id identity tracking
            # used by the Impact_Surrogate labeler) through the rebuild. The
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
                'sputtered_W': symbol_counts.get('W', 0),
                'sputtered_S': symbol_counts.get('S', 0),
                'removed_O': symbol_counts.get('O', 0),
                'removed_Cl': symbol_counts.get('Cl', 0),
                'removed_B': symbol_counts.get('B', 0),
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
                'sputtered_W': 0,
                'sputtered_S': 0,
                'removed_O': 0,
                'removed_Cl': 0,
                'removed_B': 0,
                'removed_clusters': [],
                'cluster_details': [],
                'removed_indices': [],
                'z_surface': z_surface,
                'removal_threshold': None,
            }
    

    def identify_clusters(self):
        """
        Identify all clusters in the system using BFS with cluster_cutoff.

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

        # Build adjacency list using ASE neighbor_list (correct PBC for any cell shape)
        idx_i, idx_j = neighbor_list('ij', self.atoms, cutoff)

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

                for neighbour in adjacency[current]:
                    if cluster_labels[neighbour] == -1:
                        cluster_labels[neighbour] = cluster_id
                        queue.append(neighbour)

            clusters[cluster_id] = members
            cluster_id += 1

        return clusters

    def _substrate_cluster_ids(self, clusters):
        """Ids of the clusters that make up the substrate ("general" removal mode).

        The substrate is the cluster (or clusters) holding the fixed bottom atoms,
        plus every cluster with more than config.max_removable_atoms atoms that is
        stacked on it: its lowest atom is no more than config.substrate_stack_gap
        above the top of the substrate found so far, going upward. A 3D crystal is
        one cluster anchored by the fixed atoms. In a layered material the upper
        layers hold no fixed atom (the gap between layers is wider than
        cluster_cutoff); their size and their position on the stack keep them.
        Everything else is a product: a sputtered atom, a volatile molecule, a
        projectile that bounced, or a large chunk that has lifted off.
        """
        if not clusters:
            return set()
        z = self.atoms.get_positions()[:, 2]
        fixed_set = set(int(i) for i in self.fixed_indices)
        substrate = {cid for cid, members in clusters.items()
                     if any(int(m) in fixed_set for m in members)}
        if not substrate:   # no fixed atoms at all: take the largest cluster
            substrate = {max(clusters, key=lambda c: len(clusters[c]))}
        top = max(z[m] for cid in substrate for m in clusters[cid])
        max_atoms = getattr(self.config, "max_removable_atoms", 20)
        gap = getattr(self.config, "substrate_stack_gap", 7.0)
        large = [cid for cid, members in clusters.items()
                 if cid not in substrate and len(members) > max_atoms]
        for cid in sorted(large, key=lambda c: min(z[m] for m in clusters[c])):
            members = clusters[cid]
            if min(z[m] for m in members) <= top + gap:
                substrate.add(cid)
                top = max(top, max(z[m] for m in members))
        return substrate

    def _identify_main_cluster_id(self, clusters):
        """Return the cluster id of the main substrate cluster.

        Used in "main_cluster_protect" removal mode. The main substrate is the
        cluster anchored by the most fixed bottom atoms (ties broken by size);
        if no cluster contains fixed atoms, fall back to the largest cluster.
        """
        if not clusters:
            return None
        fixed_set = set(int(i) for i in self.fixed_indices)
        best_cid, best_key = None, (-1, -1)
        for cid, members in clusters.items():
            overlap = sum(1 for m in members if m in fixed_set)
            key = (overlap, len(members))
            if key > best_key:
                best_key, best_cid = key, cid
        # No fixed atoms in any cluster -> protect the largest cluster instead.
        if best_key[0] <= 0:
            best_cid = max(clusters, key=lambda c: len(clusters[c]))
        return best_cid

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