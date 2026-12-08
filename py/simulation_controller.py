"""
Main simulation controller: equilibration, then impact and cooling cycles
"""
import copy
import numpy as np
import os
import time
from collections import Counter
from ase.io import write

from physics.projectiles import has_light_atoms

# Exit code of main.py when an H or He atom went through the slab bottom: run.sh then
# deletes the run and runs it again without the light atoms.
LIGHT_ATOM_EXIT_CODE = 3


class LightAtomThrough(Exception):
    """An H or He atom went through the slab bottom, and the ions hold light atoms."""


class ImpactSimulation:
    """Main simulation controller: equilibration, then impact and cooling cycles"""
    
    def __init__(self, config, system_setup, md_engine):
        self.config = config
        self.system = system_setup
        self.md = md_engine
        self.impact_count = 0
        self.current_impact = 0  # For restart capability
        
        # Create output directories
        self.setup_output_directories()
    
    def setup_output_directories(self):
        """Create necessary output directories"""
        self.output_dir = "simulation_output"
        self.trajectory_dir = os.path.join(self.output_dir, "trajectories")
        self.data_dir = os.path.join(self.output_dir, "data_files")
        
        for directory in [self.output_dir, self.trajectory_dir, self.data_dir]:
            os.makedirs(directory, exist_ok=True)
        
        print(f"Output directories created in {self.output_dir}")

    def _write_snapshot(self, filepath, atoms=None, *, wrap=True):
        """Persist a snapshot ensuring atoms reside inside the simulation cell."""
        source_atoms = atoms if atoms is not None else self.system.atoms
        atoms_to_write = source_atoms.copy()

        if wrap:
            # Wrap only in x,y (not z) for surface simulations
            atoms_to_write.wrap(pbc=[True, True, False])

        # ASE complains if a calculator is present while writing XYZ, so detach temporarily
        calculator = atoms_to_write.calc
        atoms_to_write.calc = None
        write(filepath, atoms_to_write)
        atoms_to_write.calc = calculator
    
    def run_equilibration(self):
        """Run initial equilibration of the system"""
        print("=" * 60)
        print("PHASE 1: SYSTEM EQUILIBRATION")
        print("=" * 60)
        
        # Initial system info
        info = self.system.get_system_info()
        print(f"Initial system: {info['total_atoms']} atoms ({info['mobile_atoms']} mobile)")
        
        # Calculate number of equilibration steps. The velocities are drawn at the
        # target temperature on a relaxed lattice, so half of that kinetic energy
        # turns into potential energy within a few tens of fs; the thermostat needs
        # several time constants to bring the slab back up to the target.
        equil_time = self.config.equilibration_time  # fs
        equil_steps = int(equil_time / self.config.timestep)
        
        # Run initial NVE to check energy conservation
        print("\nStep 1: Short NVE run to check system stability...")
        initial_temp = self.md.get_current_temperature()
        print(f"Initial temperature: {initial_temp:.1f} K")
        
        # Setup trajectory directory for equilibration
        equil_traj_dir = os.path.join(self.trajectory_dir, "equilibration")
        
        nve_steps = min(1000, equil_steps // 4)
        temp_after_nve = self.md.run_nve(
            nve_steps,
            trajectory_dir=equil_traj_dir,
            phase_name="equilibration_nve"
        )
        
        # Thermostat to target temperature
        print(f"\nStep 2: Thermostatting to {self.config.target_temp} K...")
        thermo_steps = equil_steps - nve_steps
        
        final_temp = self.md.run_stratified_berendsen(
            self.config.target_temp, 
            thermo_steps,
            trajectory_dir=equil_traj_dir,
            phase_name="equilibration_thermostat"
        )
        
        # Save equilibrated structure as after_cooling_0000.xyz with per-atom kinetic energies
        equil_file = os.path.join(self.data_dir, "after_cooling_0000.xyz")
        self.md.save_snapshot_with_energy(equil_file)
        print(f"Equilibrated structure with kinetic energies saved to {equil_file}")
        
        print(f"Equilibration completed. Final temperature: {final_temp:.1f} K")
        return final_temp
    
    def run_single_impact(self, impact_number, initial_substrate_atoms):
        """Run a single ion impact"""
        print("=" * 60)
        print(f"PHASE 2: IMPACT #{impact_number}")
        print("=" * 60)
        
        # Add the incoming ion
        added_indices = self.system.add_incoming_ion()
        print(f"Added incoming ion at indices {added_indices}")
        
        # Update MD engine with new system
        self.md.atoms = self.system.atoms
        # Re-attach calculator to the new atoms object
        self.md.atoms.calc = self.md.calculator
        self.md.setup_constraints()  # Update constraints for new system size

        # A thermal radical first flies to the surface; the impact time starts there.
        spec = getattr(self.system, "last_spec", None)
        if spec is not None and spec.kind == "radical":
            self._fly_radical()

        # Get initial energies
        initial_energy = self.md.get_system_energy()
        print(f"Initial total energy: {initial_energy['total']:.3f} eV")
        
        # Calculate impact simulation steps
        impact_duration_fs = self.config.impact_duration
        impact_steps = int(impact_duration_fs / self.config.timestep)
        
        # Run impact simulation (NVE)
        print(f"\nRunning impact simulation for {impact_duration_fs} fs...")
        start_temp = self.md.get_current_temperature()
        
        # Trajectory file: single numbered file per impact cycle (impact + cooling appended)
        traj_file = os.path.join(self.trajectory_dir, f"{impact_number:04d}.xyz")

        # Define periodic cluster removal callback to catch detached clusters during impact
        def periodic_cluster_removal():
            """Called periodically during impact to remove detached clusters"""
            # Identify clusters once and reuse for removal
            clusters = self.system.identify_clusters()
            removal_info = self.system.remove_clusters_above_surface(clusters=clusters)
            if removal_info['total_removed'] > 0:
                print(f"  Periodic removal: {removal_info['total_removed']} atoms from {len(removal_info['removed_clusters'])} cluster(s)")
                print("    " + ", ".join(
                    f"{sym}: {n}" for sym, n in sorted(removal_info['removed_counts'].items())))
                # Update MD engine with modified atoms and fixed indices
                self.md.atoms = self.system.atoms
                self.md.fixed_indices = self.system.fixed_indices  # Update fixed indices!
                self.md.atoms.calc = self.md.calculator
                self.md.setup_constraints()

        # Run NVE dynamics for impact with trajectory saving and periodic cluster removal
        final_temp = self.md.run_nve(
            impact_steps,
            trajectory_file=traj_file,
            phase_name=f"impact_{impact_number:04d}",
            periodic_callback=periodic_cluster_removal,
            callback_interval_fs=self.config.periodic_removal_interval,
            step_monitor=self.system.track_depth if self.system.addfix_enabled() else None
        )
        
        # Get final energies
        final_energy = self.md.get_system_energy()
        print(f"Final total energy: {final_energy['total']:.3f} eV")
        print(f"Energy change: {final_energy['total'] - initial_energy['total']:.3f} eV")
        
        # Note: No additional cluster removal needed here since the periodic callback
        # already performed cluster removal at the end of the impact phase
        # Also no need to save after_impact file - we only save after_cooling files
        
        return {
            'impact_number': impact_number,
            'start_temp': start_temp,
            'final_temp': final_temp,
            'energy_change': final_energy['total'] - initial_energy['total'],
            'atoms_after_impact': len(self.system.atoms),
            'added_indices': added_indices
        }
    
    def run_cooling_phase(self, impact_number, initial_substrate_atoms):
        """Run cooling phase after impact"""
        print(f"\nCOOLING PHASE after impact #{impact_number}")
        print("-" * 40)
        
        # Trajectory file: append cooling frames to the same impact cycle file
        traj_file = os.path.join(self.trajectory_dir, f"{impact_number:04d}.xyz")

        # Clean up any detached clusters before cooling
        print("Pre-cooling cleanup: removing detached clusters...")
        clusters = self.system.identify_clusters()
        removal_info = self.system.remove_clusters_above_surface(clusters=clusters)
        if removal_info['total_removed'] > 0:
            self.md.atoms = self.system.atoms
            self.md.fixed_indices = self.system.fixed_indices
            self.md.atoms.calc = self.md.calculator
            self.md.setup_constraints()
            print(f"  Pre-cooling removal: {removal_info['total_removed']} atoms")
            print("    " + ", ".join(
                f"{sym}: {n}" for sym, n in sorted(removal_info['removed_counts'].items())))

        # Addfix: the ion came too close to the slab bottom, so thicken the slab from
        # below before cooling (the cooling then thermalizes the new block too).
        if (self.system.addfix_enabled()
                and self.system.min_height_diff < self.config.addfix_threshold_height):
            print(f"Ion came within {self.system.min_height_diff:.1f} Å of the fixed layer "
                  f"(threshold {self.config.addfix_threshold_height:.1f} Å)")
            self._addfix(impact_number, "ion close to the bottom")

        # Identify clusters for thermostating (after cleanup)
        print("Identifying clusters for cluster-based thermostating...")
        clusters = self.system.identify_clusters()
        print(f"Found {len(clusters)} clusters")

        # Print cluster information
        symbols = self.system.atoms.get_chemical_symbols()
        for cid, members in clusters.items():
            cluster_symbols = Counter(symbols[i] for i in members)
            cluster_comp = " ".join(f"{s}:{c}" for s, c in sorted(cluster_symbols.items()))
            print(f"  Cluster {cid}: {len(members)} atoms ({cluster_comp})")

        # Berendsen cooling, each cluster and each depth layer inside it on its own
        # (append cooling frames to trajectory).
        start_temp = self.md.get_current_temperature()
        final_temp = self._cool(clusters, traj_file, f"cooling_{impact_number:04d}",
                                n_trajectory_frames=9)

        # Physisorbed-species removal: what is still not bonded to the substrate after
        # the impact and the cooling is taken out before the next impact.
        if getattr(self.config, "remove_physisorbed", True):
            removal_info = self.system.remove_clusters_above_surface(
                clusters=self.system.identify_clusters(bonds=True), physisorbed=True)
            if removal_info['total_removed'] > 0:
                self.md.atoms = self.system.atoms
                self.md.fixed_indices = self.system.fixed_indices
                self.md.atoms.calc = self.md.calculator
                self.md.setup_constraints()
                print(f"  Post-cooling (physisorbed) removal: {removal_info['total_removed']} atoms")
                print("    " + ", ".join(
                    f"{sym}: {n}" for sym, n in sorted(removal_info['removed_counts'].items())))
                clusters = self.system.identify_clusters()

        # Save cooled structure with per-atom kinetic energies (the arrival is logged
        # first: a restart trims arrivals.txt to the snapshots that exist)
        self._log_arrival(impact_number)
        cooled_file = os.path.join(self.data_dir, f"after_cooling_{impact_number:04d}.xyz")
        self.md.save_snapshot_with_energy(cooled_file)
        print(f"Saved cooled structure with kinetic energies to {cooled_file}")
        
        return {
            'start_temp': start_temp,
            'final_temp': final_temp,
            'atoms_after_cooling': len(self.system.atoms),
            'n_clusters': len(clusters)
        }
    
    def _cool(self, clusters, traj_file, phase_name, n_trajectory_frames=None):
        """Berendsen cooling for thermostat_time, then longer if the slab is still hot.

        After the first thermostat_time, the cooling goes on in pieces of
        cooling_extension_time for as long as the slab is still hot (see _still_hot),
        up to max_thermostat_time in total. An energetic impact leaves the upper
        layers hot and the slab ringing along z, and that energy takes longer to
        remove than one fixed cooling time allows.
        Returns the average temperature of the mobile atoms at the end.
        """
        cfg = self.config
        target = cfg.target_temp
        final_temp = self.md.run_cluster_based_berendsen(
            clusters, target, int(cfg.thermostat_time / cfg.timestep),
            trajectory_file=traj_file, phase_name=phase_name,
            n_trajectory_frames=n_trajectory_frames)

        tolerance = float(getattr(cfg, "cooling_temperature_tolerance", 0.0) or 0.0)
        piece = float(getattr(cfg, "cooling_extension_time", 0.0) or 0.0)
        max_time = float(getattr(cfg, "max_thermostat_time", cfg.thermostat_time))
        total = cfg.thermostat_time
        if tolerance <= 0 or piece <= 0:
            return final_temp
        while total + piece <= max_time + 1e-9:
            hot = self._still_hot(target, tolerance)
            if hot is None:
                break
            print(f"Still hot after {total:.0f} fs of cooling ({hot}; target {target:.0f} K, "
                  f"tolerance {tolerance:.0f} K): cooling {piece:.0f} fs more")
            final_temp = self.md.run_cluster_based_berendsen(
                clusters, target, int(piece / cfg.timestep),
                trajectory_file=traj_file, phase_name=phase_name,
                n_trajectory_frames=1 if n_trajectory_frames else None)
            total += piece
        hot = self._still_hot(target, tolerance)
        if hot is not None:
            print(f"WARNING: still hot after {total:.0f} fs of cooling ({hot}); "
                  "max_thermostat_time reached")
        else:
            print(f"Cooling done after {total:.0f} fs")
        return final_temp

    def _still_hot(self, target, tolerance):
        """None when the cooling can stop, else a short description of what is hot.

        Uses the group temperatures of the last thermostat run, averaged over its
        last 100 fs. The slab is still hot when
        - the mean over all thermostatted atoms is above target + tolerance, or
        - a group of 20 atoms or more is above target + tolerance + 2 sigma, where
          sigma = target * sqrt(2 / (3 N)) is the natural temperature fluctuation of
          N atoms (55 K for 20 atoms at 300 K, 27 K for 80). Without that allowance
          the hottest of a dozen small layers is above the limit by chance alone.
        """
        groups = getattr(self.md, "group_temperatures", [])
        n_total = sum(n for n, _ in groups)
        if n_total == 0:
            return None
        mean = sum(n * t for n, t in groups) / n_total
        if mean > target + tolerance:
            return f"mean {mean:.0f} K"
        for n, t in groups:
            if n >= 20 and t > target + tolerance + 2.0 * target * np.sqrt(2.0 / (3.0 * n)):
                return f"a layer of {n} atoms at {t:.0f} K"
        return None

    def _radical_arrived(self):
        """True when an atom of the incoming radical (the atoms marked "projectile") is
        within config.radical_contact_distance of any other atom, or when the radical
        moves away from the surface (its center of mass moving up)."""
        atoms = self.md.atoms
        mark = atoms.arrays.get("projectile")
        if mark is None:
            return True
        mine = np.flatnonzero(mark == 1)
        others = np.flatnonzero(mark == 0)
        if len(mine) == 0 or len(others) == 0:
            return True
        contact = float(self.config.radical_contact_distance)
        if min(atoms.get_distances(i, others, mic=True).min() for i in mine) < contact:
            return True
        momentum_z = float((atoms.get_masses()[mine] * atoms.get_velocities()[mine, 2]).sum())
        return momentum_z > 0.0

    def _fly_radical(self):
        """NVE until the radical reaches the surface (see _radical_arrived), at most
        config.max_radical_flight_time. No trajectory frames are written."""
        if self._radical_arrived():
            print("Radical starts within reach of the surface: no flight needed")
            return
        cfg = self.config
        max_time = float(cfg.max_radical_flight_time)
        self.md.run_nve(int(max_time / cfg.timestep), phase_name="radical_flight",
                        stop_condition=self._radical_arrived, stop_check_fs=10.0)
        flight = float(getattr(self.md, "last_nve_time", max_time))
        if self._radical_arrived():
            print(f"Radical flight: {flight:.0f} fs to reach the surface")
        else:
            print(f"WARNING: the radical did not reach the surface within {max_time:.0f} fs "
                  "(max_radical_flight_time); the impact goes on from here")

    def _log_arrival(self, impact_number):
        """One line per completed impact in simulation_output/arrivals.txt: the impact
        number, ion or radical, the species and its energy (eV). With radicals on, the
        ion lines give the ion fluence."""
        spec = getattr(self.system, "last_spec", None)
        if spec is None:
            return
        path = os.path.join(self.output_dir, "arrivals.txt")
        new_file = not os.path.exists(path)
        with open(path, "a") as f:
            if new_file:
                f.write("# impact kind species energy_eV\n")
            f.write(f"{impact_number:04d} {spec.kind} {spec.projectile.name} {spec.energy_eV:.4f}\n")

    def _sync_md(self):
        """Hand the system's current atoms and fixed atoms to the MD engine."""
        self.md.atoms = self.system.atoms
        self.md.fixed_indices = self.system.fixed_indices
        self.md.atoms.calc = self.md.calculator
        self.md.setup_constraints()

    def _addfix_allowed(self):
        """False when one more block would take the system past config.addfix_max_atoms."""
        cap = int(getattr(self.config, "addfix_max_atoms", 0) or 0)
        if cap <= 0:
            return True
        n_after = len(self.system.atoms) + self.system.addfix_block_atoms()
        if n_after <= cap:
            return True
        print(f"WARNING: addfix skipped: one more block would give {n_after} atoms, above "
              f"addfix_max_atoms = {cap}. The slab is not extended.")
        return False

    def _addfix(self, impact_number, reason):
        """Add a bulk block under the slab (SystemSetup.add_bottom_block) and log it.
        Returns False, and adds nothing, when the atom cap does not allow it."""
        if not self._addfix_allowed():
            return False
        height = self.system.add_bottom_block()
        self._sync_md()
        with open(os.path.join(self.output_dir, "bottom_tracker.txt"), "a") as f:
            f.write(f"{impact_number} {height:.4f} {len(self.system.atoms)} {reason}\n")
        return True

    def _check_light_atoms(self, impact_number):
        """Stop the run (LightAtomThrough) when an H or He atom went through the slab
        bottom and the ions hold light atoms. At normal incidence such an atom can go down
        an open channel of the slab without losing energy, so run.sh deletes the run and
        runs it again without the light atoms (README, Example substrates)."""
        through = self.system.light_atoms_through
        if not through:
            return
        if getattr(self.config, "source_mode", "fixed") == "mixture":
            ions = self.config.mixture_spec
        else:
            ions = self.config.ion_type
        if has_light_atoms(ions):
            comp = " ".join(f"{s}:{c}" for s, c in sorted(through.items()))
            raise LightAtomThrough(f"in impact {impact_number}, {comp} went through the "
                                   "slab bottom")

    def _run_impact_with_addfix(self, impact_num, initial_substrate_atoms):
        """Run one impact; if an atom is driven through the slab bottom, discard the
        impact, add a block under the slab, thermalize, and run the same impact again."""
        if not self.system.addfix_enabled():
            results = self.run_single_impact(impact_num, initial_substrate_atoms)
            self._check_light_atoms(impact_num)
            return results
        traj_file = os.path.join(self.trajectory_dir, f"{impact_num:04d}.xyz")
        for attempt in range(self.config.addfix_max_redo + 1):
            # state before the impact: atoms, fixed atoms, and the source's random stream
            saved_atoms = self.system.atoms.copy()
            saved_fixed = np.array(self.system.fixed_indices, dtype=int)
            saved_rng = copy.deepcopy(self.system.source.rng.bit_generator.state)
            saved_arrivals = self.system.source.arrivals
            results = self.run_single_impact(impact_num, initial_substrate_atoms)
            self._check_light_atoms(impact_num)   # before addfix: more slab will not stop it
            if not self.system.penetrated or attempt == self.config.addfix_max_redo:
                if self.system.penetrated:
                    print("WARNING: an atom still went through the slab bottom after "
                          f"{attempt} block addition(s); continuing with this impact")
                return results
            if not self._addfix_allowed():
                print(f"An atom went through the slab bottom in impact {impact_num}; the impact "
                      "is kept as it is (atoms below the slab are removed)")
                return results
            print(f"\nAn atom went through the slab bottom in impact {impact_num}: "
                  "discarding the impact, adding a block under the slab, and repeating it")
            self.system.atoms = saved_atoms
            self.system.fixed_indices = saved_fixed
            self.system.source.rng.bit_generator.state = saved_rng
            self.system.source.arrivals = saved_arrivals
            self._sync_md()
            self._addfix(impact_num, "atom through the bottom (impact repeated)")
            clusters = self.system.identify_clusters()
            self._cool(clusters, None, f"addfix_{impact_num:04d}")
            if os.path.exists(traj_file):
                os.remove(traj_file)

    def run_full_simulation(self, n_impacts=1, start_from=0):
        """
        Run the complete simulation: equilibration, then the impact and cooling cycles.
        
        Parameters:
        -----------
        n_impacts : int
            Number of impacts to run
        start_from : int
            Impact number to start from (0 for new simulation, >0 for restart)
        """
        print("STARTING IMPACT SIMULATION")
        print("=" * 80)
        
        start_time = time.time()
        
        # Phase 1: Equilibration (skip if restarting)
        if start_from == 0:
            equil_temp = self.run_equilibration()
        else:
            print(f"Skipping equilibration (restarting from impact {start_from})")
            # Get current system info
            info = self.system.get_system_info()
            print(f"Current system: {info['total_atoms']} atoms")
        
        # Store initial substrate atom count
        initial_substrate_atoms = len(self.system.atoms)
        
        # Phase 2: Impact cycles
        total_impacts = start_from + n_impacts
        for impact_num in range(start_from + 1, total_impacts + 1):
            print(f"\n{'='*20} IMPACT CYCLE {impact_num}/{total_impacts} {'='*20}")
            
            # Run impact
            impact_results = self._run_impact_with_addfix(impact_num, initial_substrate_atoms)
            added_indices = impact_results['added_indices']
            
            # Run cooling
            cooling_results = self.run_cooling_phase(impact_num, initial_substrate_atoms)
            self._check_light_atoms(impact_num)
            
            # Print cycle summary
            print(f"\nCycle {impact_num} Summary:")
            print(f"  Temperature: {impact_results['start_temp']:.1f} K -> {cooling_results['final_temp']:.1f} K")
            print(f"  Energy change: {impact_results['energy_change']:.3f} eV")
            print(f"  Atoms: {cooling_results['atoms_after_cooling']}")
            print(f"  Clusters: {cooling_results['n_clusters']}")
            
            self.impact_count += 1
        
        # Finalize simulation
        end_time = time.time()
        total_time = end_time - start_time
        
        print("=" * 80)
        print("SIMULATION COMPLETED")
        print(f"Total simulation time: {total_time:.1f} seconds")
        print(f"Total impacts: {self.impact_count}")
        
        # Save final structure
        final_file = os.path.join(self.data_dir, "final_structure.xyz")
        self._write_snapshot(final_file)
        print(f"Final structure saved to {final_file}")
        
        # Print final system info
        final_info = self.system.get_system_info()
        print("\nFinal System Information:")
        for key, value in final_info.items():
            print(f"  {key}: {value}")
        
        return None