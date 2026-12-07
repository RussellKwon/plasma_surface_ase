"""
Main simulation controller: equilibration, then impact and cooling cycles
"""
import numpy as np
import os
import time
from collections import Counter
from ase.io import write

class OxygenBombardmentSimulation:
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
        
        # Calculate number of equilibration steps
        # Short equilibration: structure is already vc-relaxed, just need velocities
        equil_time = 50.0  # fs (100 steps at 0.5 fs/step)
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
        """Run a single impact (ion or radical)"""
        print("=" * 60)
        print(f"PHASE 2: IMPACT #{impact_number}")
        print("=" * 60)
        
        # Add incoming ion (O or O2)
        added_indices = self.system.add_incoming_ion()
        print(f"Added incoming ion at indices {added_indices}")
        
        # Update MD engine with new system
        self.md.atoms = self.system.atoms
        # Re-attach calculator to the new atoms object
        self.md.atoms.calc = self.md.calculator
        self.md.setup_constraints()  # Update constraints for new system size
        
        # Get initial energies
        initial_energy = self.md.get_system_energy()
        print(f"Initial total energy: {initial_energy['total']:.3f} eV")
        
        # Calculate impact simulation steps
        # NVE window of this impact: ions and radicals can differ (set in add_incoming_ion)
        impact_duration_fs = self.system.impact_duration_fs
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
            callback_interval_fs=self.config.periodic_removal_interval
        )
        
        # Get final energies
        final_energy = self.md.get_system_energy()
        print(f"Final total energy: {final_energy['total']:.3f} eV")
        print(f"Energy change: {final_energy['total'] - initial_energy['total']:.3f} eV")
        
        # Note: No additional cluster removal needed here since the periodic callback
        # already performed cluster removal at t=1000 fs (end of impact phase)
        # Also no need to save after_impact file - we only save after_cooling files
        
        return {
            'impact_number': impact_number,
            'start_temp': start_temp,
            'final_temp': final_temp,
            'energy_change': final_energy['total'] - initial_energy['total'],
            'atoms_after_impact': len(self.system.atoms),
            'added_indices': added_indices
        }
    
    def run_cooling_phase(self, impact_number, initial_substrate_atoms, oxygen_index=None):
        """Run cooling phase after impact"""
        print(f"\nCOOLING PHASE after impact #{impact_number}")
        print("-" * 40)
        
        # Calculate cooling steps
        cooling_steps = int(self.config.thermostat_time / self.config.timestep)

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
        final_temp = self.md.run_cluster_based_berendsen(
            clusters,
            self.config.target_temp,
            cooling_steps,
            trajectory_file=traj_file,
            phase_name=f"cooling_{impact_number:04d}",
            n_trajectory_frames=9
        )

        # Departing-cluster removal happens during the impact and before cooling.
        # Post-cooling floating removal (runs with thermal radicals): a projectile or
        # fragment that did not bond and lost its upward velocity during cooling no
        # longer passes the moving-up test, so remove it here without that test.
        if getattr(self.config, "post_cooling_floating_removal", False):
            float_info = self.system.remove_clusters_above_surface(require_departing=False)
            if float_info['total_removed'] > 0:
                self.md.atoms = self.system.atoms
                self.md.fixed_indices = self.system.fixed_indices
                self.md.atoms.calc = self.md.calculator
                self.md.setup_constraints()
                print(f"  Post-cooling floating removal: {float_info['total_removed']} atoms")

        # Save cooled structure with per-atom kinetic energies
        cooled_file = os.path.join(self.data_dir, f"after_cooling_{impact_number:04d}.xyz")
        self.md.save_snapshot_with_energy(cooled_file)
        print(f"Saved cooled structure with kinetic energies to {cooled_file}")
        
        return {
            'start_temp': start_temp,
            'final_temp': final_temp,
            'atoms_after_cooling': len(self.system.atoms),
            'n_clusters': len(clusters)
        }
    
    def run_full_simulation(self, n_impacts=1, start_from=0):
        """
        Run the complete oxygen bombardment simulation.
        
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
            impact_results = self.run_single_impact(impact_num, initial_substrate_atoms)
            added_indices = impact_results['added_indices']
            
            # Run cooling
            cooling_results = self.run_cooling_phase(impact_num, initial_substrate_atoms, oxygen_index=None)
            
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