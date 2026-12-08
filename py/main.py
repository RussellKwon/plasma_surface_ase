#!/usr/bin/env python3
"""
Main script for plasma-surface impact MD (cumulative ion and radical impacts on a slab)
"""
import argparse
import sys
import os
import time
from datetime import datetime

from simulation_config import SimulationConfig
from system_setup import SystemSetup
from md_engine import MDEngine
from simulation_controller import ImpactSimulation, LightAtomThrough, LIGHT_ATOM_EXIT_CODE
from physics.projectiles import get_projectile, PROJECTILES


class TeeLogger:
    """Logger that writes to both file and stdout"""
    def __init__(self, log_file, mode='a'):
        self.file = open(log_file, mode, buffering=1)  # Line buffered
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        
    def write(self, message):
        self.stdout.write(message)
        self.file.write(message)
        
    def flush(self):
        self.stdout.flush()
        self.file.flush()
        
    def close(self):
        self.file.close()


def parse_args():
    """Parse command-line arguments for simulation overrides."""
    parser = argparse.ArgumentParser(
        description="Run the plasma-surface impact MD simulation"
    )
    parser.add_argument(
        "--structure",
        help="Path to the initial structure file (defaults to config setting)",
        default=None,
    )
    parser.add_argument(
        "--ion-type",
        help="Incoming species: any element symbol, or a molecule in the "
             f"projectile registry ({', '.join(sorted(PROJECTILES))})",
        default="Ar",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a fine-tuned .pt checkpoint to load onto the backbone "
             "(overrides config.checkpoint_path). Implies no D3 (dispersion is "
             "baked into the fine-tuning data).",
    )
    return parser.parse_args()


def snapshot_is_valid(path):
    """True when an after_cooling_NNNN.xyz file is complete: the atom count of its first
    line matches the number of atom lines, every atom line has the same number of
    columns, and ASE can read it."""
    try:
        with open(path) as f:
            lines = f.read().splitlines()
        n_atoms = int(lines[0])
        if n_atoms <= 0 or len(lines) != n_atoms + 2:
            return False
        n_columns = len(lines[2].split())
        if any(len(line.split()) != n_columns for line in lines[2:]):
            return False
        from ase.io import read
        return len(read(path)) == n_atoms
    except Exception:
        return False


def check_restart_state(config):
    """
    Check if simulation can be restarted from existing data.

    The last completed impact is the highest-numbered after_cooling_NNNN.xyz that is a
    complete file. A damaged file (a run killed while writing, a full disk) is renamed
    to *.damaged and the restart falls back to the snapshot before it.

    Returns:
        tuple: (should_restart, last_impact, restart_structure, z_surface_initial)
    """
    # Output directory is hardcoded in simulation_controller.py as "simulation_output"
    data_dir = "simulation_output/data_files"

    import glob
    import re
    for leftover in glob.glob(os.path.join(data_dir, "after_cooling_*.xyz.tmp")):
        os.remove(leftover)   # an unfinished write of a run that was killed

    # Completed impacts, newest first: after_cooling_NNNN.xyz
    numbered = []
    for path in glob.glob(os.path.join(data_dir, "after_cooling_*.xyz")):
        match = re.fullmatch(r"after_cooling_(\d+)\.xyz", os.path.basename(path))
        if match:
            numbered.append((int(match.group(1)), path))
    numbered.sort(reverse=True)

    last_impact, restart_structure = None, None
    for number, path in numbered:
        if snapshot_is_valid(path):
            last_impact, restart_structure = number, path
            break
        print(f"WARNING: {path} is incomplete or unreadable; renamed to "
              f"{os.path.basename(path)}.damaged and not used for the restart")
        os.replace(path, path + ".damaged")

    # arrivals.txt keeps the impacts up to the restart snapshot only (a line written just
    # before a snapshot that was never completed, or for an impact that is redone, goes)
    arrivals = "simulation_output/arrivals.txt"
    if os.path.exists(arrivals):
        with open(arrivals) as f:
            lines = f.readlines()
        kept = [line for line in lines if line.startswith("#")
                or (line.split() and int(line.split()[0]) <= (last_impact or 0))]
        if len(kept) != len(lines):
            with open(arrivals, "w") as f:
                f.writelines(kept)

    if restart_structure is None:
        # No usable snapshot: start from the beginning (equilibration)
        return False, 0, None, None

    # Calculate z_surface_initial from the equilibrated structure (after_cooling_0000.xyz)
    # when it is there and intact, else from the restart snapshot
    from ase.io import read
    equil_file = os.path.join(data_dir, "after_cooling_0000.xyz")
    reference = equil_file if os.path.exists(equil_file) else restart_structure
    z_surface_initial = read(reference).get_positions()[:, 2].max()

    return True, last_impact, restart_structure, z_surface_initial


def main():
    """Main simulation function"""
    args = parse_args()
    
    # Check for restart first to determine log file mode
    config = SimulationConfig()
    if args.structure:
        config.initial_structure_path = args.structure
        
    # Set ion type and mass from arguments (mass from the projectile registry)
    if args.ion_type:
        config.ion_type = args.ion_type
        config.ion_mass = get_projectile(config.ion_type).total_mass

    # A noble-gas ion without ZBL: the model alone lets it pass through the solid.
    noble = {"He", "Ne", "Ar", "Kr", "Xe", "Rn"}
    species = {config.ion_type} | {part.split(":")[0].strip()
                                   for part in str(config.mixture_spec).split(",") if part.strip()}
    if species & noble and not config.use_zbl:
        print(f"WARNING: noble-gas ion ({', '.join(sorted(species & noble))}) with use_zbl off. "
              "A machine learning interatomic potential has no data for a noble gas inside a solid and "
              "lets it travel far too deep; switch ZBL on (ZBL=on in run.sh).")

    # Fine-tuned model selection: --checkpoint loads an explicit .pt onto the
    # backbone (no D3, baked into training).
    if args.checkpoint:
        config.checkpoint_path = args.checkpoint
        config.use_d3 = False
    
    can_restart, last_impact, restart_structure, z_surface_initial = check_restart_state(config)
    
    # Setup logging to file
    log_file = "simulation.log"
    if can_restart and last_impact > 0:
        # Append mode for restart
        logger = TeeLogger(log_file, mode='a')
        sys.stdout = logger
        sys.stderr = logger
        
        print("\n" + "=" * 80)
        print(f"SIMULATION RESTART - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
    else:
        # Write mode for new simulation
        logger = TeeLogger(log_file, mode='w')
        sys.stdout = logger
        sys.stderr = logger
    
    print("Plasma-Surface Impact MD Simulation")
    print("=" * 50)
    
    if can_restart and last_impact > 0:
        print(f"\n{'='*50}")
        print("RESTART MODE DETECTED")
        print(f"{'='*50}")
        print(f"Found existing simulation data:")
        print(f"  Last completed impact: {last_impact}")
        print(f"  Restart structure: {restart_structure}")
        print(f"  z_surface_initial: {z_surface_initial:.3f} Å (from after_cooling_0000.xyz)")
        print(f"  Remaining impacts: {config.n_impacts - last_impact}")
        
        if last_impact >= config.n_impacts:
            print(f"\n✅ Simulation already complete! ({config.n_impacts} impacts done)")
            return
        
        # Use restart structure instead of initial structure
        config.initial_structure_path = restart_structure
        print(f"\nResuming from impact {last_impact + 1}...")
    else:
        print("\nStarting new simulation...")
        z_surface_initial = None
        last_impact = 0
    
    print("\nConfiguration loaded:")
    print(f"  Target temperature: {config.target_temp} K")
    print(f"  Source: {config.source_mode}")
    if float(getattr(config, "radicals_per_ion", 0) or 0) > 0:
        print(f"  Radicals: {config.radicals_per_ion} per ion ({config.radical_spec}), "
              f"thermal at {config.radical_temperature} K")
    else:
        print("  Radicals: none")
    print(f"  Impact energy: {config.impact_energy} eV")
    print(f"  Impact duration: {config.impact_duration} fs")
    print(f"  Timestep: {config.timestep} fs")
    print(f"  Initial structure: {config.initial_structure_path}")
    
    # Initialize system
    xyz_file = config.initial_structure_path
    if not os.path.exists(xyz_file):
        print(f"Error: Initial structure file not found: {xyz_file}")
        sys.exit(1)
    
    print(f"\nInitializing system from {xyz_file}...")
    # the source skips the impacts already done, so a restart continues the impact
    # sequence instead of starting over
    config.impacts_done_before_start = last_impact
    system = SystemSetup(config)
    system.load_initial_structure(xyz_file)
    
    # Set z_surface_initial if restarting
    if z_surface_initial is not None:
        system.z_surface_initial = z_surface_initial
        print(f"Restored z_surface_initial: {z_surface_initial:.3f} Å")
    
    # Setup fixed region and velocities
    fixed_indices = system.setup_fixed_region()
    # fresh run: Maxwell-Boltzmann velocities; restart: the velocities of the snapshot
    if not (last_impact > 0 and system.restore_velocities()):
        system.initialize_velocities()
    
    # Initialize MD engine
    print("\nInitializing MD engine...")
    md_engine = MDEngine(config, system.atoms, fixed_indices)
    
    # Create simulation controller
    simulation = ImpactSimulation(config, system, md_engine)
    
    # Set the starting impact number if restarting
    if last_impact > 0:
        simulation.current_impact = last_impact
        print(f"Resuming from impact {last_impact + 1} of {config.n_impacts}")
    
    # Run simulation with remaining impacts
    remaining_impacts = config.n_impacts - last_impact
    print(f"\nRunning {remaining_impacts} impact(s)...")
    
    try:
        simulation.run_full_simulation(remaining_impacts, start_from=last_impact)
        print("\nSimulation completed successfully!")

    except LightAtomThrough as e:
        print(f"\nStopping: {e}. An H or He atom can go through the slab without losing")
        print("energy, so run.sh deletes this run and runs it again without the light atoms")
        print("(README, Example substrates).")
        sys.exit(LIGHT_ATOM_EXIT_CODE)

    except Exception as e:
        print(f"\nSimulation failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\nFinal system information:")
    final_info = system.get_system_info()
    for key, value in final_info.items():
        print(f"  {key}: {value}")
    
    # Close logger
    sys.stdout.close()
    sys.stdout = logger.stdout
    sys.stderr = logger.stderr

if __name__ == "__main__":
    main()