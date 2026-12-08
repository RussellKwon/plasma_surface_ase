"""
MD simulation engine. The potential is any ASE calculator: UMA by default, or another
machine learning interatomic potential (see setup_calculator and calculators.py).
"""
import numpy as np
from ase.md import VelocityVerlet
from ase.md.langevin import Langevin
from ase.md.npt import NPT
from ase import units
from ase.constraints import FixAtoms
from ase.io import write
import os
import time

# D3(BJ) parameters fairchem does not ship (it has PBE and r2SCAN). a2 in bohr.
# RPBE: the D3(BJ) values of simple-dftd3 (parameters.toml, [parameter.rpbe] d3.bj) and of
# torch-dftd's table; the two are identical. No three-body (ATM) term, as in torch-dftd.
EXTRA_D3_BJ_PARAMETERS = {
    "rpbe": {"s6": 1.0, "s8": 0.8318, "a1": 0.182, "a2": 4.0094},
}


class MDEngine:
    """Molecular dynamics simulation engine (any ASE calculator)"""
    
    def __init__(self, config, atoms, fixed_indices):
        self.config = config
        self.atoms = atoms
        self.fixed_indices = fixed_indices
        self.calculator = None
        self.dynamics = None
        self.trajectory_writer = None
        
        # Setup calculator and constraints
        self.setup_calculator()
        self.setup_constraints()
    
    def setup_calculator(self):
        """Build the calculator of this run.

        config.model_family selects the model: "uma" (a fairchem 2 model, default),
        "aqcat25_ev2", or "custom" (any ASE calculator from a file of your own; see
        calculators.py). D3 (use_d3) and the ZBL repulsion for noble-gas ions
        (use_zbl) are then added on top of whichever model was built.
        """
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        family = str(getattr(self.config, "model_family", "uma")).lower()
        use_d3 = getattr(self.config, "use_d3", False)
        if family == "uma":
            calc, use_d3, label = self._uma_calculator(device, use_d3)
        else:
            import calculators
            if family not in calculators.BUILDERS:
                raise ValueError(f"model_family must be 'uma' or one of "
                                 f"{sorted(calculators.BUILDERS)}, got {family!r}")
            calc = calculators.BUILDERS[family](self.config, device)
            label = family

        # D3 dispersion on top of the model
        if use_d3:
            d3_xc = os.environ.get("FAIRCHEM_D3_XC", getattr(self.config, "d3_xc", "rpbe"))
            calc = self._add_d3(calc, device, d3_xc)

        # ZBL for noble-gas ions: the model (with D3 when on) acts on all other atoms,
        # and a noble-gas atom interacts with them through the ZBL repulsion only.
        if getattr(self.config, "use_zbl", False):
            from physics.hybrid_zbl_calculator import HybridZBLCalculator
            calc = HybridZBLCalculator(calc, r_inner=self.config.zbl_r_inner,
                                       r_outer=self.config.zbl_r_outer)
            print(f"  + ZBL repulsion for noble-gas atoms (taper {self.config.zbl_r_inner} to "
                  f"{self.config.zbl_r_outer} A); the model is evaluated without them")

        self.calculator = calc
        self.atoms.calc = self.calculator
        print(f"Calculator ready: {label}")

    def _uma_calculator(self, device, use_d3):
        """Build the FAIRChem (UMA) calculator. Returns (calculator, use_d3, label).

        Two code paths:
          * baseline:   UMA backbone + D3 dispersion (default).
          * checkpoint: load fine-tuned .pt weights onto the backbone,
                         via FAIRCHEM_CHECKPOINT / config.checkpoint_path, or a
                         model_id that is itself a file path.
        Env overrides: FAIRCHEM_MODEL_ID / FAIRCHEM_TASK_NAME / FAIRCHEM_CHECKPOINT /
        FAIRCHEM_D3_XC. Baseline config (use_d3=True,
        checkpoint=None, rpbe/zero) reproduces the old behavior.
        """
        model_id = os.environ.get("FAIRCHEM_MODEL_ID", getattr(self.config, "model_id", "uma-s-1p2p1"))
        task_name = os.environ.get("FAIRCHEM_TASK_NAME", getattr(self.config, "task_name", "oc20"))
        checkpoint = os.environ.get("FAIRCHEM_CHECKPOINT", getattr(self.config, "checkpoint_path", None))
        from fairchem.core import pretrained_mlip, FAIRChemCalculator

        print(f"Setting up FAIRChem calculator (model={model_id}, task={task_name})...")
        # UMA 1.2.1 ships as checkpoints/uma-s-1p2p1.pt in facebook/UMA but is
        # absent from fairchem 2.20.0's registry, so register it as a clone of
        # the uma-s-1p2 entry (same repo/refs) so get_predict_unit resolves it.
        registry = pretrained_mlip._MODEL_CKPTS.checkpoints
        if model_id == "uma-s-1p2p1" and model_id not in registry:
            import copy
            entry = copy.deepcopy(registry["uma-s-1p2"])
            entry.filename = "uma-s-1p2p1.pt"
            registry[model_id] = entry

        # Fine-tuned checkpoint: explicit path, or a model_id that is itself a file.
        ckpt_path = checkpoint if (checkpoint and str(checkpoint).lower() not in ("none", "")) else None
        if ckpt_path is None and os.path.isfile(str(model_id)):
            ckpt_path = model_id

        # Two checkpoint flavors are in play, and they load differently:
        #   * state-dict (.pt holding model_state_dict / bare backbone keys):
        #     the W/S/O LoRA-merged + freeze-sweep checkpoints. Load the
        #     pretrained backbone, then overwrite its weights (_load_finetuned).
        #   * fairchem INFERENCE checkpoint (an MLIPInferenceCheckpoint object,
        #     e.g. a fine-tuning run's step_*/inference_ckpt.pt): this is a
        #     self-contained predict unit, NOT a state dict. torch.load on it
        #     fails under PyTorch>=2.6 weights_only, and load_state_dict would
        #     reject the object anyway. Build the predictor straight from the
        #     file.
        # The state-dict path is tried FIRST so every existing run (the publication
        # W/S/O checkpoints included) keeps byte-identical behavior; the inference
        # branch is only reached when that genuinely cannot load the file.
        predictor = None
        if ckpt_path is not None:
            try:
                predictor = pretrained_mlip.get_predict_unit(model_id)
                self._load_finetuned(predictor, ckpt_path, device)
            except Exception as exc:
                print(f"  State-dict load failed ({type(exc).__name__}: {exc!s:.120}); "
                      f"trying fairchem inference-checkpoint loader")
                from fairchem.core.units.mlip_unit import load_predict_unit
                predictor = load_predict_unit(str(ckpt_path), device=device)
                print(f"  Loaded fairchem inference checkpoint: {ckpt_path}")
        else:
            predictor = pretrained_mlip.get_predict_unit(model_id)

        if ckpt_path is not None:
            # The W/S/O fine-tunes are trained on D3-corrected labels, so D3 must
            # NOT be re-added at simulation time or it is double-counted. That is
            # the default, enforced regardless of how the checkpoint was selected
            # (CLI, FAIRCHEM_CHECKPOINT env, or config/sed).
            #
            # Opt-out for checkpoints trained on DISPERSION-FREE labels (plain RPBE,
            # for example). For those, dropping D3 would be the bug. Set keep_d3_with_checkpoint
            # (config or KEEP_D3_WITH_CHECKPOINT=1) to keep the dispersion term.
            keep_d3 = os.environ.get("KEEP_D3_WITH_CHECKPOINT")
            keep_d3 = (keep_d3 == "1" if keep_d3 is not None
                       else getattr(self.config, "keep_d3_with_checkpoint", False))
            if use_d3 and not keep_d3:
                print("  Fine-tuned checkpoint detected -> disabling D3 "
                      "(dispersion is baked into the fine-tuning data)")
                use_d3 = False
            elif use_d3:
                print("  Fine-tuned checkpoint with keep_d3_with_checkpoint -> "
                      "KEEPING D3 (checkpoint trained on dispersion-free labels)")

        # Fine-tuned checkpoints already force use_d3=False above, so the D3 added in
        # setup_calculator never double-counts there.
        calc = FAIRChemCalculator(predictor, task_name=task_name)
        return calc, use_d3, f"model={model_id}, task={task_name}"

    @staticmethod
    def _load_finetuned(predictor, checkpoint_path, device):
        """Load fine-tuned weights onto predictor's model.

        Robust to the two checkpoint key conventions seen in this project:
          * EMA/DDP-wrapped training checkpoints  -> keys like 'module.backbone...'
            (or 'module.module.backbone...')
          * LoRA-merged checkpoints (e.g. r1_mole) -> bare keys 'backbone...'
        predictor.model is an AveragedModel whose averaged weights live under
        .module and use BARE keys, so we strip ALL leading 'module.' and load into
        the inner model (falling back to predictor.model if there's no wrapper)."""
        import torch
        print(f"Loading fine-tuned checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        is_dict = isinstance(checkpoint, dict)
        state_dict = checkpoint.get('model_state_dict', checkpoint) if is_dict else checkpoint
        cleaned = {}
        for k, v in state_dict.items():
            kk = k
            while kk.startswith("module."):     # strip DDP/EMA wrapper prefix(es)
                kk = kk[len("module."):]
            if kk == "n_averaged":               # AveragedModel counter, not a weight
                continue
            cleaned[kk] = v
        # AveragedModel.module is the averaged model used at inference and expects
        # bare keys; load there. No wrapper -> load into predictor.model directly.
        target = getattr(predictor.model, "module", predictor.model)
        target.load_state_dict(cleaned)
        # Do NOT move the model to `device` here. Since fairchem 2.24 the predict
        # unit keeps the model on the CPU until its first predict(): _lazy_init
        # merges the MOLE experts with the (CPU) first batch and only then calls
        # move_to_device(). Moving the weights early makes that merge fail with
        # "index is on cpu, different from other tensors on cuda:0". The predict
        # unit places the model itself, so this is a no-op change under 2.20.
        predictor.model.eval()
        epoch = checkpoint.get('epoch', '?') if is_dict else '?'
        print(f"  Loaded checkpoint (epoch {epoch})")
    
    def _add_d3(self, calc, device, d3_xc):
        """Wrap `calc` in fairchem's own D3 calculator (DFTD3Calculator, D3(BJ)).

        This is the D3 that ships with fairchem (>= 2.24, nvalchemiops kernel), so no
        separate D3 package is needed. It has Becke-Johnson damping only. fairchem
        carries BJ parameters for PBE and r2SCAN; the ones in EXTRA_D3_BJ_PARAMETERS
        (RPBE, the functional of the UMA oc20 task) are registered here first. Pairs
        and coordination numbers are counted inside config.d3_cutoff_bohr, tapered
        over its outer config.d3_smoothing_fraction.
        """
        from ase.units import Bohr
        d3_xc = d3_xc.lower()
        cutoff_bohr = float(getattr(self.config, "d3_cutoff_bohr", 40.0))
        try:
            from fairchem.core.calculate import dftd3_calculator as fairchem_d3
        except ImportError:
            # No fairchem >= 2.24 in this environment (another model's environment):
            # use torch-dftd when it is installed. Same D3(BJ) parameters, pairs
            # inside the same cutoff, hard cutoff (no taper).
            try:
                from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
            except ImportError as exc:
                raise ImportError(
                    "use_d3 needs fairchem-core >= 2.24 or the torch-dftd package; "
                    "install one, or add the dispersion in your own calculator") from exc
            from ase.calculators.mixing import SumCalculator
            d3_calc = TorchDFTD3Calculator(device=device, xc=d3_xc, damping="bj",
                                           cutoff=cutoff_bohr * Bohr)
            print(f"  + D3(BJ) dispersion ({d3_xc}, torch-dftd) on {device}: "
                  f"cutoff {cutoff_bohr:g} bohr = {cutoff_bohr * Bohr:.2f} A, hard cutoff")
            return SumCalculator([calc, d3_calc])

        if d3_xc not in fairchem_d3._DFTD3_BJ_PARAMETERS:
            if d3_xc not in EXTRA_D3_BJ_PARAMETERS:
                raise ValueError(f"no D3(BJ) parameters for {d3_xc!r}; add them to "
                                 f"EXTRA_D3_BJ_PARAMETERS in md_engine.py")
            fairchem_d3._DFTD3_BJ_PARAMETERS[d3_xc] = fairchem_d3._DFTD3Parameters(
                **EXTRA_D3_BJ_PARAMETERS[d3_xc])
        smoothing = float(getattr(self.config, "d3_smoothing_fraction", 0.1))
        # D3 reference table: a local file, or None to let fairchem download it once
        param_file = os.environ.get("FAIRCHEM_D3_PARAM_FILE",
                                    getattr(self.config, "d3_param_file", None))
        calc = fairchem_d3.DFTD3Calculator(
            calc,
            d3_xc,
            device=device,
            cutoff=cutoff_bohr * Bohr,
            smoothing_fraction=smoothing,
            param_file=param_file,
            auto_download=param_file is None,
        )
        params = calc.damping_parameters
        print(f"  + D3(BJ) dispersion ({d3_xc}, fairchem built-in) on {device}: "
              f"cutoff {cutoff_bohr:g} bohr = {cutoff_bohr * Bohr:.2f} A, smoothing {smoothing:g}, "
              f"s6 {params.s6} s8 {params.s8} a1 {params.a1} a2 {params.a2} bohr")
        return calc

    def setup_constraints(self):
        """Setup constraints for fixed atoms"""
        if len(self.fixed_indices) > 0:
            constraint = FixAtoms(indices=self.fixed_indices)
            self.atoms.set_constraint(constraint)
            print(f"Applied constraints to {len(self.fixed_indices)} fixed atoms")
    
    def run_nve(self, steps, dt=None, trajectory_dir=None, trajectory_file=None, phase_name="nve", save_interval_fs=None, periodic_callback=None, callback_interval_fs=None, step_monitor=None, stop_condition=None, stop_check_fs=10.0):
        """Run NVE dynamics for specified number of steps
        
        Args:
            steps: Number of MD steps to run
            dt: Timestep in fs (defaults to config.timestep)
            trajectory_dir: Directory to save trajectory frames
            phase_name: Name of the simulation phase
            save_interval_fs: Interval for saving trajectory frames in fs
            periodic_callback: Optional callback function to call periodically (e.g., for atom removal)
            callback_interval_fs: Interval for calling periodic_callback in fs
            step_monitor: Optional function called after every step (reads the atoms only)
            stop_condition: Optional function, checked every stop_check_fs; the run ends
                early when it returns True. The time run is kept in self.last_nve_time (fs).
        """
        if dt is None:
            dt = self.config.timestep
        
        if save_interval_fs is None:
            # Select appropriate save interval based on phase
            if "impact" in phase_name.lower():
                save_interval_fs = self.config.trajectory_save_interval_impact_fs
            elif "cooling" in phase_name.lower():
                save_interval_fs = self.config.trajectory_save_interval_cooling_fs
            elif "equilibration" in phase_name.lower():
                save_interval_fs = self.config.trajectory_save_interval_equilibration_fs
            else:
                save_interval_fs = self.config.trajectory_save_interval_equilibration_fs  # default
        
        print(f"Running NVE dynamics for {steps} steps (dt = {dt} fs)")
        
        # Calculate save interval in steps
        save_interval_steps = max(1, int(save_interval_fs / dt))
        print(f"Saving trajectory every {save_interval_steps} steps ({save_interval_fs} fs)")
        
        # Calculate callback interval in steps if callback provided
        callback_interval_steps = None
        if periodic_callback is not None and callback_interval_fs is not None:
            callback_interval_steps = max(1, int(callback_interval_fs / dt))
            print(f"Periodic callback every {callback_interval_steps} steps ({callback_interval_fs} fs)")
        
        # Initialize velocity verlet integrator
        self.dynamics = VelocityVerlet(self.atoms, timestep=dt * units.fs)
        
        # Setup trajectory saving: write all frames to a single concatenated XYZ file
        traj_file = trajectory_file  # Direct file path takes precedence
        if traj_file is None and trajectory_dir:
            traj_file = os.path.join(os.path.dirname(trajectory_dir), f"{phase_name}.xyz")
        if traj_file:
            os.makedirs(os.path.dirname(traj_file), exist_ok=True)
            self.save_trajectory_frame(traj_file, phase_name, 0, append=False)

        # Run for a fixed TIME (steps * dt), with an adaptive time step: when the fastest
        # atom would move more than config.max_displacement_per_step in one step, the
        # step is shortened for as long as that atom is fast (a 200 eV ion moves several
        # tenths of an Angstrom in 0.5 fs). Slow systems keep dt, so nothing changes
        # for them. Callbacks and trajectory frames are placed by elapsed time.
        start_time = time.time()
        max_disp = float(getattr(self.config, "max_displacement_per_step", 0.0) or 0.0)
        dt_floor = float(getattr(self.config, "min_timestep", 0.01))
        total_time = steps * dt
        elapsed, n_steps, dt_smallest = 0.0, 0, dt
        next_save = save_interval_steps * dt
        next_callback = callback_interval_steps * dt if callback_interval_steps else None
        next_stop_check = stop_check_fs if stop_condition is not None else None
        eps = 1e-6

        while elapsed < total_time - eps:
            dt_step = dt
            if max_disp > 0:
                v_max = np.linalg.norm(self.atoms.get_velocities(), axis=1).max() * units.fs  # A/fs
                if v_max * dt > max_disp:
                    dt_step = max(max_disp / v_max, dt_floor)
            dt_step = min(dt_step, total_time - elapsed)
            self.dynamics.dt = dt_step * units.fs
            self.dynamics.run(1)
            elapsed += dt_step
            n_steps += 1
            dt_smallest = min(dt_smallest, dt_step)
            if step_monitor is not None:
                step_monitor()

            # Call periodic callback at specified intervals
            if next_callback is not None and elapsed >= next_callback - eps:
                next_callback += callback_interval_steps * dt
                n_atoms_before = len(self.atoms)
                periodic_callback()
                # If atoms were removed, reinitialize dynamics with updated atoms
                if len(self.atoms) != n_atoms_before:
                    self.dynamics = VelocityVerlet(self.atoms, timestep=dt * units.fs)
                    print(f"  Dynamics reinitialized after atom removal ({n_atoms_before} -> {len(self.atoms)} atoms)")

            # Save trajectory frame at specified intervals
            if traj_file and elapsed >= next_save - eps:
                next_save += save_interval_steps * dt
                self.save_trajectory_frame(traj_file, phase_name, n_steps)

            if next_stop_check is not None and elapsed >= next_stop_check - eps:
                next_stop_check += stop_check_fs
                if stop_condition():
                    break

        end_time = time.time()
        self.last_nve_time = elapsed

        print(f"NVE dynamics completed in {end_time - start_time:.1f} seconds: {elapsed:.1f} fs in "
              f"{n_steps} steps, smallest time step {dt_smallest:.4f} fs")

        return self.get_current_temperature()
    
    def run_berendsen_thermostat(self, target_temp, steps, dt=None, trajectory_dir=None, trajectory_file=None, phase_name="thermostat", save_interval_fs=None):
        """Run Berendsen thermostat to target temperature"""
        if dt is None:
            dt = self.config.timestep
        
        if save_interval_fs is None:
            # Select appropriate save interval based on phase
            if "impact" in phase_name.lower():
                save_interval_fs = self.config.trajectory_save_interval_impact_fs
            elif "cooling" in phase_name.lower():
                save_interval_fs = self.config.trajectory_save_interval_cooling_fs
            elif "equilibration" in phase_name.lower():
                save_interval_fs = self.config.trajectory_save_interval_equilibration_fs
            else:
                save_interval_fs = self.config.trajectory_save_interval_equilibration_fs  # default
        
        print(f"Running Berendsen thermostat to {target_temp} K for {steps} steps")
        
        # Calculate save interval in steps
        save_interval_steps = max(1, int(save_interval_fs / dt))
        print(f"Saving trajectory every {save_interval_steps} steps ({save_interval_fs} fs)")
        
        # Use Langevin dynamics with low friction as approximation to Berendsen
        # friction coefficient in 1/time units
        friction = 1.0 / (self.config.berendsen_tau * units.fs)
        
        self.dynamics = Langevin(
            self.atoms,
            timestep=dt * units.fs,
            temperature_K=target_temp,
            friction=friction
        )
        
        # Setup trajectory saving: write all frames to a single concatenated XYZ file
        traj_file = trajectory_file  # Direct file path takes precedence
        if traj_file is None and trajectory_dir:
            traj_file = os.path.join(os.path.dirname(trajectory_dir), f"{phase_name}.xyz")
        if traj_file:
            os.makedirs(os.path.dirname(traj_file), exist_ok=True)
            self.save_trajectory_frame(traj_file, phase_name, 0, append=False)

        # Run simulation with trajectory saving
        start_time = time.time()

        for step in range(steps):
            self.dynamics.run(1)  # Run one step at a time

            # Save trajectory frame at specified intervals
            if traj_file and (step + 1) % save_interval_steps == 0:
                self.save_trajectory_frame(traj_file, phase_name, step + 1)
        
        end_time = time.time()
        
        final_temp = self.get_current_temperature()
        print(f"Thermostat completed in {end_time - start_time:.1f} seconds")
        print(f"Final temperature: {final_temp:.1f} K")
        
        return final_temp
    
    def run_stratified_berendsen(self, target_temp, steps, dt=None, trajectory_dir=None, trajectory_file=None, phase_name="thermostat", save_interval_fs=None):
        """
        Run stratified Berendsen thermostat (different zones with different temperatures)
        For simplicity, we'll use a single zone here, but this can be extended
        """
        return self.run_berendsen_thermostat(target_temp, steps, dt=dt, trajectory_dir=trajectory_dir, trajectory_file=trajectory_file, phase_name=phase_name, save_interval_fs=save_interval_fs)
    
    def run_cluster_based_berendsen(self, clusters, target_temp, steps, dt=None, trajectory_dir=None, trajectory_file=None, phase_name="cluster_thermostat", save_interval_fs=None, n_trajectory_frames=None):
        """
        Run Berendsen thermostat separately on each cluster and depth layer.
        The groups come from thermostat_groups; each is rescaled independently
        toward target_temp.
        
        Args:
            clusters: Dictionary mapping cluster_id to list of atom indices
            target_temp: Target temperature in Kelvin
            steps: Number of MD steps
            dt: Timestep in fs (defaults to config.timestep)
            trajectory_dir: Directory to save trajectory frames
            phase_name: Name of the simulation phase
            save_interval_fs: Interval for saving trajectory frames in fs
        """
        if dt is None:
            dt = self.config.timestep
        
        if save_interval_fs is None:
            if "cooling" in phase_name.lower():
                save_interval_fs = self.config.trajectory_save_interval_cooling_fs
            else:
                save_interval_fs = self.config.trajectory_save_interval_equilibration_fs
        
        print(f"Running cluster-based Berendsen thermostat to {target_temp} K for {steps} steps")
        print(f"Number of clusters: {len(clusters)}")
        
        # Calculate save interval in steps
        save_interval_steps = max(1, int(save_interval_fs / dt))
        print(f"Saving trajectory every {save_interval_steps} steps ({save_interval_fs} fs)")
        
        # Get friction coefficient for Berendsen thermostat
        tau = self.config.berendsen_tau  # in fs
        
        # Setup trajectory saving
        traj_file = trajectory_file  # Direct path (appends to existing impact file)
        if traj_file is None and trajectory_dir:
            traj_file = os.path.join(os.path.dirname(trajectory_dir), f"{phase_name}.xyz")
            os.makedirs(os.path.dirname(traj_file), exist_ok=True)
            self.save_trajectory_frame(traj_file, phase_name, 0, append=False)
        elif traj_file:
            os.makedirs(os.path.dirname(traj_file), exist_ok=True)

        # Compute save steps for fixed-count mode (cooling appended to impact file)
        save_step_set = None
        if n_trajectory_frames is not None and traj_file:
            save_step_set = set()
            for i in range(1, n_trajectory_frames + 1):
                s = int(steps * i / (n_trajectory_frames + 1))
                save_step_set.add(s)
            print(f"Saving {n_trajectory_frames} cooling frames at steps: {sorted(save_step_set)}")

        # Run simulation step by step, applying thermostat to each cluster
        start_time = time.time()
        
        # Use velocity Verlet for NVE base dynamics
        self.dynamics = VelocityVerlet(self.atoms, timestep=dt * units.fs)
        
        # Thermostat groups: each cluster, split into depth layers (see thermostat_groups)
        groups = self.thermostat_groups(clusters)
        print(f"Thermostat groups (cluster x depth layer): {len(groups)}")
        masses = self.atoms.get_masses()

        # Group temperatures are averaged over the last 100 fs: the temperature of a
        # layer of a few tens of atoms fluctuates too much to judge from one step.
        tail_steps = max(1, min(steps, int(round(100.0 / dt))))
        tail_sum = np.zeros(len(groups))

        for step in range(steps):
            # Propagate one step
            self.dynamics.run(1)

            # Berendsen rescaling, each group toward target_temp on its own
            velocities = self.atoms.get_velocities()
            for g, group in enumerate(groups):
                T_current = self._group_temperature(velocities, masses, group)
                if T_current > 1e-6:  # Avoid division by zero
                    lambda_factor = np.sqrt(1.0 + (dt / tau) * (target_temp / T_current - 1.0))
                    velocities[group] *= lambda_factor
                    T_current *= lambda_factor ** 2
                if step >= steps - tail_steps:
                    tail_sum[g] += T_current

            # Update velocities
            self.atoms.set_velocities(velocities)

            # Save trajectory frame
            if traj_file:
                if save_step_set is not None:
                    if (step + 1) in save_step_set:
                        self.save_trajectory_frame(traj_file, phase_name, step + 1)
                elif (step + 1) % save_interval_steps == 0:
                    self.save_trajectory_frame(traj_file, phase_name, step + 1)

        end_time = time.time()

        final_temp = self.get_current_temperature()
        print(f"Cluster-based thermostat completed in {end_time - start_time:.1f} seconds")
        print(f"Final average temperature: {final_temp:.1f} K")
        
        # Temperature of each group after cooling
        velocities = self.atoms.get_velocities()
        z = self.atoms.get_positions()[:, 2]
        tail_mean = tail_sum / tail_steps
        print(f"Final group temperatures (now, and mean over the last {tail_steps * dt:.0f} fs):")
        for g, group in enumerate(groups):
            T_group = self._group_temperature(velocities, masses, group)
            print(f"  z = {z[group].min():6.2f} to {z[group].max():6.2f} A: "
                  f"{len(group)} atoms, T = {T_group:.1f} K, mean {tail_mean[g]:.1f} K")
        # (atoms, time-averaged temperature) of every group; the controller uses them
        # to decide whether the cooling has to go on.
        self.group_temperatures = [(len(group), float(tail_mean[g])) for g, group in enumerate(groups)]

        return final_temp

    def thermostat_groups(self, clusters):
        """Split the mobile atoms into the groups the cooling thermostat rescales.

        Each connected cluster is cut into horizontal layers of
        config.thermostat_stratum_width, counted from its lowest mobile atom. A layer
        with fewer than config.min_atoms_per_stratum atoms joins the layer below it
        (the lowest one joins the layer above). Fixed atoms are in no group.

        A 3D crystal is one cluster, so the layers are what lets the hot surface
        region cool at its own rate instead of sharing one scaling factor with the
        cold bulk. A 2D layer or a small molecule is thinner than one layer and
        stays one group. With thermostat_stratum_width = 0 every cluster is one group.

        Returns a list of integer index arrays.
        """
        width = float(getattr(self.config, "thermostat_stratum_width", 0.0) or 0.0)
        min_atoms = int(getattr(self.config, "min_atoms_per_stratum", 1))
        fixed = set(int(i) for i in self.fixed_indices)
        z_all = self.atoms.get_positions()[:, 2]
        groups = []
        for members in clusters.values():
            mobile = np.array([i for i in members if i not in fixed], dtype=int)
            if len(mobile) == 0:
                continue
            if width <= 0:
                groups.append(mobile)
                continue
            z = z_all[mobile]
            layer = np.floor((z - z.min()) / width).astype(int)
            strata = [mobile[layer == k] for k in range(layer.max() + 1)]
            strata = [g for g in strata if len(g) > 0]
            merged = []
            for g in strata:                      # bottom to top
                if merged and len(g) < min_atoms:
                    merged[-1] = np.concatenate([merged[-1], g])
                else:
                    merged.append(g)
            if len(merged) > 1 and len(merged[0]) < min_atoms:
                merged[1] = np.concatenate([merged[0], merged[1]])
                merged = merged[1:]
            groups.extend(merged)
        return groups

    @staticmethod
    def _group_temperature(velocities, masses, group):
        """Kinetic temperature (K) of the atoms in `group`: 2 KE / (3 N kB)."""
        ke = 0.5 * np.sum(masses[group, None] * velocities[group] ** 2)
        return 2 * ke / (3 * len(group) * units.kB)

    def get_current_temperature(self):
        """Calculate current temperature of mobile atoms"""
        velocities = self.atoms.get_velocities()
        masses = self.atoms.get_masses()
        
        # Only consider mobile atoms
        mobile_mask = np.ones(len(self.atoms), dtype=bool)
        mobile_mask[self.fixed_indices] = False
        
        mobile_velocities = velocities[mobile_mask]
        mobile_masses = masses[mobile_mask]
        
        if len(mobile_velocities) == 0:
            return 0.0
        
        # Calculate kinetic energy
        kinetic_energy = 0.5 * np.sum(mobile_masses.reshape(-1, 1) * mobile_velocities**2)
        
        # Temperature from equipartition theorem: 3/2 * N * kB * T = KE
        temperature = 2 * kinetic_energy / (3 * len(mobile_velocities) * units.kB)
        
        return temperature
    
    def get_system_energy(self):
        """Get total system energy"""
        potential_energy = self.atoms.get_potential_energy()
        kinetic_energy = self.atoms.get_kinetic_energy()
        total_energy = potential_energy + kinetic_energy
        
        return {
            'potential': potential_energy,
            'kinetic': kinetic_energy,
            'total': total_energy
        }
    
    def save_trajectory_frame(self, trajectory_file, phase_name, step, append=True):
        """Append current frame to a concatenated trajectory XYZ file.

        Args:
            trajectory_file: Path to the trajectory file (all frames in one file)
            phase_name: Name of the simulation phase (unused, kept for compatibility)
            step: Current step number (unused, kept for logging)
            append: If False, create a fresh file; if True, append to existing
        """
        mode = 'a' if append else 'w'

        # Get wrapped positions for writing
        atoms_to_write = self.atoms.copy()
        atoms_to_write.wrap(pbc=[True, True, False])
        positions = atoms_to_write.get_positions()
        velocities = self.atoms.get_velocities()
        symbols = atoms_to_write.get_chemical_symbols()
        cell = atoms_to_write.get_cell()
        # Constraint identity: harvested trajectory frames must
        # carry the true fixed set so the DFT free/fixed mask never has to be
        # re-derived from geometry (a surviving penetrator at global z-min
        # would otherwise hijack it).
        fixed_set = set(int(i) for i in self.fixed_indices)
        fixed_flags = [1 if i in fixed_set else 0 for i in range(len(self.atoms))]

        with open(trajectory_file, mode) as f:
            f.write(f"{len(atoms_to_write)}\n")

            if cell is not None and cell.any():
                lattice_str = " ".join([f"{x:.6f}" for x in cell.flatten()])
                pbc_flags = " ".join("T" if flag else "F" for flag in atoms_to_write.get_pbc())
                f.write(
                    f'Lattice="{lattice_str}" Properties=species:S:1:pos:R:3:vel:R:3:fixed_flag:I:1 pbc="{pbc_flags}"\n'
                )
            else:
                pbc_flags = " ".join("T" if flag else "F" for flag in atoms_to_write.get_pbc())
                f.write(f'Properties=species:S:1:pos:R:3:vel:R:3:fixed_flag:I:1 pbc="{pbc_flags}"\n')

            for symbol, pos, vel, flg in zip(symbols, positions, velocities, fixed_flags):
                f.write(f"{symbol:2s} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f} {vel[0]:12.6f} {vel[1]:12.6f} {vel[2]:12.6f} {flg:d}\n")
    
    def save_snapshot_with_energy(self, filepath, extra_flag=None):
        """Save snapshot with velocities and per-atom kinetic energies (for data_files/after_cooling_*.xyz).
        extra_flag=(name, per-atom ints) appends one integer column (optional;
        not used by this package's controller)."""
        # Get velocities and calculate per-atom kinetic energies
        velocities = self.atoms.get_velocities()
        masses = self.atoms.get_masses()
        per_atom_kinetic = 0.5 * masses * np.sum(velocities**2, axis=1)
        # Persist the constraint set: a restart re-fixes
        # exactly these atoms by identity instead of re-deriving them from
        # geometry (immune to runaway/unwrapped coordinates).
        fixed_set = set(int(i) for i in self.fixed_indices)
        fixed_flags = [1 if i in fixed_set else 0 for i in range(len(self.atoms))]
        props = "species:S:1:pos:R:3:vel:R:3:KE:R:1:fixed_flag:I:1"
        if extra_flag is not None:
            props += f":{extra_flag[0]}:I:1"
            extra = [int(v) for v in extra_flag[1]]
        
        # Get wrapped positions for writing
        atoms_to_write = self.atoms.copy()
        atoms_to_write.wrap(pbc=[True, True, False])
        positions = atoms_to_write.get_positions()
        symbols = atoms_to_write.get_chemical_symbols()
        cell = atoms_to_write.get_cell()
        
        # Write extended XYZ format with velocities and kinetic energies. The file is
        # written under a temporary name in the same directory and renamed when it is
        # complete and on disk, so a run killed while writing never leaves a truncated
        # after_cooling_NNNN.xyz for the restart to pick up.
        tmp_path = f"{filepath}.tmp"
        with open(tmp_path, 'w') as f:
            # Write number of atoms
            f.write(f"{len(atoms_to_write)}\n")
            
            # Write comment line with simulation box (OVITO format)
            if cell is not None and cell.any():
                lattice_str = " ".join([f"{x:.6f}" for x in cell.flatten()])
                pbc_flags = " ".join("T" if flag else "F" for flag in atoms_to_write.get_pbc())
                f.write(
                    f'Lattice="{lattice_str}" Properties={props} pbc="{pbc_flags}"\n'
                )
            else:
                pbc_flags = " ".join("T" if flag else "F" for flag in atoms_to_write.get_pbc())
                f.write(f'Properties={props} pbc="{pbc_flags}"\n')
            
            # Write atomic coordinates with velocities and per-atom kinetic energy
            for i, (symbol, pos, vel, ke, flg) in enumerate(zip(symbols, positions, velocities, per_atom_kinetic, fixed_flags)):
                tail = f" {extra[i]:d}" if extra_flag is not None else ""
                f.write(f"{symbol:2s} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f} {vel[0]:12.6f} {vel[1]:12.6f} {vel[2]:12.6f} {ke:12.6f} {flg:d}{tail}\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, filepath)
    
    def cleanup(self):
        """Clean up dynamics objects"""
        self.dynamics = None
        if self.trajectory_writer:
            self.trajectory_writer.close()
            self.trajectory_writer = None