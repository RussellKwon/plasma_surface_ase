"""
Configuration settings for plasma-surface impact MD
"""
import importlib
import importlib.util
import numpy as np

# Lazy import ASE units to keep configuration usable outside the MD runtime
try:
    _ase_units = importlib.util.find_spec("ase.units")
except ModuleNotFoundError:  # pragma: no cover
    _ase_units = None

if _ase_units is not None:  # pragma: no branch
    units = importlib.import_module("ase.units")
    ASE_FS = units.fs
else:  # pragma: no cover
    units = None
    ASE_FS = 0.098  # Fallback conversion factor (fs in ASE time units)


class SimulationConfig:
    """Configuration parameters for the impact simulation"""

    def __init__(self):
        # Temperature settings.
        # substrate_temperature is the canonical slab setpoint (equilibration +
        # Berendsen cooling). initial_temp / target_temp are kept as internal
        # aliases so the existing MD code is untouched.
        self.substrate_temperature = 300.0  # K
        self.initial_temp = self.substrate_temperature  # K
        self.target_temp = self.substrate_temperature   # K
        
        # Impact parameters
        self.impact_energy = 5.0      # eV
        # Ion incidence angle, measured from the surface normal (degrees):
        #   "fixed"    -> every ion at impact_angle (0 = normal incidence)
        #   "gaussian" -> normal distribution, mean impact_angle, standard deviation impact_angle_spread
        #   "uniform"  -> uniform between impact_angle - impact_angle_spread and impact_angle + impact_angle_spread
        #   "cosine"   -> cosine law (isotropic flux); impact_angle is not used
        self.impact_angle_distribution = "fixed"
        self.impact_angle = 0.0       # degrees
        self.impact_angle_spread = 0.0  # degrees
        self.impact_azimuth = None    # ion azimuth, degrees from the x axis; None = random for each impact
        self.impact_duration = 1000.0  # fs (1 ps)
        self.z_offset = 5.0            # Angstrom above highest atom
        self.n_impacts = 5000          # Number of oxygen impacts
        
        # Thermalization parameters
        self.thermostat_time = 500.0  # fs
        self.berendsen_tau = 100.0    # fs

        # Cooling thermostat groups. The system is split into connected clusters, and
        # each cluster into horizontal layers of this thickness; every layer is rescaled
        # toward the substrate temperature on its own (Berendsen). In a 3D crystal the
        # whole slab is one cluster, so without the layers a hot surface and a cold
        # bulk would get the same scaling factor. 0 = one group per cluster.
        self.thermostat_stratum_width = 3.0  # Angstrom
        self.min_atoms_per_stratum = 4       # thinner layers join the layer below

        # Timestep
        self.timestep = 0.5  # fs
        # Adaptive time step in the NVE (impact) phase: when the fastest atom would move
        # more than this in one step, the step is shortened until it slows down, and the
        # NVE phase still covers the same time. 0 = always use timestep.
        self.max_displacement_per_step = 0.05  # Angstrom
        self.min_timestep = 0.01               # fs, lower limit of the adaptive step
        
        # Fixed region (bottom layer)
        self.fix_bottom_thickness = 2.0  # Angstrom
        
        # Output settings - trajectory saving intervals for different phases
        self.trajectory_save_interval_equilibration_fs = 250.0  # Save every 250 fs during equilibration
        self.trajectory_save_interval_impact_fs = 10.0          # Save every 10 fs during impacts
        self.trajectory_save_interval_cooling_fs = 250.0        # Save every 250 fs during cooling

        # Cluster removal settings
        self.cluster_cutoff = 3.5           # Angstrom cutoff for cluster detection (accounts for bond oscillations).
                                            # Too small a value over-fragments a hot, swollen, porous surface: a
                                            # still-bonded region with >cutoff internal gaps shears off the slab in
                                            # the connectivity graph and is falsely removed. Hot 3D-oxide etch runs
                                            # use 4.0 (see docs; calibrated so the swollen top re-merges with the slab).
        self.cluster_removal_margin = 3.0   # Angstrom margin above z_surface_initial — COM must exceed z_surface + margin to be removable
        self.max_removable_W = 1            # Max W atoms in a REMOVABLE cluster (nW_protect mode). Clusters with
                                            # n_W > this are protected as (swollen) substrate. Real volatile etch
                                            # products are mono-/di-nuclear in W (WO2Cl2, WOCl4, W2OxCly); larger
                                            # W-bearing clusters are condensed chunks the connectivity graph split
                                            # off, not gas-phase molecules. WS2-slab default = 1; 3D-oxide etch = 2.
        self.periodic_removal_interval = 500.0  # fs - check for detached clusters during impact phase
        # Escaped/reflected-atom height backstop. UMA forces 3D PBC, so the open
        # (vacuum) z-boundary is emulated with a large z-cell. An atom that climbs
        # more than this many Angstrom above the substrate has physically left the
        # surface; remove it by true (unwrapped) height so it cannot accumulate,
        # be miscounted as chemisorbed, or balloon the cell on restart. Set well
        # above any real adsorbate/oxide thickness and below the vacuum gap.
        # 60 A: must fire BEFORE the box top (top vacuum is 80 A) or ballistic
        # desorbates exit the cell between 500 fs checks and are never removed.
        self.escape_height_above_surface = 60.0  # Angstrom above z_surface_initial

        # Penetration definition: with the slab bottom at
        # z = 0, any non-fixed atom with stored z < -this is an atom that
        # went THROUGH the slab / periodic face (physically it would re-enter
        # from the top = artificial transport). Removed at every removal
        # checkpoint (500 fs callback, pre-cooling, post-cooling).
        self.below_slab_margin = 2.0             # Angstrom below fixed-layer bottom

        # Anchor guard: a restart whose bottom-layer selection
        # finds fewer fixed atoms than this is corrupt — die loudly instead
        # of running with an unanchored slab.
        self.min_fixed_atoms = 10


        # Cluster-removal protection mode:
        #   "nW_protect"          -> protect every cluster with n_W >= 2 as "slab";
        #                            only n_W <= 1 fragments (WOxCly / bare scatter)
        #                            can be removed (default; tuned for the WS2 slab).
        #   "main_cluster_protect"-> protect ONLY the main substrate cluster (the one
        #                            anchored by the fixed bottom atoms); ANY other
        #                            departing fragment is removable, including W-bearing
        #                            WOxCly etch products and multi-W ejecta (3D WO3).
        #   "any_W_protect"       -> protect EVERY cluster containing W (n_W >= 1);
        #                            only small W-free scatter products that have
        #                            departed are removable. For pure-metal (W slab)
        #                            and inert-Ar substrates (radical / Ar pipelines).
        #   "general"             -> works for any material (default). The substrate is
        #                            the cluster holding the fixed atoms plus every cluster
        #                            with more than max_removable_atoms atoms stacked on it
        #                            within substrate_stack_gap (a 3D crystal is one
        #                            cluster; each layer of a layered material is one).
        #                            Every other cluster is a product and is removable.
        #                            The surface reference is the highest substrate atom.
        # The three W modes above are kept to reproduce our WS2 and WO3 runs; their
        # surface reference is the highest substrate W atom.
        self.removal_mode = "general"
        # "general" mode: largest cluster (atoms) that can be removed as a product.
        # Must be smaller than one layer of a layered substrate in the chosen cell.
        self.max_removable_atoms = 20
        # "general" mode: a large cluster without fixed atoms is substrate only if its
        # lowest atom is within this height of the substrate below it.
        self.substrate_stack_gap = 7.0  # Angstrom

        # Cell padding to satisfy UMA periodic boundary requirements
        self.lateral_padding = 0.0             # Extra Angstroms added to X/Y cell lengths (total)
        self.vacuum_padding_z_top = 80.0       # Vacuum above the substrate (Angstrom)
        # Slab bottom stays ON the z=0 face. Atoms that cross the face are PENETRATORS (stored z <
        # -below_slab_margin) and are REMOVED at every removal checkpoint;
        # a stored-z phantom left by a dying link is repaired by the restart
        # 3-D wrap in load_initial_structure instead of ballooning the cell.
        self.vacuum_padding_z_bottom = 0.0     # Vacuum (buffer) below the substrate (Angstrom)

        # Initial structure
        self.initial_structure_path = "initial_configuration/WS2_6x6x3.xyz"
        
        # FAIRChem calculator configuration
        # Default: pretrained UMA-S 1.2.1 ("uma-s-1p2p1").
        # Other pretrained models: "uma-s-1p1", "uma-s-1p2" (Mar 2026
        # release — faster, broader coverage; requires fairchem-core >= 2.20.0),
        # "uma-m-1p1", "eSEN-30M-OAM", etc.
        # Task types: "omat" (materials), "oc20" (catalysis)
        self.model_id = "uma-s-1p2p1"   # Model ID (can override with FAIRCHEM_MODEL_ID env var)
        self.task_name = "oc20"         # Task: 'omat' for materials, 'oc20' for catalysis

        # Random seed
        self.random_seed = 42
        
        # Oxygen atom properties
        self.ion_type = "O"  # Default to atomic oxygen
        self.oxygen_mass = 15.999  # amu (Atomic mass)
        self.ion_mass = 15.999     # amu (Mass of the incoming ion; set from the
                                   #      projectile registry in main.py)

        # Incoming-projectile source (physics/sources.py):
        #   "fixed"       -> ion_type at impact_energy, normal incidence (ions only).
        #   "thermal"     -> ion_type as a thermal radical: energy kT * Gamma(2) at
        #                    source_temperature (mean 2 kT), cosine-law angle.
        #   "mixture"     -> ion species drawn per impact from mixture_spec, at
        #                    impact_energy, normal incidence.
        #   "ion_radical" -> one "mixture" ion, then radicals_per_ion thermal radicals,
        #                    repeated (ion : radical flux ratio 1 : radicals_per_ion).
        self.source_mode = "fixed"
        # Ion species for "mixture" and "ion_radical": comma-separated "species:weight"
        # pairs, weights normalized to probabilities. One species: "Cl:1".
        # A Cl2 plasma arriving as Cl+ 0.6 and Cl2+ 0.4: "Cl:3,Cl2:2".
        self.mixture_spec = ""
        self.source_temperature = 300.0  # K, gas temperature of the radicals
        # Radicals between two ions in "ion_radical", with their own NVE window and
        # insertion height (the ions keep impact_duration and z_offset). A thermal
        # radical is slow, so it gets a longer window and starts closer to the surface.
        self.radicals_per_ion = 10
        self.radical_species = "Cl"
        # Radical incidence angle: "cosine" (thermal gas, default), or "fixed", "gaussian",
        # "uniform" with radical_angle and radical_angle_spread, as for the ions.
        self.radical_angle_distribution = "cosine"
        self.radical_angle = 0.0         # degrees
        self.radical_angle_spread = 0.0  # degrees
        self.radical_impact_duration = 2000.0  # fs
        self.radical_z_offset = 3.0            # Angstrom above the highest atom
        # Impacts already done when a run is restarted; main.py sets it, and the source
        # skips that many draws so the impact sequence (and the ion/radical pattern)
        # continues instead of starting over.
        self.impacts_done_before_start = 0
        # After cooling, also remove detached clusters above the removal height that are
        # no longer moving up (a radical that bounced, did not bond, and was cooled).
        # Switch on for runs with thermal radicals.
        self.post_cooling_floating_removal = False

        # Calculator factory (see md_engine.setup_calculator):
        self.use_d3 = True           # add D3 dispersion (baseline)
        # D3 is fairchem's built-in DFTD3Calculator (fairchem >= 2.24): Becke-Johnson
        # damping, pairs and coordination numbers inside d3_cutoff_bohr.
        self.d3_xc = "rpbe"          # D3 functional: "rpbe", "pbe" or "r2scan"
        self.d3_cutoff_bohr = 40.0   # bohr (21.2 Angstrom)
        self.d3_smoothing_fraction = 0.1   # taper over the outer 10 % of the cutoff (0 = hard)
        self.d3_param_file = None    # D3 reference table (dftd3_parameters.pt); None = fairchem downloads it
        self.checkpoint_path = None  # fine-tuned .pt onto model_id; None -> pretrained
        # Loading a checkpoint switches D3 off by default (a model fine-tuned on
        # D3-corrected labels already contains dispersion, so adding D3 again would
        # count it twice). Set True ONLY for a checkpoint trained on dispersion-free
        # labels.
        self.keep_d3_with_checkpoint = False

    def get_impact_velocity(self, *, as_physical_units=False):
        """Return the impact speed based on ion mass.

        Parameters
        ----------
        as_physical_units : bool, optional
            If True, return the velocity in Å/fs for reporting. Otherwise the
            value is returned in ASE internal units (Å per ASE time unit),
            which is what ASE integrators expect.
        """
        # Select mass based on ion type
        current_mass = self.ion_mass
        
        # ASE velocity units are sqrt(eV / amu)
        velocity_internal = np.sqrt(2 * self.impact_energy / current_mass)

        if as_physical_units:
            return velocity_internal * ASE_FS

        return velocity_internal