"""
Configuration settings for plasma-surface impact MD (cumulative ion and radical impacts
on a slab)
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
        self.impact_energy = 15.0     # eV
        # Ion incidence angle, measured from the surface normal (degrees); the default is
        # normal incidence (perpendicular to the surface) with no distribution. Radicals do
        # not use these: they arrive from all angles (cosine law, see radical_temperature).
        #   "fixed"    -> every ion at impact_angle (0 = normal incidence)
        #   "gaussian" -> normal distribution, mean impact_angle, standard deviation impact_angle_spread
        #   "uniform"  -> uniform between impact_angle - impact_angle_spread and impact_angle + impact_angle_spread
        self.impact_angle_distribution = "fixed"
        self.impact_angle = 0.0       # degrees
        self.impact_angle_spread = 0.0  # degrees
        self.impact_azimuth = None    # ion azimuth, degrees from the x axis; None = random for each impact
        self.impact_duration = 1000.0  # fs (1 ps)
        self.z_offset = 5.0            # Angstrom above highest atom
        self.n_impacts = 5000          # Number of impacts (arrivals: ions, and radicals if on)
        
        # Equilibration before the first impact (NVE for the first quarter, then a
        # Langevin thermostat at substrate_temperature, friction 1/100 fs)
        self.equilibration_time = 1000.0  # fs

        # Thermalization parameters
        self.thermostat_time = 500.0  # fs
        self.berendsen_tau = 100.0    # fs
        # Longer cooling when needed: an energetic impact leaves the upper layers hot
        # and the slab ringing along z, which 500 fs does not remove. After
        # thermostat_time the cooling goes on in pieces of cooling_extension_time while
        # the slab is still hot, up to max_thermostat_time in total. Still hot means:
        # the mean temperature of the thermostatted atoms is more than
        # cooling_temperature_tolerance above the target, or one layer is (with an
        # allowance for the natural fluctuation of a small group). Temperatures are
        # averaged over the last 100 fs. Tolerance 0 = never extend.
        self.cooling_temperature_tolerance = 30.0  # K
        self.cooling_extension_time = 250.0        # fs
        self.max_thermostat_time = 3000.0          # fs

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
        
        # Fixed region (bottom layer): every atom within this height of the slab bottom.
        # 3 Angstrom holds at least two atomic planes of every example slab; the WS2
        # slab keeps its bottom S and W planes.
        self.fix_bottom_thickness = 3.0  # Angstrom

        # Addfix, for high-energy impacts: an energetic ion can travel deeper than the
        # slab is thick. The slab only needs more material when the ion starts to
        # interact with the fixed atoms: when, during an impact, the ion comes closer
        # than addfix_threshold_height to the fixed layer (height above its highest
        # atom; default 6 Angstrom, the cutoff of the model), a block of bulk material
        # (addfix_structure) is added under the slab after that impact: the old fixed
        # layer becomes mobile and the bottom of the new block is fixed. When an atom
        # is driven below the slab bottom by more than addfix_penetration_margin, the
        # impact is discarded, a block is added, and the same impact is run again.
        # addfix_structure: extended XYZ of one lattice unit of the bulk (the smallest
        # repeating unit along z, with the lateral cell of the slab); its cell height (c
        # along z) is the height of one unit. It is cut so that it continues the slab's
        # own bottom downward. Each addition stacks whole units, never a fraction of
        # one, so the lattice below the slab is a clean repeat: the smallest number of
        # units whose total height reaches addfix_add_height.
        self.use_addfix = False                # switch: False = the slab is never extended
        self.addfix_structure = None
        self.addfix_add_height = 0.0           # Angstrom added under the slab each time, rounded up to
                                               # whole units; 0 = one lattice unit
        self.addfix_max_atoms = 0              # no block is added past this number of atoms; 0 = no limit
        self.addfix_threshold_height = 6.0     # Angstrom above the fixed layer (the range of the model)
        self.addfix_penetration_margin = 1.0   # Angstrom
        self.addfix_max_redo = 10              # block additions and repeats allowed for one impact
        
        # Output settings - trajectory saving intervals for different phases
        self.trajectory_save_interval_equilibration_fs = 250.0  # Save every 250 fs during equilibration
        self.trajectory_save_interval_impact_fs = 10.0          # Save every 10 fs during impacts
        self.trajectory_save_interval_cooling_fs = 250.0        # Save every 250 fs during cooling

        # Cluster removal settings
        self.cluster_cutoff = 3.5           # Angstrom cutoff for cluster detection (accounts for bond oscillations).
                                            # Too small a value over-fragments a hot, swollen, porous surface: a
                                            # still-bonded region with >cutoff internal gaps shears off the slab in
                                            # the connectivity graph and is falsely removed; 4.0 can suit such runs.
        self.cluster_removal_margin = 0.0   # Angstrom: a cluster is removable when its COM is above the highest
                                            # substrate atom by more than this
        self.periodic_removal_interval = 500.0  # fs - check for detached clusters during impact phase
        # Escaped/reflected-atom height backstop. UMA forces 3D PBC, so the open
        # (vacuum) z-boundary is emulated with a large z-cell. An atom that climbs
        # more than this many Angstrom above the substrate has physically left the
        # surface; remove it by true (unwrapped) height so it cannot accumulate,
        # be miscounted as chemisorbed, or balloon the cell on restart. Set well
        # above any real adsorbate or film thickness and below the vacuum gap.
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
        # finds fewer fixed atoms than this is corrupt: die loudly instead
        # of running with an unanchored slab.
        self.min_fixed_atoms = 10


        # Cluster removal, for any material: the substrate is the cluster holding the
        # fixed atoms. Every other cluster is removed once its center of mass is above
        # the highest substrate atom (plus cluster_removal_margin) and moving up.
        #
        # Layered (van der Waals) substrates only. The upper layers are clusters of
        # their own (the gap between layers is wider than cluster_cutoff) and would be
        # removed by the rule above. With max_removable_atoms > 0, a cluster with more
        # atoms than that, stacked within substrate_stack_gap of the substrate below
        # it, also counts as substrate. Choose it above the largest product expected
        # and below the atoms in one layer of the cell. 0 = off (3D materials).
        self.max_removable_atoms = 0

        # Physisorbed-species removal (physrm), on by default. After the cooling of each
        # impact, every species that is not bonded to the surface is removed, whatever its
        # height or velocity: it is physisorbed or floating and would desorb before the
        # next arrival. Bonded means a chain of bonds to the substrate, each shorter than
        # the cutoff of its pair of elements in physics/bonds.py (not cluster_cutoff). A
        # species that is not bonded but buried is kept: a substrate atom within
        # physrm_lateral_radius of it (in x and y) is higher than its center of mass, as
        # for an implanted Ar atom. A cluster holding more than physrm_max_fraction of the
        # mobile atoms is never removed this way: it is a substrate layer, not a product
        # (a layered slab run without max_removable_atoms), and the run says so.
        # False = keep them (the removal rule above alone).
        self.remove_physisorbed = True
        self.physrm_max_fraction = 0.2
        self.physrm_lateral_radius = 3.5  # Angstrom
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
        self.initial_structure_path = "initial_structure.xyz"
        
        # Model. The MD needs an ASE calculator only, so any machine learning interatomic
        # potential (MLIP) with an ASE interface works (md_engine.setup_calculator, calculators.py):
        #   "uma"          a fairchem 2 model: model_id and task_name below
        #   "aqcat25_ev2"  an AQCat25 EquiformerV2 model: checkpoint_path is the model file
        #   "custom"       any other potential: calculator_file is a Python file of your
        #                  own with a function get_calculator(config, device) that returns
        #                  an ASE calculator
        self.model_family = "uma"
        self.calculator_file = None     # "custom" only
        self.ev2_is_spin_off = False    # "aqcat25_ev2" only: the two flags of the FiLM models
        self.ev2_is_low_fi = False

        # FAIRChem calculator configuration ("uma")
        # Default: pretrained UMA-S 1.2.1 ("uma-s-1p2p1").
        # Other pretrained models: "uma-s-1p1", "uma-s-1p2" (Mar 2026
        # release: faster, broader coverage; requires fairchem-core >= 2.20.0),
        # "uma-m-1p1", "eSEN-30M-OAM", etc.
        # Task types: "omat" (materials), "oc20" (catalysis)
        self.model_id = "uma-s-1p2p1"   # Model ID (can override with FAIRCHEM_MODEL_ID env var)
        self.task_name = "oc20"         # Task: 'omat' for materials, 'oc20' for catalysis

        # Random seed
        self.random_seed = 42
        
        # Incoming ion
        self.ion_type = "Ar"       # any element symbol, or a molecule in physics/projectiles.py
        self.ion_mass = 39.948     # amu (set from the projectile in main.py)

        # Incoming-ion source (physics/sources.py):
        #   "fixed"   -> ion_type at impact_energy.
        #   "mixture" -> ion species drawn per impact from mixture_spec, at impact_energy.
        self.source_mode = "fixed"
        # Ion species for "mixture": comma-separated "species:weight" pairs, weights
        # normalized to probabilities. A Cl2 plasma arriving as Cl+ 0.6 and Cl2+ 0.4:
        # "Cl:3,Cl2:2".
        self.mixture_spec = ""
        # Radicals (off by default). With radicals_per_ion > 0, radicals arrive between
        # the ions, radicals_per_ion of them per ion on average, spread evenly (with 10,
        # arrivals 11, 22, 33 ... are the ions). Each arrival, ion or radical, is one
        # impact cycle (1 ps NVE, removal, cooling). radical_spec is the radical
        # breakdown, "species:weight" pairs like mixture_spec ("F:4,CF2:1,CF3:1"). A
        # radical arrives with the velocity of a molecule leaving a Maxwell-Boltzmann
        # gas at radical_temperature (cosine law in angle, mean energy 2 kT).
        self.radicals_per_ion = 0.0
        self.radical_spec = ""
        self.radical_temperature = 300.0  # K
        # A thermal radical moves a few thousandths of an Angstrom per fs (F at 300 K:
        # about 0.004 A/fs), too slowly to reach the surface from z_offset within
        # impact_duration. Each radical therefore first flies (NVE, no trajectory frames)
        # until one of its atoms is within radical_contact_distance of another atom or it
        # turns back, for at most max_radical_flight_time; impact_duration starts there.
        self.radical_contact_distance = 3.0     # Angstrom
        self.max_radical_flight_time = 10000.0  # fs
        # Impacts (arrivals, ions and radicals) already done when a run is restarted;
        # main.py sets it, and the source skips that many draws so the sequence
        # continues instead of starting over.
        self.impacts_done_before_start = 0

        # Calculator factory (see md_engine.setup_calculator):
        self.use_d3 = False          # add D3 dispersion on top of the model (off by default)
        # D3 is fairchem's built-in DFTD3Calculator (fairchem >= 2.24): Becke-Johnson
        # damping, pairs and coordination numbers inside d3_cutoff_bohr.
        self.d3_xc = "rpbe"          # D3 functional: "rpbe", "pbe" or "r2scan"
        self.d3_cutoff_bohr = 40.0   # bohr (21.2 Angstrom)
        self.d3_smoothing_fraction = 0.1   # taper over the outer 10 % of the cutoff (0 = hard)
        self.d3_param_file = None    # D3 reference table (dftd3_parameters.pt); None = fairchem downloads it
        # ZBL for noble-gas ions (He, Ne, Ar, Kr, Xe): they interact with all other atoms
        # through the ZBL screened-Coulomb repulsion only, and the model is evaluated
        # without them. The model has no data for a noble gas inside a solid, so
        # without this an energetic noble-gas ion travels far too deep. No effect when
        # the system holds no noble gas.
        self.use_zbl = False        # off by default
        self.zbl_r_inner = 5.0       # Angstrom, start of the cosine taper
        self.zbl_r_outer = 6.0       # Angstrom, end of the taper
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