# Plasma-surface MD with UMA: sequential ion impacts

Molecular dynamics of plasma ions striking a surface, written in ASE and driven by the
UMA machine-learned interatomic potential ([fairchem](https://github.com/facebookresearch/fairchem)).
The time between two ion arrivals on a nm-sized cell is far longer than MD can reach, so
the arrivals are simulated one at a time. Each impact cycle places one ion above the
surface, runs NVE through the collision, removes fragments that have left the surface,
and cools the slab back to the substrate temperature before the next impact.

The method is not tied to one material or one plasma. The removal and cooling rules use
only geometry (connectivity, height, velocity), not element names, so they apply to a 3D
crystal, an amorphous film or a layered 2D material alike, and the ion can be any element
or one of the molecules in `physics/projectiles.py`. Start from your own relaxed slab
(surface normal along z); the bundled slab builder makes a WS2 slab as an example.

## Workflow

1. **Know the plasma.** Decide which etchant gas you are modelling and which ions it
   breaks into in the plasma. A Cl2 plasma, for example, sends Cl+ and Cl2+ to the
   surface; a BCl3 plasma sends mostly BCl2+.
2. **Log the ions in `py/physics/projectiles.py`.** A single atom of any element needs no
   entry. Each molecular ion gets one entry in `PROJECTILES`: its elements, total mass,
   and geometry (a bond length for a diatomic, coordinates for a larger molecule).
3. **Log the substrate in `py/structures/`.** Put your relaxed slab there as an extended
   XYZ file with its cell, surface normal along z. Relax it with the same model you run
   the MD with. `generate_and_relax.py` in that folder shows how the example WS2 slab is
   built and relaxed.
4. **Set the run in `run.sh`.** `STRUCTURE` points to the slab, `ION` names the ion (or
   the mixture of ions with their relative fluxes), and `ENERGY`, the angle settings,
   `N_IMPACTS` and `SEED` complete the run.
5. **Run it.** The slab is the starting configuration. It is equilibrated at the
   substrate temperature, and then the impact cycle repeats: insert one ion, NVE through
   the collision, remove what has left the surface, cool, save. Each cycle starts from
   the structure the previous one left, so the surface evolves with the dose.
6. **Read the output.** `after_cooling_NNNN.xyz` is the surface after impact NNNN, the
   trajectories hold every impact, and `simulation.log` lists what was removed and when.

## Contents

```
README.md
run.sh                              launcher for one run (example: WS2 6x6x3 + O2 at 15 eV)
py/
  main.py                           entry point; resumes from the last completed impact
  simulation_config.py              all settings (temperatures, energies, time step, removal, model)
  system_setup.py                   load slab, fix bottom layer, initial velocities, add the ion,
                                    identify and remove clusters
  md_engine.py                      calculator (UMA, optional D3), NVE, thermostats, file output
  simulation_controller.py          equilibration -> impact -> cooling loop
  physics/projectiles.py            ion species: any element as an atom, and the molecules
                                    O2, Cl2, BCl, BCl2, BCl3 (add others here)
  physics/sources.py                what arrives at each impact: one ion species, or a mixture
                                    of species, with the incidence-angle distribution
  structures/generate_and_relax.py  example slab: 2H-WS2 from Materials Project mp-224
  structures/WS2_mp-224.json        bulk 2H-WS2 (Materials Project mp-224, CC BY 4.0), read offline
```

## Requirements

Python 3.12 with fairchem-core 2.24 or later (UMA and its built-in D3 calculator, which
needs the nvalchemiops package that fairchem installs), torch, ase 3.28, numpy, and
pymatgen (slab builder only). No separate D3 package is needed.
One GPU per run (CPU works but is slow). The UMA weights come from the gated Hugging Face
repository [facebook/UMA](https://huggingface.co/facebook/UMA): request access and log in
to Hugging Face before the first run.

## Models

- **Model:** pretrained UMA-S 1.2.1 (`model_id = "uma-s-1p2p1"`, `task_name = "oc20"`) plus
  D3(BJ) dispersion from fairchem's own `DFTD3Calculator` (RPBE parameters, pairs and
  coordination numbers inside 40 bohr, tapered over the outer 10 %). fairchem ships BJ
  parameters for PBE and r2SCAN; the RPBE ones are added in `md_engine.py`. The D3
  reference table is downloaded by fairchem at first use; on a machine without network
  access, set `d3_param_file` to a local copy of `dftd3_parameters.pt`.
- The task sets the DFT level the model reproduces (`oc20`: RPBE). If you change
  `task_name`, set `d3_xc` to the matching functional (for example `omat`: `"pbe"`).

## Running

```bash
cd plasma_surface_ase
bash run.sh         # or: sbatch run.sh (submit from this directory)
```

The settings of a run are at the top of `run.sh`:

| Variable | Meaning |
|---|---|
| `ION` | ion species: any element (`Ar`, `Cl`, `F`, ...), a molecule of `physics/projectiles.py`, or a mixture such as `"Cl:3,Cl2:2"` |
| `ENERGY` | kinetic energy of each ion (eV) |
| `ANGLE_DISTRIBUTION`, `ANGLE`, `ANGLE_SPREAD` | incidence angle (see below); default: normal incidence |
| `N_IMPACTS`, `SEED` | number of impacts and random seed |
| `STRUCTURE` | your own relaxed slab, e.g. `py/structures/my_slab.xyz`; empty = build the example WS2 slab |
| `MAX_REMOVABLE_ATOMS` | 0 for a 3D material; set it for a layered slab (see Cluster removal) |

The launcher copies `py/` into the run directory, writes these settings into that copy of
`simulation_config.py`, builds the example slab if no `STRUCTURE` is given, and runs

```bash
python Input_Files/main.py --structure initial_structure.xyz --ion-type O2
```

Running the same command again in the same directory (for example after a wall-time
limit) resumes from the last `after_cooling_NNNN.xyz` until `n_impacts` is reached.

## Ions

- **Fast neutrals:** an ion is simulated as a neutral atom or molecule at the ion energy.
  A real ion is neutralised just before it reaches the surface, and the potential carries
  no charge, so only the kinetic energy matters.
- **Species** (`source_mode` in `simulation_config.py`):

  | `source_mode` | what arrives |
  |---|---|
  | `fixed` (default) | `ion_type`, every impact |
  | `mixture` | a species drawn per impact from `mixture_spec`, e.g. `"Cl:3,Cl2:2"` (Cl 60 %, Cl2 40 %) |

  All ions have the energy `impact_energy`. Another kind of source (an ion energy
  distribution, for example) is a small subclass of `Source` in `physics/sources.py`.
- **Incidence angle:** measured from the surface normal and drawn for each impact
  according to `impact_angle_distribution`. The default is normal incidence.

  | distribution | angle of each impact | typical use |
  |---|---|---|
  | `fixed` (default) | `impact_angle` (0 = normal incidence) | one angle |
  | `gaussian` | normal distribution, mean `impact_angle`, standard deviation `impact_angle_spread` | ion angular distribution of a sheath (mean 0, a few degrees) |
  | `uniform` | uniform within `impact_angle` ± `impact_angle_spread` | angle scan in one run |

  The azimuth is random for each impact, or fixed with `impact_azimuth` (degrees from the
  x axis). The cell is periodic in x and y, so an oblique ion that leaves through one side
  re-enters on the other.

Dose = number of ions / lateral cell area. For the 6x6 WS2 cell (314.5 Å² = 3.145e-14 cm²),
315 impacts give 1.0e16 ions/cm².

## What one run does

1. **Initialization** (`system_setup.py`, `simulation_controller.run_equilibration`)
   - Reads the slab, keeps its lateral cell, puts the slab bottom at z = 0 and adds 80 Å of
     vacuum above it (periodic in all three directions, as UMA requires).
   - Fixes every atom within 2 Å of the slab bottom (72 atoms for WS2 6x6x3: the bottom S
     and W planes).
   - Draws Maxwell-Boltzmann velocities at 300 K (fixed atoms at rest), then equilibrates
     for 50 fs: 12.5 fs NVE, then 37.5 fs with ASE's Langevin thermostat (300 K, friction
     1/100 fs). The result is saved as `after_cooling_0000.xyz`.
2. **Impact** (`system_setup.add_incoming_ion`, `simulation_controller.run_single_impact`)
   - The ion is placed at a uniformly random lateral position, 5 Å (`z_offset`) above the
     highest atom (atoms more than 20 Å above the surface reference are ignored for this).
     Molecules get a random orientation and no rotation or vibration.
   - Every atom of the ion gets the same velocity, of size sqrt(2E/m), with E the impact
     energy of the whole ion and m its total mass: straight down at normal incidence, or
     tilted by the angle drawn for this impact.
   - NVE (velocity Verlet) for 1000 fs (`impact_duration`); clusters are checked for
     removal every 500 fs.
   - Time step: 0.5 fs, shortened automatically while any atom would move more than
     0.05 Å in one step (`max_displacement_per_step`). A 200 eV Ar moves 0.16 Å in 0.5 fs,
     so its first steps run at about 0.16 fs; a 15 eV Cl2 stays at 0.5 fs. The NVE phase
     covers the same time either way.
3. **Thermalization** (`simulation_controller.run_cooling_phase`, `md_engine.run_cluster_based_berendsen`)
   - One more removal check, then the mobile atoms are split into thermostat groups
     (`md_engine.thermostat_groups`): each connected cluster is cut into horizontal layers
     3 Å thick (`thermostat_stratum_width`), and a layer with fewer than 4 atoms joins the
     layer below it. Every group is rescaled separately toward 300 K with a Berendsen
     factor (τ = 100 fs) for 500 fs. Fixed atoms are never thermostatted.
   - Why layers: a 3D crystal is one cluster, so one scaling factor for the whole cluster
     would leave the surface hot and the bulk cold after an impact while only their average
     reaches 300 K. With layers, the hot region near the surface cools at its own rate. A
     2D layer or a small molecule is thinner than one layer and stays one group.
   - The cooled structure is saved as `after_cooling_NNNN.xyz` and starts the next impact.
4. **Cluster identification** (`system_setup.identify_clusters`)
   - Two atoms are connected if they are within `cluster_cutoff` = 3.5 Å (minimum-image
     distance, any cell shape); clusters are the connected components.
5. **Cluster removal** (`system_setup.remove_clusters_above_surface`)
   - The **substrate** is the cluster that holds the fixed bottom atoms. The surface
     reference z_ref is its highest atom at the time of each check, so it follows the
     surface as it is etched or as a film grows.
   - Every other cluster (a sputtered atom, a volatile molecule, an ion that bounced, a
     chunk that has lifted off) is removed when its centre of mass is above z_ref and its
     centre-of-mass velocity points up (v_z > 0). No element names and no size limit
     enter the rule. `cluster_removal_margin` (default 0 Å) raises the height test.
   - **Layered substrates:** in a van der Waals material the gap between two layers can
     be wider than the cutoff, so each upper layer is a cluster of its own and would be
     removed. Set `max_removable_atoms` above the largest product you expect and below
     the number of atoms in one layer of your cell: a larger cluster stacked within
     `substrate_stack_gap` = 7 Å of the substrate below it then counts as substrate.
     `run.sh` sets 20 for the example WS2 slab. Leave it at 0 for a 3D material.
   - Separately, any non-fixed atom more than 60 Å above z_ref (escaped) or more than
     2 Å below the fixed bottom layer (went through the slab) is removed.
   - The removed atoms of every element are reported per check in `simulation.log`.

## Output (in the run directory)

- `simulation.log`
- `simulation_output/data_files/after_cooling_NNNN.xyz`: extended XYZ after each impact
  cycle (0000 = equilibrated slab) with velocities, per-atom kinetic energy (eV) and
  `fixed_flag`.
- `simulation_output/trajectories/NNNN.xyz`: impact NNNN every 10 fs, followed by 9 frames
  of its cooling.
- `simulation_output/trajectories/equilibration_*.xyz` and
  `simulation_output/data_files/final_structure.xyz`.

Velocities are in ASE units (Å per ASE time unit); multiply by `ase.units.fs` (0.0982) to
get Å/fs. Positions are wrapped in x and y only.

## Main settings (`py/simulation_config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `substrate_temperature` | 300 K | equilibration and cooling target |
| `source_mode`, `mixture_spec` | `fixed`, empty | one ion species or a mixture (see Ions) |
| `impact_energy` | 5.0 eV | ion kinetic energy (set per run) |
| `impact_angle_distribution`, `impact_angle`, `impact_angle_spread` | `fixed`, 0°, 0° | ion incidence angle from the normal |
| `impact_azimuth` | random | ion azimuth |
| `impact_duration` | 1000 fs | NVE time per impact |
| `thermostat_time`, `berendsen_tau` | 500 fs, 100 fs | cooling time and Berendsen time constant |
| `timestep` | 0.5 fs | largest time step |
| `max_displacement_per_step`, `min_timestep` | 0.05 Å, 0.01 fs | adaptive time step of the NVE phase (0 Å = fixed step) |
| `z_offset` | 5 Å | ion start height above the highest atom |
| `fix_bottom_thickness` | 2 Å | fixed region at the slab bottom |
| `cluster_cutoff` | 3.5 Å | connectivity cutoff for clusters |
| `cluster_removal_margin` | 0 Å | added to z_ref in the removal height test |
| `periodic_removal_interval` | 500 fs | removal check interval during the impact |
| `escape_height_above_surface`, `below_slab_margin` | 60 Å, 2 Å | height cuts |
| `max_removable_atoms`, `substrate_stack_gap` | 0 (off), 7 Å | layered substrates only (see Cluster removal) |
| `thermostat_stratum_width`, `min_atoms_per_stratum` | 3 Å, 4 | depth layers of the cooling thermostat (0 Å = one group per cluster) |
| `n_impacts` | 5000 | impacts per run |
| `random_seed` | 42 | initial velocities and impact positions |
| `model_id`, `task_name` | `uma-s-1p2p1`, `oc20` | UMA model and task |
| `use_d3`, `d3_xc`, `d3_cutoff_bohr`, `d3_smoothing_fraction` | True, `rpbe`, 40, 0.1 | built-in D3(BJ) |

## Notes

- `generate_and_relax.py` (the WS2 slab builder) relaxes the bulk with the model in
  `model_id`, without D3.
- On a restart nothing is redrawn: the velocities come from the last `after_cooling_NNNN.xyz`,
  and the impact sequence (positions, species, angles) continues where it stopped, so no impact site is repeated. A run in several
  parts draws the same impacts as one uninterrupted run with the same seed.
- The adaptive time step handles the integration of fast ions. It does not fix the
  potential: above about 50 eV a close collision reaches distances where an MLIP has no
  training data, and a short-range repulsion (ZBL) is needed. This package has none yet.
- Only ions are simulated. Neutral radicals, which reach a real surface in far larger
  numbers than ions, are not included.
- Molecular ions enter rigid, without rotation or vibration.
- The incoming ion stays in the system unless the removal rule takes it out. A noble-gas
  ion that comes to rest inside the slab is kept.
- Our published WS2 + O/O2 runs used an earlier version of this code with the same impact
  and cooling steps, torch-dftd D3 (zero damping) in place of the built-in D3(BJ), and a
  removal rule written for W compounds. Trajectories are not identical to the published
  ones.

## Citation

If you use this code, please cite our paper and UMA:

```bibtex
@misc{kwon2026finetuninguniversalmachinelearnedinteratomic,
      title={Fine-Tuning a Universal Machine-Learned Interatomic Potential for Oxygen Plasma Interactions with WS$_2$},
      author={Jaehong Kwon and Andrew S. Rosen and David B. Graves},
      year={2026},
      eprint={2606.21632},
      archivePrefix={arXiv},
      primaryClass={cond-mat.mtrl-sci},
      url={https://arxiv.org/abs/2606.21632},
}

@article{wood2026family,
  title={UMA: A family of universal models for atoms},
  author={Wood, Brandon and Dzamba, Misko and Fu, Xiang and Gao, Meng and Shuaibi, Muhammed and Barroso-Luque, Luis and Abdelmaqsoud, Kareem and Gharakhanyan, Vahe and Kitchin, John and Levine, Daniel and others},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  pages={129391--129427},
  year={2026}
}
```
