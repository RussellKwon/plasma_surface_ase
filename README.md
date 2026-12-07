# Plasma-surface MD with UMA: ion and radical impacts

Molecular dynamics of a plasma acting on a surface, written in ASE and driven by the
UMA machine-learned interatomic potential ([fairchem](https://github.com/facebookresearch/fairchem)).
A plasma sends two kinds of species to a surface: ions, with a set energy at normal
incidence, and neutral radicals, at thermal energy from all directions.
The time between two arrivals on a nm-sized cell is far longer than MD can reach, so the
arrivals are simulated one at a time. Each impact cycle places one projectile above the
surface, runs NVE through the collision, removes fragments that have left the surface,
and cools the slab back to the substrate temperature before the next impact.

The method is not tied to one material. The default removal and cooling rules use only
geometry (connectivity, height, velocity), not element names, so they apply to a 3D
crystal, an amorphous film or a layered 2D material alike. Start from your own relaxed
slab with `--structure` (surface normal along z); the bundled slab builder and the two
example launchers use WS2, the system we developed the code on.

Two kinds of run:

- **Ions only** (`run_ion_only.sh`): every impact is an ion of one species and energy.
- **Ions with radicals in between** (`run_ion_radical.sh`): one ion, then N thermal
  radicals, repeated, which sets the ion : radical flux ratio to 1 : N.

## Contents

```
README.md
run_ion_only.sh                     ions only: WS2 6x6x3 + O2 at 15 eV
run_ion_radical.sh                  ions with radicals in between: WS2 6x6x3, one 15 eV
                                    Cl+ or Cl2+ ion, then 10 Cl radicals at 300 K, repeated
py/
  main.py                           entry point; resumes from the last completed impact
  simulation_config.py              all settings (temperatures, energies, timestep, removal rules, model)
  system_setup.py                   load slab, fix bottom layer, initial velocities, add projectile,
                                    identify and remove clusters
  md_engine.py                      calculator (UMA, optional D3), NVE, thermostats, file output
  simulation_controller.py          equilibration -> impact -> cooling loop
  physics/projectiles.py            projectile species: any element as an atom, and the molecules
                                    O2, Cl2, BCl, BCl2, BCl3 (add others here)
  physics/sources.py                what arrives at each impact: ion (fixed energy and incidence angle),
                                    thermal radical, ion mixture, or ions with radicals in between
  structures/generate_and_relax.py  2H-WS2 slab from Materials Project mp-224, bulk VC-relaxed first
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
bash run_ion_only.sh         # or: sbatch run_ion_only.sh (submit from this directory)
bash run_ion_radical.sh      # or: sbatch run_ion_radical.sh
```

Set `STRUCTURE` at the top of a launcher to your own slab file to run another material;
left empty, the launcher builds the WS2 slab. Each launcher copies `py/` into the run directory, writes the run's energy, seed,
number of impacts, removal mode and (for `run_ion_radical.sh`) the source settings into
that copy of `simulation_config.py`, builds the
slab if `initial_structure.xyz` is missing, and runs

```bash
python Input_Files/main.py --structure initial_structure.xyz --ion-type O2
```

(`--ion-type` is the projectile of the `fixed` and `thermal` sources; with `ion_radical`
the species come from `mixture_spec` and `radical_species`.)

Running the same command again in the same directory (for example after a wall-time
limit) resumes from the last `after_cooling_NNNN.xyz` until `n_impacts` is reached.

## Ions and radicals (`source_mode` in `simulation_config.py`)

| `source_mode` | what arrives | energy | angle |
|---|---|---|---|
| `fixed` (default) | `ion_type` | `impact_energy` | ion angle distribution (default: normal incidence) |
| `thermal` | `ion_type`, as a radical | kT x Gamma(2) at `source_temperature` (mean 2 kT) | radical angle distribution (default: cosine law) |
| `mixture` | ion drawn per impact from `mixture_spec`, e.g. `"Cl:3,Cl2:2"` | `impact_energy` | ion angle distribution |
| `ion_radical` | one `mixture` ion, then `radicals_per_ion` radicals of `radical_species`, repeated | ion as `mixture`, radical as `thermal` | ion and radical angle distributions |

- **Angle distribution:** the incidence angle is measured from the surface normal, and
  you choose how it is drawn with `impact_angle_distribution` (ions) and
  `radical_angle_distribution` (radicals):

  | distribution | angle of each impact | typical use |
  |---|---|---|
  | `fixed` (ion default) | `impact_angle` (0 = normal incidence) | ion beam, one angle |
  | `gaussian` | normal distribution, mean `impact_angle`, standard deviation `impact_angle_spread` | ion angular distribution of a sheath (mean 0, a few degrees) |
  | `uniform` | uniform within `impact_angle` ± `impact_angle_spread` | angle scan in one run |
  | `cosine` (radical default) | cosine law, arccos(sqrt(u)) | isotropic thermal gas |

  Radicals use `radical_angle` and `radical_angle_spread` in the same way. The azimuth is
  random for each impact; for ions it can be fixed with `impact_azimuth` (degrees from
  the x axis). In the launchers: `ANGLE_DISTRIBUTION`, `ANGLE`, `ANGLE_SPREAD` (with the
  prefix `ION_` in `run_ion_radical.sh`) and `RADICAL_ANGLE_DISTRIBUTION`.
- **Ions** are simulated as fast neutrals: a real ion is neutralised just before it reaches
  the surface, and the potential carries no charge, so only the kinetic energy matters.
- **Radicals** take their energy from the flux-weighted Maxwell-Boltzmann distribution
  (the energy distribution of the atoms that strike a wall from a gas at T, mean 2 kT) and
  their direction from the cosine law by default.
- With `ion_radical`, impact k (counted from 1 over the whole run, restarts included) is
  an ion when k - 1 is a multiple of `radicals_per_ion` + 1. With 10 radicals per ion the
  impacts 1, 12, 23, ... are ions. `radicals_per_ion = 0` gives ions only, from a mixture.
- A radical is slow, so it has its own NVE window (`radical_impact_duration`, 2000 fs) and
  starts closer to the surface (`radical_z_offset`, 3 Å): a free 300 K Cl covers 3 Å within
  2 ps about 85 % of the time. A radical that has not bonded by the end of cooling and
  sits above the removal height is deleted when `post_cooling_floating_removal` is on
  (`run_ion_radical.sh` switches it on).
- The real ion : radical flux ratio of a plasma is often 1 : 100 or beyond. The ratio here
  is a choice: enough radicals to bring the surface close to its steady coverage between
  two ions, at an affordable cost.

Dose = number of ions / lateral cell area (`n_impacts` counts ions and radicals together). For the 6x6 WS2 cell (314.5 Å² = 3.145e-14 cm²),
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
   - The projectile is placed at a uniformly random lateral position, 5 Å (ion) or 3 Å
     (radical of an `ion_radical` run) above the highest atom (atoms more than 20 Å above the surface reference are ignored for this).
     Molecules get a random orientation and no rotation or vibration.
   - Every atom of an ion gets the same velocity, of size sqrt(2E/m), with E the impact
     energy of the whole projectile and m its total mass: straight down at normal
     incidence, or tilted by the angle drawn for this impact. A radical gets the same speed formula with
     its sampled thermal energy, along its sampled direction.
   - NVE (velocity Verlet) for 1000 fs (ion) or 2000 fs (radical); clusters are checked
     for removal every 500 fs.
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
   - With `post_cooling_floating_removal`, detached clusters above the removal height are
     then removed even if they no longer move up.
   - The cooled structure is saved as `after_cooling_NNNN.xyz` and starts the next impact.
4. **Cluster identification** (`system_setup.identify_clusters`)
   - Two atoms are connected if they are within `cluster_cutoff` = 3.5 Å (minimum-image
     distance, any cell shape); clusters are the connected components.
5. **Cluster removal** (`system_setup.remove_clusters_above_surface`)
   - Default rule, `removal_mode = "general"`, for any material:
     - The **substrate** is the cluster holding the fixed bottom atoms, plus every cluster
       with more than `max_removable_atoms` = 20 atoms stacked on it (its lowest atom within
       `substrate_stack_gap` = 7 Å of the substrate below). A 3D crystal is one cluster. Each
       layer of a layered material is its own cluster (the gap between layers is wider than
       the cutoff); its size and its place on the stack keep it.
     - Every other cluster is a **product** (a sputtered atom, a volatile molecule, a
       projectile that bounced, a large chunk that has lifted off). It is removed when its centre of mass is more than 3 Å
       (`cluster_removal_margin`) above the surface reference z_ref and moving up (v_z > 0).
     - z_ref is the highest substrate atom, recomputed before every impact, so it follows
       the surface as it is etched or as a film grows.
     - Choose `max_removable_atoms` above the largest product you expect and below the
       number of atoms in one layer of a layered substrate in your cell.
   - Separately, any non-fixed atom more than 60 Å above z_ref (escaped) or more than
     2 Å below the fixed bottom layer (went through the slab) is removed.
   - The removed atoms of every element are reported per check in `simulation.log`.
   - Legacy rules for W compounds, kept to reproduce our WS2 and WO3 runs. Here z_ref is
     the highest substrate W atom, and a cluster must also pass the test in this table:

     | `removal_mode` | never removed | removable |
     |---|---|---|
     | `any_W_protect` (our WS2 + O/O2 runs) | every cluster containing W | W-free clusters with fewer than 5 atoms |
     | `nW_protect` | clusters with 2 or more W | clusters with 1 W; W-free clusters with fewer than 5 atoms |
     | `volatile_W_etch` | clusters with 2 or more W; single W without O or Cl | 1 W bonded to O or Cl; W-free clusters with fewer than 5 atoms |
     | `main_cluster_protect` | the cluster holding the fixed atoms | every other cluster |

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
| `source_mode` | `fixed` | what arrives at each impact (see Ions and radicals) |
| `impact_energy` | 5.0 eV | ion kinetic energy (set per run) |
| `impact_angle_distribution`, `impact_angle`, `impact_angle_spread` | `fixed`, 0°, 0° | ion incidence angle from the normal |
| `impact_azimuth` | random | ion azimuth |
| `radical_angle_distribution` | `cosine` | radical incidence angle |
| `impact_duration` | 1000 fs | NVE time per ion impact |
| `mixture_spec` | empty | ion species and weights for `mixture` and `ion_radical` |
| `radical_species`, `radicals_per_ion` | `Cl`, 10 | radical and number of radicals between two ions |
| `source_temperature` | 300 K | gas temperature of the radicals |
| `radical_impact_duration`, `radical_z_offset` | 2000 fs, 3 Å | NVE time and start height per radical |
| `post_cooling_floating_removal` | False | after cooling, remove detached clusters that no longer move up |
| `thermostat_time`, `berendsen_tau` | 500 fs, 100 fs | cooling time and Berendsen time constant |
| `timestep` | 0.5 fs | largest time step |
| `max_displacement_per_step`, `min_timestep` | 0.05 Å, 0.01 fs | adaptive time step of the NVE phase (0 Å = fixed step) |
| `z_offset` | 5 Å | ion start height above the highest atom |
| `fix_bottom_thickness` | 2 Å | fixed region at the slab bottom |
| `cluster_cutoff` | 3.5 Å | connectivity cutoff for clusters |
| `cluster_removal_margin` | 3 Å | removal height above z_ref |
| `periodic_removal_interval` | 500 fs | removal check interval during the impact |
| `escape_height_above_surface`, `below_slab_margin` | 60 Å, 2 Å | height cuts |
| `removal_mode`, `max_removable_atoms` | `general`, 20 | see Cluster removal |
| `thermostat_stratum_width`, `min_atoms_per_stratum` | 3 Å, 4 | depth layers of the cooling thermostat (0 Å = one group per cluster) |
| `n_impacts` | 5000 | impacts per run (ions and radicals together) |
| `random_seed` | 42 | initial velocities and impact positions |
| `model_id`, `task_name` | `uma-s-1p2p1`, `oc20` | UMA model and task |
| `use_d3`, `d3_xc`, `d3_cutoff_bohr`, `d3_smoothing_fraction` | True, `rpbe`, 40, 0.1 | built-in D3(BJ) |

## Notes

- `generate_and_relax.py` (the WS2 slab builder) relaxes the bulk with the model in
  `model_id`, without D3.
- On a restart nothing is redrawn: the velocities come from the last `after_cooling_NNNN.xyz`,
  and the impact sequence (positions, species, energies, angles, and the ion/radical
  pattern) continues where it stopped, so no impact site is repeated. A run in several
  parts draws the same impacts as one uninterrupted run with the same seed.
- The adaptive time step handles the integration of fast ions. It does not fix the
  potential: above about 50 eV a close collision reaches distances where an MLIP has no
  training data, and a short-range repulsion (ZBL) is needed. This package has none yet.
- Projectiles enter rigid, without rotation or vibration.
- Our published WS2 + O/O2 runs used an earlier version of this code with the same impact,
  cooling and removal rules, with torch-dftd D3 (zero damping) in place of the built-in
  D3(BJ) (`any_W_protect`; cooling per cluster, which for WS2 layers is
  what `thermostat_stratum_width = 0` gives). This version adds the escape and below-slab
  cuts, the radical sources, and a different random stream for impact positions, so trajectories are not
  bit-identical to the published ones.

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
