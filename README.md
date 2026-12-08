# Plasma-surface MD with machine learning interatomic potentials

Molecular dynamics of cumulative impacts of plasma ions and radicals on a surface,
written in ASE and driven by a machine learning interatomic potential (MLIP): UMA
([fairchem](https://github.com/facebookresearch/fairchem)) by default, or any other
potential with an ASE calculator (see Models). (As noted below, the "ions" are treated
as fast neutrals.) The time between two "ion" arrivals on a nm-sized cell is far longer
than MD can reach, so the arrivals are simulated one at a time. Note that in a realistic
plasma, there are also free radicals impacting the surface. There are typically tens to
thousands of radical impacts per ion impact. However, every impact is independent of the
others. Each impact cycle places one ion or radical above the surface, runs NVE through
the collision, removes fragments that have left the surface, and cools the slab back to
the substrate temperature before the next impact. Radicals are off by default (see
Radicals).

The plasma dramatically changes the surface, and so we have to simulate enough ion
impacts to represent this change. This usually requires an ion fluence of about 1e16
ions/cm^2.

The method is not tied to one material or one plasma. The removal and cooling rules use
only geometry (connectivity, height, velocity), not element names, so they apply to a 3D
crystal, an amorphous film or a layered 2D material alike, and the ion can be any element
or one of the molecules in `physics/projectiles.py`. Start from your own relaxed slab
(surface normal along z); the bundled slab builder makes a WS2 slab as an example.

## Assumptions

Two assumptions about the plasma-surface interaction sit under the whole workflow.

1. **Ions arrive as fast neutrals.** The species that reach the surface from the plasma
   are ions (O+ and O2+ in an oxygen plasma, for example), but charge transfer from the
   ion to the surface is essentially complete by the time the ion is 2 to 3 Å above it.
   The projectile is therefore simulated as a neutral atom or molecule that carries the
   ion's kinetic energy. Radicals are neutral already and arrive with thermal energies.
2. **The reactions are prompt.** The incoming ions have enough kinetic energy to
   overcome activation energy barriers, so the chemistry of an impact is complete within
   the collision time, which is of the order of one or two picoseconds at most. Radicals
   arrive with only thermal energies (about 0.05 eV at 300 K), but they are so reactive
   that many of their reactions, such as F or O bonding to a dangling bond, have little
   or no barrier and are just as prompt. The slow thermal processes between arrivals
   (reactions with a barrier, diffusion and desorption) are not directly simulated, for
   ions or radicals; a stratified Berendsen thermostat, which cools the slab back to the
   substrate temperature, stands in for them.

![Timescales in plasma-surface MD simulations](docs/timescales.svg)

*Timescales in plasma-surface MD, after D. Humbird, PhD thesis (2004). About 1 ps of
activity after each arrival is simulated; a thermostat stands in for the quiet time until
the next arrival.*

The arrivals are this far apart because the simulation cell is small. At an ion flux of
1e16 ions/cm^2/s (1.6 mA/cm^2), one ion lands on a 2 nm x 2 nm cell about every 2.5 ms.
Neutrals reach the surface 50 to 500 times as often as ions (see
[docs/references.md](docs/references.md)), so even radicals arrive 5 to 50 µs apart,
millions of times longer than the picosecond simulated for each arrival. Every arrival,
ion or radical, can therefore be simulated on its own.

Each arrival is one NVE trajectory of 1 ps (`impact_duration`), followed by a stratified
Berendsen thermostat that removes the kinetic energy the impact left in the slab before
the next arrival. A radical, which moves only a few thousandths of an Å per fs, first
flies to the surface, and its 1 ps starts when it gets there. The references for both
assumptions are in the paper under Citation.

## Workflow

1. **Know the plasma.** Decide which etchant gas you are modeling and which ions it
   breaks into in the plasma. A Cl2 plasma, for example, sends Cl+ and Cl2+ to the
   surface; a BCl3 plasma sends mostly BCl2+.
2. **Log the ions in `py/physics/projectiles.py`.** A single atom of any element needs no
   entry. Each molecular ion gets one entry in `PROJECTILES`: its elements, total mass,
   and geometry (a bond length for a diatomic, coordinates for a larger molecule). The
   main molecular ions of the common processing gases are already there (CF3, CF2, CF,
   SF5, NF2, N2, H2, HF, HBr, CH3 and others); see
   [docs/references.md](docs/references.md) for which gas forms which ion.
3. **Log the substrate in `py/structures/`.** Put your relaxed slab there as an extended
   XYZ file with its cell, surface normal along z. For high-energy ions, note the
   height of one lattice unit along z, which addfix needs (see addfix). Relax it with the same model you run
   the MD with. The folder holds example slabs (Si, W, diamond C, quartz SiO2; see
   Example substrates), and `build_examples.py` and `generate_and_relax.py` show how
   they and the WS2 slab are built and relaxed.
4. **Set the run in `run.sh`.** `STRUCTURE` points to the slab, `ION` names the ion (or
   the mixture of ions with their relative fluxes), and `ENERGY`, the angle settings,
   `FLUENCE` (or `N_IMPACTS`) and `SEED` complete the run.
5. **Run it.** The slab is the starting configuration. It is equilibrated at the
   substrate temperature, and then the impact cycle repeats: insert one ion, NVE through
   the collision, remove what has left the surface, cool, save. Each cycle starts from
   the structure the previous one left, so the surface evolves with the dose.
6. **Read the output.** `after_cooling_NNNN.xyz` is the surface after impact NNNN, the
   trajectories hold every impact, and `simulation.log` lists what was removed and when.

## Contents

```
README.md
LICENSE                             MIT license
run.sh                              launcher for one run (example: WS2 6x6x3 + O2 at 15 eV)
py/
  main.py                           entry point; resumes from the last completed impact
  simulation_config.py              all settings (temperatures, energies, time step, removal, model)
  system_setup.py                   load slab, fix bottom layer, initial velocities, add the ion,
                                    identify and remove clusters
  md_engine.py                      calculator (model, optional D3 and ZBL), NVE, thermostats, file output
  simulation_controller.py          equilibration -> impact -> cooling loop
  calculators.py                    potentials other than UMA: AQCat25, or your own ASE calculator
  physics/projectiles.py            ion species: any element as an atom, and the molecular
                                    ions of the common processing gases (add others here)
  physics/bonds.py                  bond cutoff for every pair of elements (physrm)
  physics/hybrid_zbl_calculator.py  ZBL repulsion for noble-gas ions on top of UMA
  physics/sources.py                what arrives at each impact: one ion species, or a mixture
                                    of species, with the incidence-angle distribution, and
                                    the optional thermal radicals between the ions
  structures/build_examples.py      builds the example slabs below
  structures/*.xyz                  example slabs (twelve materials, see Example substrates),
                                    each in a production size and a small size (`*_small.xyz`)
  structures/cut_unit.py            cuts the lattice unit that addfix stacks out of a slab
  structures/generate_and_relax.py  example slab: 2H-WS2 from Materials Project mp-224
  structures/WS2_mp-224.json        bulk 2H-WS2 (Materials Project mp-224, CC BY 4.0), read offline
docs/
  references.md                     gases, ions and substrates in plasma processing, with sources
```

## Requirements

For the default model (UMA): Python 3.12 with fairchem-core 2.24 or later (UMA and its
built-in D3 calculator, which needs the nvalchemiops package that fairchem installs),
torch, ase 3.28, numpy, and pymatgen (WS2 slab builder only). No separate D3 package is
needed. One GPU per run (CPU works but is slow). The UMA weights come from the gated
Hugging Face repository [facebook/UMA](https://huggingface.co/facebook/UMA): request
access and log in to Hugging Face before the first run.

For another potential: the environment of that potential, with ase and numpy. The MD
code itself needs nothing else.

## Models

The MD needs an ASE calculator and nothing more, so it runs with any MLIP that has an
ASE interface. `MODEL` in `run.sh` (`model_family` in the
settings) selects it:

| `MODEL` | Potential | What to set |
|---|---|---|
| `uma` (default) | a fairchem 2 model: UMA, or another pretrained fairchem model | `model_id`, `task_name`; `CHECKPOINT` for fine-tuned weights |
| `aqcat25_ev2` | an AQCat25 EquiformerV2 model (SandboxAQ) | `CHECKPOINT` = the model file (or the environment variable `AQCAT25_CHECKPOINT`); run in the environment of the model card (its patched fairchem-core 1.10). `ev2_is_spin_off` and `ev2_is_low_fi` are the two flags of the FiLM models |
| `custom` | anything else (MACE, ORB, SevenNet, CHGNet, your own model, ...) | `CALCULATOR_FILE` = a Python file with one function, `get_calculator(config, device)`, that returns an ASE calculator |

A `custom` file for MACE, for example, is three lines:

```python
from mace.calculators import mace_mp
def get_calculator(config, device):
    return mace_mp(model=config.model_id, device=device)
```

- D3 (`D3=on`) and the ZBL repulsion for noble-gas ions (`ZBL=on`) are added on top of
  whichever potential is selected. Without fairchem 2.24 in the environment, D3 comes
  from the torch-dftd package instead (same parameters, hard cutoff).
- Leave D3 off when the potential already contains dispersion.
- Relax the slab with the potential you run the MD with: lattice constants differ between
  potentials. The example slabs in `py/structures/` are relaxed with UMA;
  `build_examples.py` rebuilds them with the model in the settings.
- Tested: the `uma` route, the `custom` route (with a file that returns the UMA
  calculator), and the `aqcat25_ev2` route (one 100 eV Ar impact on Si(100), ZBL on,
  D3 off). The MACE lines above are an illustration and were not run.
- Check that your potential conserves energy before trusting impact dynamics. Each
  impact prints the change of the total energy over its NVE phase. With UMA it is a few
  0.01 eV when no atom is removed. The AQCat25 EquiformerV2 models predict forces
  directly, not as the gradient of the energy, and lost 20 to 30 eV per impact in the
  test above. It also ran about 5 times slower than UMA-S on the same slab.

**Default model:** pretrained UMA-S 1.2.1 (`model_id = "uma-s-1p2p1"`, `task_name = "oc20"`).
The task sets the DFT level the model reproduces (`oc20`: RPBE).

- **D3 dispersion is optional and off by default** (`D3=on` in `run.sh`, `use_d3` in the
  settings). It is D3(BJ) from fairchem's own `DFTD3Calculator` (RPBE parameters, pairs
  and coordination numbers inside 40 bohr, tapered over the outer 10 %). fairchem ships
  BJ parameters for PBE and r2SCAN; the RPBE ones are added in `md_engine.py`.
  - Switch it on where dispersion holds the material together, such as the layers of a
    van der Waals material. `run.sh` switches it on for the example WS2 slab.
  - Leave it off for dense 3D solids. With the RPBE parameters the D3 term is very large
    there and shrinks the lattice: bulk Cu goes from 3.68 Å to 3.40 Å and bulk Si from
    5.49 Å to 5.25 Å with this model.
  - Whichever you choose, relax the slab with the same setting you run the MD with.
  - The D3 reference table is downloaded by fairchem at first use; on a machine without
    network access, set `d3_param_file` to a local copy of `dftd3_parameters.pt`.
  - If you change `task_name`, set `d3_xc` to the matching functional (for example
    `omat`: `"pbe"`).

## Example substrates

`py/structures/` holds twelve example slabs. They are the bulk, relaxed with UMA-S 1.2.1 (oc20 task, no D3) and
repeated; the free surface is not relaxed or reconstructed, which the equilibration at
the start of a run takes care of. `build_examples.py` builds them, and one more entry in
its `EXAMPLES` table adds a material.

| `STRUCTURE` | Material | Atoms | Lateral cell (Å) | Thickness (Å) | Relaxed lattice (Å) | Lattice unit (atoms, height) |
|---|---|---|---|---|---|---|
| `py/structures/Si100.xyz` | Si(100), diamond cubic | 288 | 16.47 x 16.47 | 22.0 | a = 5.491 | 72, 5.49 Å |
| `py/structures/W100.xyz` | W(100), bcc | 300 | 15.94 x 15.94 | 19.1 | a = 3.187 | 50, 3.19 Å |
| `py/structures/C100_diamond.xyz` | C(100), diamond | 384 | 14.40 x 14.40 | 10.8 | a = 3.601 | 128, 3.60 Å |
| `py/structures/SiO2_quartz0001.xyz` | SiO2(0001), alpha-quartz | 324 | 15.41 x 17.79 | 17.0 | a = 5.136, c = 5.654 | 108, 5.65 Å |
| `py/structures/Si3N4_beta0001.xyz` | Si3N4(0001), beta | 336 | 15.40 x 13.34 | 17.6 | a = 7.702, c = 2.941 | 56, 2.94 Å |
| `py/structures/SiC100_3C.xyz` | SiC(100), 3C (zincblende) | 384 | 17.57 x 17.57 | 13.2 | a = 4.391 | 128, 4.39 Å |
| `py/structures/Al100.xyz` | Al(100), fcc | 320 | 16.18 x 16.18 | 20.2 | a = 4.045 | 64, 4.05 Å |
| `py/structures/Cu100.xyz` | Cu(100), fcc | 320 | 14.71 x 14.71 | 18.4 | a = 3.677 | 64, 3.68 Å |
| `py/structures/TiN100.xyz` | TiN(100), rocksalt | 384 | 17.10 x 17.10 | 12.8 | a = 4.275 | 128, 4.28 Å |
| `py/structures/GaAs100.xyz` | GaAs(100), zincblende | 288 | 17.44 x 17.44 | 23.2 | a = 5.812 | 72, 5.81 Å |
| `py/structures/InP100.xyz` | InP(100), zincblende | 288 | 18.14 x 18.14 | 24.2 | a = 6.046 | 72, 6.05 Å |
| `py/structures/GaN0001.xyz` | GaN(0001), wurtzite | 360 | 16.38 x 17.02 | 16.0 | a = 3.275, c = 5.322 | 120, 5.32 Å |

Each example also comes in a small size for runs whose frames will be labeled with DFT
(training data):

| `STRUCTURE` | Atoms | Lateral cell (Å) | Thickness (Å) | Lattice unit (atoms, height) |
|---|---|---|---|---|
| `py/structures/Si100_small.xyz` | 96 | 10.98 x 10.98 | 16.5 | 32, 5.49 Å |
| `py/structures/W100_small.xyz` | 128 | 12.75 x 12.75 | 12.7 | 32, 3.19 Å |
| `py/structures/C100_diamond_small.xyz` | 144 | 10.80 x 10.80 | 7.2 | 72, 3.60 Å |
| `py/structures/SiO2_quartz0001_small.xyz` | 144 | 10.27 x 17.79 | 11.3 | 72, 5.65 Å |
| `py/structures/Si3N4_beta0001_small.xyz` | 168 | 15.40 x 13.34 | 8.8 | 56, 2.94 Å |
| `py/structures/SiC100_3C_small.xyz` | 144 | 13.17 x 13.17 | 8.8 | 72, 4.39 Å |
| `py/structures/Al100_small.xyz` | 108 | 12.14 x 12.14 | 12.1 | 36, 4.05 Å |
| `py/structures/Cu100_small.xyz` | 108 | 11.03 x 11.03 | 11.0 | 36, 3.68 Å |
| `py/structures/TiN100_small.xyz` | 144 | 12.83 x 12.83 | 8.6 | 72, 4.28 Å |
| `py/structures/GaAs100_small.xyz` | 96 | 11.62 x 11.62 | 17.4 | 32, 5.81 Å |
| `py/structures/InP100_small.xyz` | 96 | 12.09 x 12.09 | 18.1 | 32, 6.05 Å |
| `py/structures/GaN0001_small.xyz` | 128 | 13.10 x 11.35 | 10.6 | 64, 5.32 Å |

- Use the small slabs for training data and the larger ones for yields: in a cell about
  11 Å wide a collision cascade interacts with its own periodic image.
- At high ion energies, use the larger slabs for training data too. No thermostat acts
  during the 1 ps of an impact, so the ion's energy stays in the mobile atoms. One 70 eV
  Ar ion heated the 72 to 112 mobile atoms of a small slab to 1700 to 4800 K on average
  within 300 fs, and the small Al and Cu slabs lost 6 and 3 atoms. The 256 mobile atoms
  of the larger Al and Cu slabs reached about 1250 K, and each slab lost one atom.
- Light ions (H and He) can go through the whole slab without losing any energy. At
  normal incidence, a 70 eV H ion went straight down an open channel of the larger GaN
  and Si3N4 slabs and kept all of its energy; the MD has no electronic stopping, which
  slows light ions the most. Another seed is unlikely to help, since the channels are
  wide. So, at any ion energy, when an H or He atom goes through the slab bottom and the
  ions hold light atoms, `run.sh` deletes the run and runs it again with the light atoms
  taken out of the ions: H and He ions are dropped, HF becomes F, and CHF2 becomes CF2
  (`without_light_atoms` in `physics/projectiles.py`). The radicals stay as they are. A
  note in place of the deleted run (`light_atoms_removed.txt`) sends a later launch with
  the same settings to the new run. If no ion is left without the light atoms (`ION=H`),
  the run is kept and `run.sh` stops with an error.
- The small slabs are thin. Where one is not thick enough for the ion energy, switch
  addfix on (`ADDFIX=on`): it adds lattice units under the slab as the ions require. In
  tests at 100 eV the small Si and diamond slabs needed it, and the small quartz slab
  needed it at 50 eV.
- To keep a training run small with addfix on, set `MAX_ATOMS` (see addfix).
- The larger slabs are still small on purpose, 300 to 400 atoms. For ions above about 100 eV, switch
  addfix on (`ADDFIX=on`); the lattice unit is cut from the slab automatically. Material is added
  only when an ion comes within reach of the fixed atoms, so the slab grows no more than
  the ion range requires.
- The model's lattice constants are larger than experiment (quartz by about 4.5 %), as
  expected for RPBE. Rebuild the slabs when you change the model or switch D3 on.
- The WS2 slab is built at run time instead (`STRUCTURE=""`), because its size is set
  with `NX`, `NY`, `NZ`.

## Gases and substrates in plasma etching

[docs/references.md](docs/references.md) lists the feed gases and substrates that matter
in plasma etching (resist ashing and chamber cleaning included), the ions each gas forms,
typical ion energies and incidence angles, and a source for each statement. It also says
which of those ions and substrates the package covers today, and which substrates can be
taken from Materials Project.

## Running

```bash
cd plasma_surface_ase
bash run.sh         # or: sbatch run.sh (submit from this directory)
```

The settings of a run are at the top of `run.sh`:

| Variable | Meaning |
|---|---|
| `ION` | ion species: any element (`Ar`, `Cl`, `F`, ...), a molecule of `physics/projectiles.py`, or the ion breakdown as a mixture such as `"Cl:3,Cl2:2"` |
| `ENERGY` | kinetic energy of each ion (eV); 15 by default |
| `RADICALS`, `RADICALS_PER_ION`, `RADICAL_TEMPERATURE` | the radical breakdown, radicals per ion (0 = none, the default) and gas temperature (see Radicals) |
| `ANGLE_DISTRIBUTION`, `ANGLE`, `ANGLE_SPREAD` | ion incidence angle (see below); default: normal incidence (perpendicular to the surface), no distribution. Radicals always arrive from all angles |
| `FLUENCE` | ion fluence in ions/cm^2 (default 1e16); the number of ions is the fluence times the area of the slab |
| `N_IMPACTS` | empty by default; set a number to fix the number of ions instead of using `FLUENCE` |
| `SEED` | random seed |
| `RUN_TAG` | optional label added to the run directory name (empty by default) |
| `STRUCTURE` | the slab: one of the examples (e.g. `py/structures/Si100.xyz`) or your own; empty = build the example WS2 slab |
| `MAX_REMOVABLE_ATOMS` | 0 for a 3D material; set it for a layered slab (see Cluster removal) |
| `MODEL`, `CHECKPOINT`, `CALCULATOR_FILE` | the potential: `uma` (default), `aqcat25_ev2`, or `custom` (see Models) |
| `D3` | `off` (default) or `on`: D3(BJ) dispersion on top of the model (see Models) |
| `ZBL` | `off` (default) or `on`: ZBL repulsion for noble-gas ions |
| `PHYSRM` | `on` (default) or `off`: remove species not bonded to the surface after each cooling |
| `ADDFIX`, `ADDFIX_UNIT_HEIGHT`, `ADDFIX_STRUCTURE`, `ADDFIX_HEIGHT`, `ADDFIX_THRESHOLD`, `MAX_ATOMS` | `on` or `off` (default), the height of one lattice unit (empty = from the slab file), an optional unit file of your own, the height added each time (0 = one unit), the trigger distance, and the atom cap (see addfix) |

The launcher copies `py/` into the run directory, writes these settings into that copy of
`simulation_config.py`, builds the example slab if no `STRUCTURE` is given, and runs

```bash
python Input_Files/main.py --structure initial_structure.xyz --ion-type O2
```

Running the same command again in the same directory (for example after a wall-time
limit) resumes from the last `after_cooling_NNNN.xyz` until `n_impacts` is reached.
Each snapshot is written under a temporary name and renamed when it is complete, and
a restart checks the newest one: a damaged file is set aside as `*.damaged` and the
run continues from the snapshot before it.

`run.sh` saves the settings of a run in `run_settings.txt`. Launching it again resumes
the run only if the settings are the same; a larger `FLUENCE` or `N_IMPACTS` is allowed
and continues it. With any other change (angle, model, D3, ...) it stops before
writing anything and shows the difference. The run directory is named after the slab,
ion, energy and seed, so give a run that differs in something else its own directory
with `RUN_TAG` (for example `RUN_TAG=angle45`).

## Ions

- **Fast neutrals:** an ion is simulated as a neutral atom or molecule at the ion energy.
  A real ion is neutralized just before it reaches the surface, and the potential carries
  no charge, so only the kinetic energy matters.
- **Species** (`source_mode` in `simulation_config.py`):

  | `source_mode` | what arrives |
  |---|---|
  | `fixed` (default) | `ion_type`, every impact |
  | `mixture` | a species drawn per impact from `mixture_spec`, e.g. `"Cl:3,Cl2:2"` (Cl 60 %, Cl2 40 %) |

  All ions have the energy `impact_energy`. Another kind of source (an ion energy
  distribution, for example) is a small subclass of `Source` in `physics/sources.py`.
- **Incidence angle:** measured from the surface normal and drawn for each impact
  according to `impact_angle_distribution`. The default is normal incidence: every ion
  arrives perpendicular to the surface (0° from the normal), with no angle distribution,
  as sheath ions arrive within a few degrees of normal. The settings below apply to the
  ions only; radicals arrive from all angles (see Radicals).

  | distribution | angle of each impact | typical use |
  |---|---|---|
  | `fixed` (default) | `impact_angle` (0 = normal incidence) | one angle |
  | `gaussian` | normal distribution, mean `impact_angle`, standard deviation `impact_angle_spread` | ion angular distribution of a sheath (mean 0, a few degrees) |
  | `uniform` | uniform within `impact_angle` ± `impact_angle_spread` | angle scan in one run |

  The azimuth is random for each impact, or fixed with `impact_azimuth` (degrees from the
  x axis). The cell is periodic in x and y, so an oblique ion that leaves through one side
  re-enters on the other.

Dose = number of ions / lateral cell area. For the 6x6 WS2 cell (314.5 Å^2 = 3.145e-14 cm^2),
315 impacts give 1.0e16 ions/cm^2.

## Radicals

Radicals are off by default: every arrival is an ion. To add them, give the radical
breakdown and the number of radicals per ion in `run.sh`, next to the ion breakdown:

```bash
ION="CF3:6,CF2:2,CF:1"       # the ion breakdown (relative fluxes)
RADICALS="F:4,CF2:1,CF3:1"   # the radical breakdown (relative fluxes)
RADICALS_PER_ION=10          # radical arrivals per ion; 0 = no radicals
RADICAL_TEMPERATURE=300      # K
```

The weights in this example only show the form. Which ions each gas forms is in
[docs/references.md](docs/references.md). The relative fluxes of ions and radicals depend
on the plasma (pressure, power, density), so take them from a measurement or a plasma
model for your conditions. Any element, or any molecule in `physics/projectiles.py`, can
be a radical.

- **Arrival:** each radical is one impact cycle, like an ion: it starts `z_offset` above
  the surface at a random lateral position and orientation, with the velocity of a
  molecule leaving a gas at `RADICAL_TEMPERATURE`. That is the full angle distribution,
  every direction from normal to grazing, weighted by the cosine law as the flux of a gas
  onto a wall is, and a mean energy of 2 kT (0.052 eV at 300 K). The ion angle settings
  do not apply to radicals. A molecule arrives rigid, with no rotation or
  vibration.
- **Flight:** at that speed a radical needs about a picosecond to cross the last few Å.
  It first flies in NVE until one of its atoms is within 3 Å of the surface
  (`radical_contact_distance`) or it turns back, for at most 10 ps
  (`max_radical_flight_time`); then the 1 ps NVE, the removal and the cooling run as for
  an ion. No trajectory frames are written during the flight.
- **Order:** the ions are spread evenly among the arrivals. With `RADICALS_PER_ION=10`,
  arrivals 11, 22, 33 ... are ions and the others radicals. `FLUENCE` (or `N_IMPACTS`)
  counts ions only, so the run has 1 + `RADICALS_PER_ION` times as many impacts.
  `simulation_output/arrivals.txt` lists what arrived at each impact.
- **How many per ion:** neutrals outnumber ions 50 to 500 times in a plasma, but each
  radical costs as much MD as an ion. A smaller ratio keeps a run affordable and leaves
  the surface with less radical coverage than in the plasma.
- **Not bonded:** a radical that has not bonded to the surface by the end of the cooling
  (it bounced or only physisorbed) is removed by physrm, as an ion would be.

## What one run does

1. **Initialization** (`system_setup.py`, `simulation_controller.run_equilibration`)
   - Reads the slab, keeps its lateral cell, puts the slab bottom at z = 0 and adds 80 Å of
     vacuum above it (periodic in all three directions, as UMA requires).
   - Fixes every atom within 3 Å of the slab bottom (`fix_bottom_thickness`): at least two
     atomic planes of every example slab, and 72 atoms for WS2 6x6x3 (the bottom S and W
     planes).
   - Draws Maxwell-Boltzmann velocities at 300 K (fixed atoms at rest), then equilibrates
     for 1000 fs (`equilibration_time`): 250 fs NVE, then 750 fs with ASE's Langevin
     thermostat (300 K, friction 1/100 fs). The result is saved as `after_cooling_0000.xyz`.
2. **Impact** (`system_setup.add_incoming_ion`, `simulation_controller.run_single_impact`)
   - The ion is placed at a uniformly random lateral position, 5 Å (`z_offset`) above the
     highest atom (atoms more than 20 Å above the surface reference are ignored for this).
     Molecules get a random orientation and no rotation or vibration.
   - Every atom of the ion gets the same velocity, of size sqrt(2E/m), with E the impact
     energy of the whole ion and m its total mass: straight down at normal incidence, or
     tilted by the angle drawn for this impact.
   - NVE (velocity Verlet) for 1000 fs (`impact_duration`); clusters are checked for
     removal every 500 fs.
   - Adaptive time step, on by default: 0.5 fs, shortened automatically while any atom
     would move more than 0.05 Å in one step (`max_displacement_per_step`). A 200 eV Ar moves 0.16 Å in 0.5 fs,
     so its first steps run at about 0.16 fs; a 15 eV Cl2 stays at 0.5 fs. The NVE phase
     covers the same time either way.
3. **Thermalization** (`simulation_controller.run_cooling_phase`, `md_engine.run_cluster_based_berendsen`)
   - One more removal check, then the mobile atoms are split into thermostat groups
     (`md_engine.thermostat_groups`): each connected cluster is cut into horizontal layers
     3 Å thick (`thermostat_stratum_width`), and a layer with fewer than 4 atoms joins the
     layer below it. Every group is rescaled separately toward 300 K with a Berendsen
     factor (τ = 100 fs) for 500 fs. Fixed atoms are never thermostatted.
   - Longer cooling when needed: an energetic impact leaves the upper layers hot and the
     slab ringing along z, and 500 fs does not always remove that (after a 200 eV Ar
     impact on Cu the upper half of the slab is still at 400 to 560 K). While the slab is
     still hot, the cooling goes on 250 fs at a time (`cooling_extension_time`), until
     the total reaches 3000 fs (`max_thermostat_time`). Still hot means that the mean
     temperature of the thermostatted atoms is more than 30 K above the target
     (`cooling_temperature_tolerance`), or that one layer is, with an allowance of twice
     the natural temperature fluctuation of a group that size. Temperatures are averaged
     over the last 100 fs. Tolerance 0 switches this off.
   - Why layers: a 3D crystal is one cluster, so one scaling factor for the whole cluster
     would leave the surface hot and the bulk cold after an impact while only their average
     reaches 300 K. With layers, the hot region near the surface cools at its own rate. A
     2D layer or a small molecule is thinner than one layer and stays one group.
   - Physisorbed-species removal (next item), then the cooled structure is saved as
     `after_cooling_NNNN.xyz` and starts the next impact.
4. **Cluster identification** (`system_setup.identify_clusters`)
   - Two atoms are connected if they are within `cluster_cutoff` = 3.5 Å (minimum-image
     distance, any cell shape); clusters are the connected components.
5. **Cluster removal** (`system_setup.remove_clusters_above_surface`)
   - The **substrate** is the cluster that holds the fixed bottom atoms. The surface
     reference z_ref is its highest atom at the time of each check, so it follows the
     surface as it is etched or as a film grows.
   - Every other cluster (a sputtered atom, a volatile molecule, an ion that bounced, a
     chunk that has lifted off) is removed when its center of mass is above z_ref and its
     center-of-mass velocity points up (v_z > 0). No element names and no size limit
     enter the rule. `cluster_removal_margin` (default 0 Å) raises the height test.
   - **Layered substrates:** in a van der Waals material the gap between two layers can
     be wider than the cutoff, so each upper layer is a cluster of its own and would be
     removed. Set `max_removable_atoms` above the largest product you expect and below
     the number of atoms in one layer of your cell: a larger cluster stacked within
     `substrate_stack_gap` = 7 Å of the substrate below it then counts as substrate.
     `run.sh` sets 20 for the example WS2 slab. Leave it at 0 for a 3D material.
   - **Physisorbed species (physrm, on by default):** after the cooling of each impact,
     every species that is not bonded to the surface is removed, whatever its height and
     velocity: it is physisorbed or floating and would desorb in the time between two
     arrivals, which is far longer than the simulated time. Bonded means a chain of bonds
     to the substrate, and two atoms are bonded when they are closer than the bond
     cutoff of their pair of elements (below), not `cluster_cutoff`. This also takes out a
     noble-gas atom resting on the surface; one that is buried (a substrate atom within
     3.5 Å of it in x and y, `physrm_lateral_radius`, is higher) is kept, since it cannot
     leave. `PHYSRM=off` in `run.sh` (`remove_physisorbed = False`) keeps all such species.
     On a layered slab the layers are protected by `max_removable_atoms` as above; without
     it, a detached cluster holding more than 20 % of the mobile atoms
     (`physrm_max_fraction`) is kept and a warning is printed.
   - **Bond cutoffs** (`py/physics/bonds.py`): one distance for every pair of elements in
     the example slabs and projectiles (H, B, C, N, O, F, Al, Si, P, S, Cl, Ti, Cu, Ga,
     As, Br, In, W), so the bonds of their products are covered too. Each is the sum of
     the two covalent radii (Cordero et al., Dalton Trans. 2008, 2832) plus 0.45 Å, except
     Al-Al (3.30 Å, longer for the metal), Si-Si (2.90 Å, so a strained bond in damaged Si
     still counts) and F-F (1.80 Å). Every bond of the example slabs and molecules is at
     least 0.3 Å shorter than its cutoff. Noble gases form no bonds. Another element gets
     the same rule from ASE's covalent radii; edit the table to change a pair.
   - Separately, any non-fixed atom more than 60 Å above z_ref (escaped) or more than
     2 Å below the fixed bottom layer (went through the slab) is removed. The log reports
     the two cases separately; for H or He that went through, see Example substrates.
   - The removed atoms of every element are reported per check in `simulation.log`.

## Noble-gas ions: ZBL repulsion

An MLIP has no training data for a noble-gas atom inside a solid, or
for the very short distances of a hard collision. On its own it lets an energetic Ar ion
travel much too deep: with UMA alone, 200 eV Ar stops 15 to 27 Å deep in Cu, and 300 eV
Ar passes through 45 Å of W. ZBL is off by default, and a run with a noble-gas ion and
ZBL off prints a warning. With `ZBL=on` (`use_zbl` in the settings):

- Noble-gas atoms (He, Ne, Ar, Kr, Xe) interact with every other atom through the ZBL
  universal screened-Coulomb repulsion only, tapered to zero between 5 and 6 Å
  (`zbl_r_inner`, `zbl_r_outer`).
- UMA, with D3 when it is on, is evaluated on all the other atoms, without the noble gas.
- A noble gas forms no bonds, so no chemistry is lost. Two noble-gas atoms do not
  interact.
- ZBL is not applied to reactive ions (O, Cl, ...) or to collisions between substrate
  atoms; those rely on the model. Treat results above about 50 eV for such ions with care.
- With no noble gas in the system the setting has no effect.

## High-energy impacts: adding material under the slab (addfix)

An energetic ion can travel deeper than the slab is thick, and a slab thick enough for
every impact from the start is expensive. Addfix lets the slab grow from below only
when it is needed. It is off by default; switch it on with `ADDFIX=on` in `run.sh`
(`use_addfix` in the settings):

- **Depth tracking:** during each impact the code follows the height of the ion above
  the fixed layer (its highest atom) and keeps the smallest value.
- **Ion within reach of the fixed atoms:** the slab needs more material only when the
  ion starts to interact with the fixed atoms. If the smallest height is below
  `addfix_threshold_height` (6 Å, the cutoff of the model),
  a block of bulk material is added under the slab after the impact, before cooling.
  All existing atoms move up by the block height, the block takes the place of the old
  bottom, the old fixed layer gets thermal velocities and becomes mobile, and the bottom
  3 Å of the block is the new fixed layer. The cooling step then thermalizes the block
  with the rest.
- **Atom through the bottom:** if any atom is driven more than 1 Å below the slab bottom
  during an impact, that impact is discarded. The code restores the structure from before
  the impact, adds a block, thermalizes, and runs the same impact again (same ion, same
  position, same angle).
- **The lattice unit:** what is added is one lattice unit of the bulk, the smallest
  repeating unit along z. No separate file is needed: the unit is the bottom of the slab
  itself, cut at the start of the run (`structures/cut_unit.py`). Its height is
  `ADDFIX_UNIT_HEIGHT`; when that is empty it is read from the slab file, and the
  example slabs carry it (`unit_height` in the header: 5.49 Å for Si, 3.19 Å for W,
  3.60 Å for diamond, 5.65 Å for quartz). This needs a slab that is the bulk repeated
  along z at bulk positions. For a slab with a relaxed or reconstructed bottom, give a
  unit file of your own as `ADDFIX_STRUCTURE`: one lattice unit with the slab's lateral
  cell, starting at the same atomic plane as the slab bottom.
- **Whole units only:** each addition stacks whole lattice units, never a fraction of
  one, so the lattice below the slab is a clean repeat with no broken plane. The number
  By default one unit is added at a time (3 to 6 Å for the example slabs), so the slab
  grows only as much as the ions require. With `ADDFIX_HEIGHT` above 0, each addition is
  the smallest number of units whose total height reaches it (12 Å on Cu(100), with a
  3.7 Å unit, is 4 units).
- **Atom cap:** with `MAX_ATOMS` above 0 (`addfix_max_atoms`), no block is added once the
  system would exceed that number of atoms. The run goes on with the slab as it is and
  prints a warning; an impact that drives an atom through the bottom is then kept, and
  the atoms below the slab are removed.
- **Check at the joint:** each addition prints the shortest distance between the block
  and the old fixed layer next to the shortest distance inside the block, and warns when
  they differ by more than 10 %, which means the block does not fit. It also warns when
  displaced atoms of the old slab sit too close to a block atom.
- Every addition is logged in `simulation_output/bottom_tracker.txt` (impact, height
  added, atoms after the addition, reason). Heights in later snapshots are shifted up by
  the total height added.

## Output (in the run directory)

- `simulation.log`
- `simulation_output/data_files/after_cooling_NNNN.xyz`: extended XYZ after each impact
  cycle (0000 = equilibrated slab) with velocities, per-atom kinetic energy (eV) and
  `fixed_flag`.
- `simulation_output/trajectories/NNNN.xyz`: impact NNNN every 10 fs, followed by 9 frames
  of its cooling.
- `simulation_output/arrivals.txt`: one line per impact: its number, `ion` or `radical`,
  the species and its energy (eV).
- `simulation_output/trajectories/equilibration_*.xyz` and
  `simulation_output/data_files/final_structure.xyz`.

Velocities are in ASE units (Å per ASE time unit); multiply by `ase.units.fs` (0.0982) to
get Å/fs. Positions are wrapped in x and y only.

## Main settings (`py/simulation_config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `substrate_temperature` | 300 K | equilibration and cooling target |
| `source_mode`, `mixture_spec` | `fixed`, empty | one ion species or a mixture (see Ions) |
| `radicals_per_ion`, `radical_spec`, `radical_temperature` | 0 (off), empty, 300 K | radicals between the ions (see Radicals) |
| `radical_contact_distance`, `max_radical_flight_time` | 3 Å, 10000 fs | the flight of a radical to the surface |
| `impact_energy` | 15.0 eV | ion kinetic energy (set per run) |
| `impact_angle_distribution`, `impact_angle`, `impact_angle_spread` | `fixed`, 0°, 0° | ion incidence angle from the normal |
| `impact_azimuth` | random | ion azimuth |
| `impact_duration` | 1000 fs | NVE time per impact |
| `thermostat_time`, `berendsen_tau` | 500 fs, 100 fs | cooling time and Berendsen time constant |
| `cooling_temperature_tolerance`, `cooling_extension_time`, `max_thermostat_time` | 30 K, 250 fs, 3000 fs | longer cooling while the slab is above target + tolerance (0 K = off) |
| `equilibration_time` | 1000 fs | equilibration before the first impact |
| `timestep` | 0.5 fs | largest time step |
| `max_displacement_per_step`, `min_timestep` | 0.05 Å, 0.01 fs | adaptive time step of the NVE phase, on by default (0 Å = fixed step) |
| `z_offset` | 5 Å | ion start height above the highest atom |
| `fix_bottom_thickness` | 3 Å | fixed region at the slab bottom |
| `use_addfix`, `addfix_structure`, `addfix_add_height`, `addfix_threshold_height`, `addfix_penetration_margin` | False, none, 0 (one unit), 6 Å, 1 Å | adding material under the slab (see addfix) |
| `cluster_cutoff` | 3.5 Å | connectivity cutoff for clusters |
| `cluster_removal_margin` | 0 Å | added to z_ref in the removal height test |
| `periodic_removal_interval` | 500 fs | removal check interval during the impact |
| `escape_height_above_surface`, `below_slab_margin` | 60 Å, 2 Å | height cuts |
| `max_removable_atoms`, `substrate_stack_gap` | 0 (off), 7 Å | layered substrates only (see Cluster removal) |
| `remove_physisorbed`, `physrm_max_fraction`, `physrm_lateral_radius` | True, 0.2, 3.5 Å | remove species not bonded to the surface after each cooling (bond cutoffs in `physics/bonds.py`) |
| `thermostat_stratum_width`, `min_atoms_per_stratum` | 3 Å, 4 | depth layers of the cooling thermostat (0 Å = one group per cluster) |
| `n_impacts` | 5000 | impacts per run |
| `random_seed` | 42 | initial velocities and impact positions |
| `model_id`, `task_name` | `uma-s-1p2p1`, `oc20` | UMA model and task |
| `use_zbl`, `zbl_r_inner`, `zbl_r_outer` | False, 5 Å, 6 Å | ZBL repulsion for noble-gas ions |
| `use_d3`, `d3_xc`, `d3_cutoff_bohr`, `d3_smoothing_fraction` | False, `rpbe`, 40, 0.1 | optional built-in D3(BJ) |

## Notes

- `generate_and_relax.py` (the WS2 slab builder) relaxes the bulk with the calculator of
  the run: the same model, weights and D3 setting as the impacts (D3 is on for WS2).
- On a restart nothing is redrawn: the velocities come from the last `after_cooling_NNNN.xyz`,
  and the impact sequence (positions, species, angles) continues where it stopped, so no impact site is repeated. A run in several
  parts draws the same impacts as one uninterrupted run with the same seed.
- Radicals are off by default. Neutrals reach a real surface 50 to 500 times as often as
  ions; with radicals on, a run usually has fewer per ion than that (see Radicals).
- Molecular ions enter rigid, without rotation or vibration.
- The incoming ion stays in the system unless a removal rule takes it out. A noble-gas
  ion that comes to rest under the surface is kept (physrm keeps buried species).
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

## License

MIT (see `LICENSE`). The bulk WS2 structure in `py/structures/WS2_mp-224.json` comes from
Materials Project and is under CC BY 4.0. The UMA model is not part of this repository and
comes with its own license.
