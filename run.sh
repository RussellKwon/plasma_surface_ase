#!/bin/bash
#SBATCH --job-name=ion_impact   # Short name for the job
#SBATCH --nodes=1               # Node count
#SBATCH --ntasks=1              # Total number of tasks across all nodes
#SBATCH --cpus-per-task=1       # CPU cores per task (>1 if multi-threaded)
#SBATCH --mem=32G               # Memory per node
#SBATCH --gres=gpu:1            # Number of GPUs per node
#SBATCH --time=24:00:00         # Total run time limit (HH:MM:SS)
#
# One run of cumulative ion and radical impacts on a slab. As set below: the example
# WS2 6x6x3 slab, O2 at 15 eV, normal incidence, no radicals, seed 42, a fluence of
# 1e16 ions/cm^2 (315 impacts on the 6x6 cell). Run from this directory:
#   bash run.sh        or        sbatch run.sh
# Model: pretrained UMA-S 1.2.1 (oc20 task) by default; MODEL selects another potential.
# D3(BJ) dispersion is optional (D3=on).
# Running it again with the same settings resumes from the last completed impact (a
# larger FLUENCE or N_IMPACTS continues the run). Any other change of settings needs a
# directory of its own: change SEED or set RUN_TAG.
# If an H or He atom goes through the slab bottom, the run is deleted and run again
# with the light atoms taken out of the ions, e.g. HF as F (README, Example substrates).
# Activate an environment with fairchem-core (2.24 or later), torch, ase and
# pymatgen first (see README.md).
set -euo pipefail
SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"   # this script, to run again (light atoms)

ION=O2                     # the ions: any element (Ar, Cl, F, ...), a molecule of
                           # physics/projectiles.py (O2, Cl2, CF3, SF5, N2, ...), or the ion
                           # breakdown of the gas as a mixture with relative fluxes ("Cl:3,Cl2:2")
ENERGY=15                  # eV per ion
RADICALS=""                # the radical breakdown, same form ("F:4,CF2:1,CF3:1"); see README, Radicals
RADICALS_PER_ION=0         # radical arrivals per ion; 0 = no radicals (the default). Each radical is
                           # one impact cycle like an ion, so a run takes 1 + this times as long
RADICAL_TEMPERATURE=300    # K: radicals arrive with the velocities of a gas at this temperature,
                           # from every direction above the surface (the full angle distribution)
ANGLE_DISTRIBUTION=fixed   # ions only: fixed (default, no distribution), gaussian or uniform
ANGLE=0                    # degrees from the surface normal: the angle (fixed) or the mean (gaussian,
                           # uniform); 0 (default) = normal incidence, perpendicular to the surface
ANGLE_SPREAD=0             # degrees: standard deviation (gaussian) or half-width (uniform)
SEED=42
RUN_TAG=""                 # optional label added to the run directory, to keep runs apart that
                           # differ in a setting the directory name does not show (e.g. angle45)
FLUENCE=1e16               # ions/cm^2: the number of ions is FLUENCE x the area of the slab
                           # (radicals come on top, RADICALS_PER_ION per ion)
N_IMPACTS=""               # set a number here to fix the number of ions instead (FLUENCE is then unused)
STRUCTURE=""               # the slab (extended XYZ, surface normal along z, any material): your own,
                           # or an example in py/structures/ (Si100.xyz, W100.xyz,
                           # C100_diamond.xyz, SiO2_quartz0001.xyz); empty = build the example
                           # WS2 slab below
MAX_REMOVABLE_ATOMS=0      # 0 for a 3D material; for a layered (van der Waals) slab, a number
                           # above the largest product and below the atoms in one layer
MODEL=uma                  # the potential: uma (default), aqcat25_ev2, or custom (any ASE calculator
                           # from CALCULATOR_FILE; see README, Models)
CHECKPOINT=""              # model file: needed for aqcat25_ev2; optional fine-tuned weights for uma
CALCULATOR_FILE=""         # custom only: Python file with get_calculator(config, device)
D3=off                     # on or off. D3(BJ) dispersion on top of the model (see README: it
                           # matters for layered materials and shrinks dense solids)
ZBL=off                    # on or off. Noble-gas ions (He, Ne, Ar, Kr, Xe) interact through the ZBL
                           # repulsion; no effect for other ions
PHYSRM=on                  # on or off. After the cooling of each impact, remove every species that is
                           # not bonded to the surface (physisorbed or floating), not only those
                           # moving away from it
ADDFIX=off                 # on or off. High-energy impacts: add bulk material under the slab when
                           # an ion gets close to its bottom (see README)
ADDFIX_UNIT_HEIGHT=""      # Angstrom: height of one lattice unit along z. The unit that addfix stacks
                           # is the bottom of the slab, this high. Empty = read from the slab file
                           # (the example slabs carry it)
ADDFIX_STRUCTURE=""        # optional: a unit file of your own instead (one lattice unit along z with
                           # the slab's lateral cell), for a slab that is not a plain bulk repeat
ADDFIX_HEIGHT=0            # Angstrom added each time, rounded up to whole lattice units; 0 = one unit
MAX_ATOMS=0                # addfix adds nothing past this number of atoms; 0 = no limit
ADDFIX_THRESHOLD=6         # Angstrom: add the block when an ion comes closer than this to the fixed
                           # layer, that is, within reach of the fixed atoms (the cutoff of the model)
NX=6; NY=6; NZ=3           # example WS2 slab: unit cells along a and b, number of layers

PKG_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
if [ ! -d "$PKG_DIR/py" ]; then
    echo "ERROR: run or submit this script from the repository directory" >&2
    exit 1
fi
if [ "$ADDFIX" = on ] && [ -n "$ADDFIX_STRUCTURE" ]; then
    if [ ! -f "$ADDFIX_STRUCTURE" ]; then echo "ERROR: ADDFIX=on but $ADDFIX_STRUCTURE does not exist" >&2; exit 1; fi
    ADDFIX_STRUCTURE="$(cd "$(dirname "$ADDFIX_STRUCTURE")" && pwd)/$(basename "$ADDFIX_STRUCTURE")"
fi
for V in CHECKPOINT CALCULATOR_FILE; do   # absolute paths: the run happens in its own directory
    if [ -n "${!V}" ]; then printf -v "$V" '%s' "$(cd "$(dirname "${!V}")" && pwd)/$(basename "${!V}")"; fi
done
if [ -n "$STRUCTURE" ]; then
    STRUCTURE="$(cd "$(dirname "$STRUCTURE")" && pwd)/$(basename "$STRUCTURE")"   # absolute path
    SYSTEM="$(basename "${STRUCTURE%.*}")"
else
    SYSTEM="WS2_${NX}x${NY}x${NZ}"
    MAX_REMOVABLE_ATOMS=20   # WS2 is layered: each layer is its own cluster
    D3=on                    # and dispersion holds its layers together
fi
for V in RADICALS_PER_ION RADICAL_TEMPERATURE; do   # plain numbers: they are written into the config
    if [[ ! "${!V}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "ERROR: $V=${!V} must be a plain number such as 10 or 0.5" >&2; exit 1
    fi
done
if awk "BEGIN { exit !($RADICALS_PER_ION > 0 && $RADICALS_PER_ION < 0.001) }"; then
    echo "ERROR: RADICALS_PER_ION=$RADICALS_PER_ION is below 0.001 (use 0 for no radicals)" >&2; exit 1
fi
if awk "BEGIN { exit !($RADICALS_PER_ION > 0) }"; then
    RADICALS_ON=1
    if [ -z "$RADICALS" ]; then
        echo "ERROR: RADICALS_PER_ION=$RADICALS_PER_ION needs the radical breakdown in RADICALS" >&2; exit 1
    fi
else
    RADICALS_ON=0
    if [ -n "$RADICALS" ]; then echo "Note: RADICALS is set but RADICALS_PER_ION=0, so no radicals arrive"; fi
fi
run_dir_for() {   # the run directory for the ions $1
    local label="${1//[:,]/_}"
    if [ "$RADICALS_ON" = 1 ]; then label="${label}__rad_${RADICALS//[:,]/_}_x${RADICALS_PER_ION}"; fi
    echo "$PKG_DIR/runs/$SYSTEM/${label}/${ENERGY}eV/seed${SEED}${RUN_TAG:+_$RUN_TAG}"
}
RUN_DIR="$(run_dir_for "$ION")"
# A run was deleted when an H or He atom went through the slab (see the end of this
# script). The note left in its place names the ions without the light atoms; the run
# goes on with those.
while [ -f "$RUN_DIR/light_atoms_removed.txt" ]; do
    ION="$(cat "$RUN_DIR/light_atoms_removed.txt")"
    echo "An H or He atom went through the slab in $RUN_DIR, so that run was deleted."
    echo "Running without the light atoms instead: ION=$ION"
    RUN_DIR="$(run_dir_for "$ION")"
done

# The conditions of this run. A directory that already holds a run is resumed only when
# they are the same; the number of impacts (FLUENCE, N_IMPACTS) may change. This is
# checked before anything is written, so a run is never continued under other settings.
SETTINGS="ION=$ION
ENERGY=$ENERGY
ANGLE_DISTRIBUTION=$ANGLE_DISTRIBUTION
ANGLE=$ANGLE
ANGLE_SPREAD=$ANGLE_SPREAD
SEED=$SEED
SYSTEM=$SYSTEM
MAX_REMOVABLE_ATOMS=$MAX_REMOVABLE_ATOMS
MODEL=$MODEL
CHECKPOINT=$CHECKPOINT
CALCULATOR_FILE=$CALCULATOR_FILE
D3=$D3
ZBL=$ZBL
ADDFIX=$ADDFIX
ADDFIX_UNIT_HEIGHT=$ADDFIX_UNIT_HEIGHT
ADDFIX_STRUCTURE=$ADDFIX_STRUCTURE
ADDFIX_HEIGHT=$ADDFIX_HEIGHT
MAX_ATOMS=$MAX_ATOMS
ADDFIX_THRESHOLD=$ADDFIX_THRESHOLD"
if [ "$PHYSRM" = on ]; then   # listed only when on: a run_settings.txt without it had no physrm
    SETTINGS="$SETTINGS
PHYSRM=on"
fi
if [ "$RADICALS_ON" = 1 ]; then   # listed only when on, so runs without radicals compare as before
    SETTINGS="$SETTINGS
RADICALS=$RADICALS
RADICALS_PER_ION=$RADICALS_PER_ION
RADICAL_TEMPERATURE=$RADICAL_TEMPERATURE"
fi
if [ -d "$RUN_DIR/simulation_output" ]; then
    if [ ! -f "$RUN_DIR/run_settings.txt" ]; then
        echo "ERROR: $RUN_DIR holds a run without run_settings.txt (started with an older" >&2
        echo "version), so its settings cannot be compared with the ones requested. If they are" >&2
        echo "the same, save the requested ones there and launch again; if not, set RUN_TAG." >&2
        exit 1
    fi
    if [ "$SETTINGS" != "$(cat "$RUN_DIR/run_settings.txt")" ]; then
        echo "ERROR: $RUN_DIR already holds a run with other settings." >&2
        echo "Saved (<) and requested (>):" >&2
        diff "$RUN_DIR/run_settings.txt" <(echo "$SETTINGS") >&2 || true
        echo "Nothing was changed. To run the new settings, change SEED or set RUN_TAG;" >&2
        echo "to resume the saved run, restore its settings." >&2
        exit 1
    fi
    echo "Resuming the run in $RUN_DIR (same settings)"
else
    # No impact data yet: start clean, with a fresh copy of the code. Each run keeps its
    # own copy, so the code and settings it used stay with it.
    mkdir -p "$RUN_DIR"
    rm -rf "$RUN_DIR/Input_Files" "$RUN_DIR/initial_structure.xyz" "$RUN_DIR/addfix_block.xyz"
    cp -r "$PKG_DIR/py" "$RUN_DIR/Input_Files"
    echo "$SETTINGS" > "$RUN_DIR/run_settings.txt"
fi
cd "$RUN_DIR"

CFG=Input_Files/simulation_config.py
sed -i.bak "s|self\.impact_energy = [0-9.]*|self.impact_energy = $ENERGY|" "$CFG"
sed -i.bak "s|self\.impact_angle = [0-9.]*|self.impact_angle = $ANGLE|" "$CFG"
sed -i.bak "s|self\.impact_angle_spread = [0-9.]*|self.impact_angle_spread = $ANGLE_SPREAD|" "$CFG"
sed -i.bak "s|self\.impact_angle_distribution = .*|self.impact_angle_distribution = \"$ANGLE_DISTRIBUTION\"|" "$CFG"
sed -i.bak "s|self\.random_seed = [0-9]*|self.random_seed = $SEED|" "$CFG"
sed -i.bak "s|self\.max_removable_atoms = [0-9]*|self.max_removable_atoms = $MAX_REMOVABLE_ATOMS|" "$CFG"
if [ "$ADDFIX" = on ]; then
    if [ -n "$ADDFIX_STRUCTURE" ] && [ ! -f addfix_block.xyz ]; then cp "$ADDFIX_STRUCTURE" addfix_block.xyz; fi
    sed -i.bak "s|self\.addfix_structure = .*|self.addfix_structure = \"addfix_block.xyz\"|" "$CFG"
    sed -i.bak "s|self\.use_addfix = .*|self.use_addfix = True|" "$CFG"
    sed -i.bak "s|self\.addfix_add_height = [0-9.]*|self.addfix_add_height = $ADDFIX_HEIGHT|" "$CFG"
    sed -i.bak "s|self\.addfix_max_atoms = [0-9]*|self.addfix_max_atoms = $MAX_ATOMS|" "$CFG"
    sed -i.bak "s|self\.addfix_threshold_height = [0-9.]*|self.addfix_threshold_height = $ADDFIX_THRESHOLD|" "$CFG"
fi
sed -i.bak "s|self\.model_family = .*|self.model_family = \"$MODEL\"|" "$CFG"
if [ -n "$CHECKPOINT" ]; then
    sed -i.bak "s|self\.checkpoint_path = [^ ]*|self.checkpoint_path = \"$CHECKPOINT\"|" "$CFG"
fi
if [ "$MODEL" = custom ]; then
    if [ ! -f "$CALCULATOR_FILE" ]; then echo "ERROR: MODEL=custom needs CALCULATOR_FILE" >&2; exit 1; fi
    cp "$CALCULATOR_FILE" custom_calculator.py
    sed -i.bak "s|self\.calculator_file = [^ ]*|self.calculator_file = \"custom_calculator.py\"|" "$CFG"
fi
if [ "$D3" = on ]; then D3_PY=True; else D3_PY=False; fi
sed -i.bak "s|self\.use_d3 = [A-Za-z]*|self.use_d3 = $D3_PY|" "$CFG"
if [ "$PHYSRM" = on ]; then PHYSRM_PY=True; else PHYSRM_PY=False; fi
sed -i.bak "s|self\.remove_physisorbed = .*|self.remove_physisorbed = $PHYSRM_PY|" "$CFG"
if [ "$ZBL" = on ]; then ZBL_PY=True; else ZBL_PY=False; fi
sed -i.bak "s|self\.use_zbl = .*|self.use_zbl = $ZBL_PY|" "$CFG"
if [ "$ADDFIX" != on ]; then
    sed -i.bak "s|self\.use_addfix = .*|self.use_addfix = False|" "$CFG"
fi
if [[ "$ION" == *:* ]]; then   # several ion species, drawn per impact with these weights
    sed -i.bak "s|self\.source_mode = .*|self.source_mode = \"mixture\"|" "$CFG"
    sed -i.bak "s|self\.mixture_spec = .*|self.mixture_spec = \"$ION\"|" "$CFG"
    ION_ARG="${ION%%:*}"
else
    ION_ARG="$ION"
fi
if [ "$RADICALS_ON" = 1 ]; then
    sed -i.bak "s|self\.radicals_per_ion = [0-9.]*|self.radicals_per_ion = $RADICALS_PER_ION|" "$CFG"
    sed -i.bak "s|self\.radical_spec = .*|self.radical_spec = \"$RADICALS\"|" "$CFG"
    sed -i.bak "s|self\.radical_temperature = [0-9.]*|self.radical_temperature = $RADICAL_TEMPERATURE|" "$CFG"
fi
grep -nE "self\.(impact_energy|impact_angle|random_seed|max_removable_atoms|source_mode|mixture_spec|radicals_per_ion|radical_spec|radical_temperature|model_family|checkpoint_path|calculator_file|use_d3|use_zbl|remove_physisorbed|use_addfix|addfix_structure|addfix_add_height|addfix_max_atoms|addfix_threshold_height) =" "$CFG"

# Initial slab: a copy of STRUCTURE, or the example WS2 slab, built once and relaxed with the
# calculator of this run (the settings written above: model, weights and D3).
if [ ! -f initial_structure.xyz ]; then
    if [ -n "$STRUCTURE" ]; then
        cp "$STRUCTURE" initial_structure.xyz
    else
        python Input_Files/structures/generate_and_relax.py \
            --nx $NX --ny $NY --nz $NZ --output initial_structure.xyz
    fi
fi

# Addfix unit: cut from the bottom of the slab unless a unit file was given.
if [ "$ADDFIX" = on ] && [ ! -f addfix_block.xyz ]; then
    python Input_Files/structures/cut_unit.py initial_structure.xyz addfix_block.xyz $ADDFIX_UNIT_HEIGHT
fi

# Number of ions: N_IMPACTS if given, else FLUENCE x the lateral area of the slab. With
# radicals on, the impacts are the ions plus the radicals between them.
if [ -z "$N_IMPACTS" ]; then
    N_IMPACTS=$(python - "$FLUENCE" <<'PY'
import re, sys
header = open("initial_structure.xyz").readlines()[1]
c = [float(x) for x in re.search(r'Lattice="([^"]+)"', header).group(1).split()]
area = abs(c[0] * c[4] - c[1] * c[3])            # Angstrom^2, z component of a x b
print(max(1, round(float(sys.argv[1]) * area * 1e-16)))
PY
)
    echo "Fluence $FLUENCE ions/cm^2 on this slab: $N_IMPACTS ions"
fi
if [ "$RADICALS_ON" = 1 ]; then
    N_IONS=$N_IMPACTS
    N_IMPACTS=$(cd Input_Files && python -c "import sys; from physics.sources import arrivals_for_ions; print(arrivals_for_ions(int(sys.argv[1]), sys.argv[2]))" "$N_IONS" "$RADICALS_PER_ION")
    echo "$N_IONS ions and $((N_IMPACTS - N_IONS)) radicals: $N_IMPACTS impacts"
fi
sed -i.bak "s|self\.n_impacts = [0-9]*|self.n_impacts = $N_IMPACTS|" "$CFG"
rm -f "$CFG.bak"
grep -n "self\.n_impacts =" "$CFG"

set +e
python Input_Files/main.py --structure initial_structure.xyz --ion-type "$ION_ARG"
STATUS=$?
set -e
if [ "$STATUS" = 3 ]; then
    # An H or He atom went through the slab bottom: at normal incidence it can go down an
    # open channel without losing energy (README, Example substrates). Delete this run and
    # run it again with the light atoms taken out of the ions.
    if ! NEW_ION=$(cd Input_Files && python - "$ION" <<'PY'
import sys
from physics.projectiles import without_light_atoms
try:
    print(without_light_atoms(sys.argv[1]))
except ValueError as e:
    sys.exit(f"ERROR: {e}")
PY
); then
        echo "ERROR: ION=$ION cannot run without its light atoms; this run is kept in $RUN_DIR" >&2
        exit 1
    fi
    if [ -z "$NEW_ION" ]; then
        echo "ERROR: ION=$ION holds no ion without H or He, so nothing can run instead;" >&2
        echo "this run is kept in $RUN_DIR" >&2
        exit 1
    fi
    case "$RUN_DIR" in
        "$PKG_DIR"/runs/*/*) ;;
        *) echo "ERROR: unexpected run directory $RUN_DIR; nothing deleted" >&2; exit 1 ;;
    esac
    cd "$PKG_DIR"
    rm -rf "$RUN_DIR"
    mkdir -p "$RUN_DIR"
    echo "$NEW_ION" > "$RUN_DIR/light_atoms_removed.txt"
    echo "Deleted $RUN_DIR; running again without the light atoms: ION=$NEW_ION"
    exec bash "$SCRIPT"
fi
exit "$STATUS"
