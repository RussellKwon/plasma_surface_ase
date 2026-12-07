#!/bin/bash
#SBATCH --job-name=ion_impact   # Short name for the job
#SBATCH --nodes=1               # Node count
#SBATCH --ntasks=1              # Total number of tasks across all nodes
#SBATCH --cpus-per-task=1       # CPU cores per task (>1 if multi-threaded)
#SBATCH --mem=32G               # Memory per node
#SBATCH --gres=gpu:1            # Number of GPUs per node
#SBATCH --time=24:00:00         # Total run time limit (HH:MM:SS)
#
# One run of sequential ion impacts on a slab. As set below: the example WS2 6x6x3
# slab, O2 at 15 eV, normal incidence, seed 42, 315 impacts (1.0e16 ions/cm^2 on the
# 6x6 cell). Run from this directory:
#   bash run.sh        or        sbatch run.sh
# Model: pretrained UMA-S 1.2.1 (oc20 task) with D3(BJ).
# Running it again resumes from the last completed impact.
# Activate an environment with fairchem-core (2.24 or later), torch, ase and
# pymatgen first (see README.md).
set -euo pipefail

ION=O2                     # any element (Ar, Cl, F, ...), a molecule of physics/projectiles.py
                           # (O2, Cl2, BCl, BCl2, BCl3), or a mixture such as "Cl:3,Cl2:2"
ENERGY=15                  # eV per projectile
ANGLE_DISTRIBUTION=fixed   # ion angle from the surface normal: fixed, gaussian or uniform
ANGLE=0                    # degrees: the angle (fixed) or the mean (gaussian, uniform); 0 = normal
ANGLE_SPREAD=0             # degrees: standard deviation (gaussian) or half-width (uniform)
SEED=42
N_IMPACTS=315
STRUCTURE=""               # your own relaxed slab, e.g. py/structures/my_slab.xyz (extended XYZ,
                           # surface normal along z, any material); empty = build the example
                           # WS2 slab below
MAX_REMOVABLE_ATOMS=0      # 0 for a 3D material; for a layered (van der Waals) slab, a number
                           # above the largest product and below the atoms in one layer
NX=6; NY=6; NZ=3           # example WS2 slab: unit cells along a and b, number of layers

PKG_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
if [ ! -d "$PKG_DIR/py" ]; then
    echo "ERROR: run or submit this script from the repository directory" >&2
    exit 1
fi
if [ -n "$STRUCTURE" ]; then
    STRUCTURE="$(cd "$(dirname "$STRUCTURE")" && pwd)/$(basename "$STRUCTURE")"   # absolute path
    SYSTEM="$(basename "${STRUCTURE%.*}")"
else
    SYSTEM="WS2_${NX}x${NY}x${NZ}"
    MAX_REMOVABLE_ATOMS=20   # WS2 is layered: each layer is its own cluster
fi
ION_LABEL="${ION//[:,]/_}"
RUN_DIR="$PKG_DIR/runs/$SYSTEM/${ION_LABEL}/${ENERGY}eV/seed${SEED}"
mkdir -p "$RUN_DIR"

# Each run keeps its own copy of the code, so the settings it used stay with it.
if [ ! -d "$RUN_DIR/simulation_output" ]; then
    rm -rf "$RUN_DIR/Input_Files"
    cp -r "$PKG_DIR/py" "$RUN_DIR/Input_Files"
fi
cd "$RUN_DIR"

CFG=Input_Files/simulation_config.py
sed -i.bak "s|self\.impact_energy = [0-9.]*|self.impact_energy = $ENERGY|" "$CFG"
sed -i.bak "s|self\.impact_angle = [0-9.]*|self.impact_angle = $ANGLE|" "$CFG"
sed -i.bak "s|self\.impact_angle_spread = [0-9.]*|self.impact_angle_spread = $ANGLE_SPREAD|" "$CFG"
sed -i.bak "s|self\.impact_angle_distribution = .*|self.impact_angle_distribution = \"$ANGLE_DISTRIBUTION\"|" "$CFG"
sed -i.bak "s|self\.random_seed = [0-9]*|self.random_seed = $SEED|" "$CFG"
sed -i.bak "s|self\.n_impacts = [0-9]*|self.n_impacts = $N_IMPACTS|" "$CFG"
sed -i.bak "s|self\.max_removable_atoms = [0-9]*|self.max_removable_atoms = $MAX_REMOVABLE_ATOMS|" "$CFG"
if [[ "$ION" == *:* ]]; then   # several ion species, drawn per impact with these weights
    sed -i.bak "s|self\.source_mode = .*|self.source_mode = \"mixture\"|" "$CFG"
    sed -i.bak "s|self\.mixture_spec = .*|self.mixture_spec = \"$ION\"|" "$CFG"
    ION_ARG="${ION%%:*}"
else
    ION_ARG="$ION"
fi
rm -f "$CFG.bak"
grep -nE "self\.(impact_energy|impact_angle|random_seed|n_impacts|max_removable_atoms|source_mode|mixture_spec) =" "$CFG"

# Initial slab: a copy of STRUCTURE, or the example WS2 slab, built once and relaxed with the
# model in config.model_id (no D3).
if [ ! -f initial_structure.xyz ]; then
    if [ -n "$STRUCTURE" ]; then
        cp "$STRUCTURE" initial_structure.xyz
    else
        python Input_Files/structures/generate_and_relax.py \
            --nx $NX --ny $NY --nz $NZ --output initial_structure.xyz
    fi
fi

python Input_Files/main.py --structure initial_structure.xyz --ion-type "$ION_ARG"
