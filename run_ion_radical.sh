#!/bin/bash
#SBATCH --job-name=ws2_ionrad   # Short name for the job
#SBATCH --nodes=1               # Node count
#SBATCH --ntasks=1              # Total number of tasks across all nodes
#SBATCH --cpus-per-task=1       # CPU cores per task (>1 if multi-threaded)
#SBATCH --mem=32G               # Memory per node
#SBATCH --gres=gpu:1            # Number of GPUs per node
#SBATCH --time=24:00:00         # Total run time limit (HH:MM:SS)
#
# Ions with thermal radicals in between: WS2 6x6x3 slab in a Cl2 plasma.
# One 15 eV ion (Cl+ or Cl2+, 3:2), then 10 Cl radicals at 300 K, repeated, so
# impacts 1, 12, 23, ... are ions and all others are radicals. Run from this
# directory:
#   bash run_ion_radical.sh        or        sbatch run_ion_radical.sh
# Model: pretrained UMA-S 1.2.1 (oc20 task) with D3(BJ).
# Running it again resumes from the last completed impact, and the ion/radical
# pattern continues where it stopped.
# Activate an environment with fairchem-core (2.24 or later), torch, ase and
# pymatgen first (see README.md).
set -euo pipefail

IONS="Cl:3,Cl2:2"          # ion species and weights (Cl+ 0.6, Cl2+ 0.4); one species: "Cl:1"
ION_ENERGY=15              # eV per ion
ION_ANGLE_DISTRIBUTION=fixed   # ion angle from the surface normal: fixed, gaussian, uniform or cosine
ION_ANGLE=0           # degrees: the angle (fixed) or the mean (gaussian, uniform); 0 = normal
ION_ANGLE_SPREAD=0         # degrees: standard deviation (gaussian) or half-width (uniform)
RADICAL=Cl                 # radical species
RADICALS_PER_ION=10        # ion : radical flux ratio 1:10
RADICAL_TEMPERATURE=300    # K, gas temperature of the radicals
RADICAL_ANGLE_DISTRIBUTION=cosine   # cosine (thermal gas), or fixed, gaussian, uniform
N_IONS=30                  # number of ions; impacts = N_IONS x (RADICALS_PER_ION + 1)
SEED=42
REMOVAL_MODE=general       # see README.md, Cluster removal
STRUCTURE=""               # your own relaxed slab (extended XYZ, surface normal along z,
                           # any material); empty = build the WS2 slab below
NX=6; NY=6; NZ=3           # WS2 slab: unit cells along a and b, number of layers

N_IMPACTS=$(( N_IONS * (RADICALS_PER_ION + 1) ))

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
fi
RUN_DIR="$PKG_DIR/runs/$SYSTEM/ion_radical/ion1_rad${RADICALS_PER_ION}/${ION_ENERGY}eV/seed${SEED}"
mkdir -p "$RUN_DIR"

# Each run keeps its own copy of the code, so the settings it used stay with it.
if [ ! -d "$RUN_DIR/simulation_output" ]; then
    rm -rf "$RUN_DIR/Input_Files"
    cp -r "$PKG_DIR/py" "$RUN_DIR/Input_Files"
fi
cd "$RUN_DIR"

# set_config NAME VALUE rewrites the line "self.NAME = ..." in this run's copy of
# simulation_config.py (string values need inner quotes: '"fixed"').
set_config() {
    sed -i.bak "s|self\.$1 = .*|self.$1 = $2|" Input_Files/simulation_config.py
    rm -f Input_Files/simulation_config.py.bak
}
set_config source_mode                   '"ion_radical"'
set_config mixture_spec                  "\"$IONS\""
set_config impact_energy                 "$ION_ENERGY"
set_config impact_angle_distribution     "\"$ION_ANGLE_DISTRIBUTION\""
set_config impact_angle                  "$ION_ANGLE"
set_config impact_angle_spread           "$ION_ANGLE_SPREAD"
set_config impact_duration               1000.0    # fs of NVE per ion
set_config z_offset                      5.0       # A above the highest atom (ions)
set_config radical_species               "\"$RADICAL\""
set_config radicals_per_ion              "$RADICALS_PER_ION"
set_config source_temperature            "$RADICAL_TEMPERATURE"
set_config radical_angle_distribution    "\"$RADICAL_ANGLE_DISTRIBUTION\""
set_config radical_impact_duration       2000.0    # fs of NVE per radical
set_config radical_z_offset              3.0       # A above the highest atom (radicals)
set_config post_cooling_floating_removal True      # remove radicals that did not stick
set_config removal_mode                  "\"$REMOVAL_MODE\""
set_config random_seed                   "$SEED"
set_config n_impacts                     "$N_IMPACTS"
grep -nE "self\.(source_mode|mixture_spec|impact_energy|impact_angle|radical_species|radicals_per_ion|n_impacts) =" \
    Input_Files/simulation_config.py

# Initial slab: a copy of STRUCTURE, or the WS2 slab, built once and relaxed with the
# model in config.model_id (no D3).
if [ ! -f initial_structure.xyz ]; then
    if [ -n "$STRUCTURE" ]; then
        cp "$STRUCTURE" initial_structure.xyz
    else
        python Input_Files/structures/generate_and_relax.py \
            --nx $NX --ny $NY --nz $NZ --output initial_structure.xyz
    fi
fi

python Input_Files/main.py --structure initial_structure.xyz
