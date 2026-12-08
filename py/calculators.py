"""
Model calculators other than UMA.

The MD only needs an ASE calculator that returns the energy (eV) and the forces
(eV/Angstrom), so any machine learning interatomic potential (MLIP) with an ASE
interface can drive it.
simulation_config.model_family selects the model:

    "uma"          a fairchem 2 model (UMA and the other pretrained fairchem models),
                   built in md_engine.py
    "aqcat25_ev2"  an AQCat25 EquiformerV2 model (SandboxAQ), below
    "custom"       any other potential: a Python file of your own (calculator_file)
                   with one function

                       def get_calculator(config, device):
                           ...
                           return calculator        # any ASE calculator

                   config is the SimulationConfig of the run (model_id and
                   checkpoint_path are free for your use) and device is "cuda" or
                   "cpu". For MACE, for example:

                       from mace.calculators import mace_mp
                       def get_calculator(config, device):
                           return mace_mp(model=config.model_id, device=device)

D3 (use_d3) and the ZBL repulsion for noble-gas ions (use_zbl) are added on top of
whichever calculator is returned (md_engine.setup_calculator). Leave use_d3 off when
the model or your own calculator already contains dispersion.
"""
import importlib.util
import os


def aqcat25_ev2_calculator(config, device):
    """An AQCat25 EquiformerV2 model.

    Needs the environment of the model card (SandboxAQ/aqcat25-ev2 on Hugging Face:
    fairchem-core 1.10 with its patched ase_utils, which provides patched_calc).
    config.checkpoint_path is the model file; without it the environment variable
    AQCAT25_CHECKPOINT is used. config.ev2_is_spin_off and config.ev2_is_low_fi are
    the two flags the FiLM models take (spin treatment and fidelity of the DFT
    labels the prediction should follow).
    """
    checkpoint = getattr(config, "checkpoint_path", None) or os.environ.get("AQCAT25_CHECKPOINT")
    if not checkpoint or not os.path.isfile(str(checkpoint)):
        raise FileNotFoundError(
            f"aqcat25_ev2: model file not found: {checkpoint!r}. Set checkpoint_path "
            "(CHECKPOINT in run.sh) or the environment variable AQCAT25_CHECKPOINT.")
    try:
        from fairchem.core.common.relaxation.ase_utils import patched_calc
    except ImportError as exc:
        raise ImportError(
            "aqcat25_ev2 needs the patched fairchem-core 1.10 of the AQCat25 model card "
            "(fairchem.core.common.relaxation.ase_utils.patched_calc)") from exc
    is_spin_off = bool(getattr(config, "ev2_is_spin_off", False))
    is_low_fi = bool(getattr(config, "ev2_is_low_fi", False))
    print(f"Setting up AQCat25 EquiformerV2 calculator (checkpoint={checkpoint}, "
          f"is_spin_off={is_spin_off}, is_low_fi={is_low_fi}) on {device}...")
    return patched_calc(checkpoint_path=str(checkpoint), is_spin_off=is_spin_off,
                        is_low_fi=is_low_fi, cpu=(device == "cpu"))


def custom_calculator(config, device):
    """The calculator returned by get_calculator(config, device) in config.calculator_file."""
    path = getattr(config, "calculator_file", None)
    if not path or not os.path.isfile(str(path)):
        raise FileNotFoundError(
            f"model_family 'custom': calculator_file not found: {path!r}. It is a Python "
            "file with a function get_calculator(config, device) that returns an ASE calculator.")
    spec = importlib.util.spec_from_file_location("custom_calculator_file", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "get_calculator"):
        raise AttributeError(f"{path} has no function get_calculator(config, device)")
    print(f"Setting up the calculator of {path} on {device}...")
    return module.get_calculator(config, device)


BUILDERS = {
    "aqcat25_ev2": aqcat25_ev2_calculator,
    "custom": custom_calculator,
}
