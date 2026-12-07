"""
Speed of molecular dynamics with an ML region, in ms per step and ns/day.

Alanine dipeptide (or another SMILES) in water, built by the openff strategy, 1 fs steps.

Usage::

    python ml_speed.py MODEL MODE [--waters 1000] [--steps 2000] [--option key=value ...]

MODEL is an openmm-ml name (ani2x, mace-off23-small, aceff-2.0, ...) or "mm". MODE is one of:

- ``end``: the ML end state, MLInterpolation at lambda = 1.
- ``window``: an alchemical window, MLInterpolation at lambda = 0.5.
- ``emle``: the ML end state with EMLE electrostatic embedding.

Options are passed to MLPotential, for example ``--option torch_force=compile``.

``--mts INNER`` uses MLCorrection in place of MLInterpolation and puts it (the ML force and the MM
terms it takes off) in the slow force group of an MTSLangevinIntegrator: the slow forces run once
per ``--timestep`` and the others INNER times. ``--check STEPS`` then runs STEPS more steps and
prints the mean and spread of the temperature and of the potential energy.
"""

import argparse
import time
from typing import Any, Dict

import openmm
import openmm.unit as unit
from openff.units import unit as offunit

from fes_ml import FES, Group

MOLECULES = {"ala2": "CC(=O)N[C@@H](C)C(=O)NC", "ethanol": "CCO"}


def _value(text: str) -> Any:
    """Read an option value: a number, true, false, or text."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(text.lower(), text)


def _mdconfig() -> Dict[str, Any]:
    """Return the MD settings: PME, 9 A cutoff, constraints on bonds to hydrogen."""
    return {
        "periodic": True,
        "constraints": "h-bonds",
        "vdw_method": "cutoff",
        "vdw_cutoff": offunit.Quantity(9.0, "angstrom"),
        "mixing_rule": "lorentz-berthelot",
        "switching_function": True,
        "switching_distance": offunit.Quantity(8.0, "angstrom"),
        "coul_method": "pme",
        "coul_cutoff": offunit.Quantity(9.0, "angstrom"),
    }


def main() -> None:
    """Build the system, run the dynamics, and print the speed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("mode", choices=["end", "window", "emle"])
    parser.add_argument("--molecule", default="ala2", choices=sorted(MOLECULES))
    parser.add_argument("--waters", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--option", action="append", default=[], help="key=value, passed to MLPotential")
    parser.add_argument("--profile", type=int, default=0, help="steps to run under the PyTorch profiler, after the timing")
    parser.add_argument("--report", action="store_true", help="log fes-ml at INFO and describe each torch force after the run")
    parser.add_argument("--timestep", type=float, default=1.0, help="time step in fs (the outer one with --mts)")
    parser.add_argument("--hmr", type=float, default=None, help="hydrogen mass in amu")
    parser.add_argument("--mts", type=int, default=0, help="inner steps per time step, with the ML correction slow")
    parser.add_argument("--check", type=int, default=0, help="steps of a run that reports temperature and energy")
    parser.add_argument("--shared-context", action="store_true", help="fes_ml.share_cuda_context(): fes-ml's graph kernel")
    parser.add_argument("--no-overlap", action="store_true", help="with --shared-context: ML and MM forces one after the other")
    parser.add_argument("--correction", action="store_true", help="MLCorrection in place of MLInterpolation (implied by --mts)")
    parser.add_argument("--equilibrate", type=int, default=0, help="steps before the warm-up, after a minimisation")
    args = parser.parse_args()

    if args.no_overlap:
        import os

        os.environ["FES_ML_OVERLAP"] = "0"
    if args.shared_context:
        import fes_ml

        assert fes_ml.share_cuda_context()

    computations = []
    if args.report:
        import logging

        from fes_ml.torch_forces import force as torch_force

        logging.basicConfig(level=logging.WARNING, format="%(name)s %(levelname)s: %(message)s")
        logging.getLogger("fes_ml").setLevel(logging.INFO)
        init = torch_force.PythonComputation.__init__

        def recorded(self: Any, *arguments: Any, **keywords: Any) -> None:
            init(self, *arguments, **keywords)
            computations.append(self)

        torch_force.PythonComputation.__init__ = recorded

    from openff.toolkit import Molecule

    smiles = MOLECULES[args.molecule]
    ligand_atoms = Molecule.from_smiles(smiles).n_atoms
    group = Group("ligand", atoms=range(ligand_atoms))
    if args.model == "mm":
        group.add("LJSoftCore", [1.0])
    else:
        group.add("MLCorrection" if args.mts or args.correction else "MLInterpolation", [0.5 if args.mode == "window" else 1.0])
        options = dict(option.split("=", 1) for option in args.option)
        group.add("MLPotential", name=args.model, **{key: _value(value) for key, value in options.items()})
        if args.mode == "emle":
            group.add("EMLEPotential", method="electrostatic", device="cuda")

    extra = {"timestep": args.timestep / 1000.0}
    if args.hmr is not None:
        extra["hydrogen_mass"] = args.hmr
    if args.mts:
        from openmm.mtsintegrator import MTSLangevinIntegrator

        groups = [(0, 1), (1, args.mts)]
        extra = {"integrator": MTSLangevinIntegrator(298.15 * unit.kelvin, 1.0 / unit.picosecond, args.timestep * unit.femtosecond, groups)}
        if args.hmr is not None:
            extra["hydrogen_mass"] = args.hmr
    started = time.perf_counter()
    state = FES(restart=False).create_alchemical_states(
        groups=[group],
        strategy_name="openff",
        smiles_ligand=smiles,
        smiles_solvent="[H:2][O:1][H:3]",
        partial_charges_method="gasteiger",
        write_system_xml=False,
        mdconfig_dict=_mdconfig(),
        packmol_kwargs={"number_of_copies": {"solvent": args.waters}},
        **extra,
    )[0]
    if args.mts:
        from fes_ml import MTS

        slow = {"MLCorrection": 0, "TorchForce": 0, "PythonForce": 0}
        MTS([state], groups=[(0, 1), (1, args.mts)]).set_force_groups(force_group_dict=slow)
    built = time.perf_counter() - started
    integrator = state.integrator

    openmm.LocalEnergyMinimizer.minimize(state.context, maxIterations=500)
    state.context.setVelocitiesToTemperature(298.15 * unit.kelvin)
    integrator.step(args.equilibrate)
    started = time.perf_counter()
    integrator.step(200)  # warm-up: compilation and CUDA graph capture
    state.context.getState(getEnergy=True)
    warmup = time.perf_counter() - started

    started = time.perf_counter()
    integrator.step(args.steps)
    state.context.getState(getEnergy=True)
    elapsed = time.perf_counter() - started

    if args.profile:
        import torch
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as profiler:
            integrator.step(args.profile)
            state.context.getState(getEnergy=True)
            torch.cuda.synchronize()
        for key, shapes in (("self_cpu_time_total", False), ("self_device_time_total", False), ("device_time_total", True)):
            table = profiler.key_averages(group_by_input_shape=shapes)
            print(f"PROFILE by {key}{', with input shapes' if shapes else ''} ({args.profile} steps)")
            lines = table.table(sort_by=key, row_limit=25, max_name_column_width=60, max_shapes_column_width=80).splitlines()
            print("\n".join("PROFILE " + line for line in lines))

    if args.check:
        import numpy as np

        system = state.system
        dof = 3 * sum(system.getParticleMass(i).value_in_unit(unit.dalton) > 0 for i in range(system.getNumParticles()))
        dof -= system.getNumConstraints() + 3
        temperatures, energies = [], []
        every = 50
        for _ in range(args.check // every):
            integrator.step(every)
            now = state.context.getState(getEnergy=True)
            kinetic = now.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            temperatures.append(2 * kinetic / (dof * unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)))
            energies.append(now.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        temperatures, energies = np.array(temperatures), np.array(energies)
        half = len(energies) // 2
        print(
            f"CHECK {args.check} steps: temperature {temperatures.mean():.1f} +- {temperatures.std():.1f} K; "
            f"potential energy {energies.mean():.0f} +- {energies.std():.0f} kJ/mol "
            f"(first half {energies[:half].mean():.0f}, second half {energies[half:].mean():.0f}); "
            f"finite {bool(np.isfinite(energies).all())}",
            flush=True,
        )

    for computation in computations:
        dtypes = sorted({str(parameter.dtype) for parameter in computation.module.parameters()})
        print(
            f"REPORT {type(computation.module).__name__}: device {computation.device}, compile {computation.compile}, "
            f"cuda_graph {computation.cuda_graph}, graph captured {computation._graph is not None}, calls {computation._calls}, "
            f"parameter dtypes {dtypes}",
            flush=True,
        )
    if computations:
        import numpy as np
        import torch

        from fes_ml.torch_forces.models import _angstrom, whole

        now = state.context.getState(getPositions=True)
        positions = torch.tensor(now.getPositions(asNumpy=True).value_in_unit(unit.nanometer), device="cuda")
        box = torch.tensor(now.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer), device="cuda")
        for computation in computations:
            ml = computation.module.ml
            raw = _angstrom(positions, ml.device)[ml]
            made_whole = whole(raw, _angstrom(box, ml.device))
            for label, xyz in (("as given", raw), ("made whole", made_whole)):
                distances = torch.cdist(xyz, xyz)
                print(
                    f"REPORT ML atoms {label}: largest distance {float(distances.max()):.2f} A, "
                    f"pairs within 5 A {int((distances < 5.0).sum() - len(ml))} of {len(ml) * (len(ml) - 1)}",
                    flush=True,
                )
            print(f"REPORT box {np.round(box.cpu().numpy().diagonal() * 10, 2)} A", flush=True)
    for force in state.system.getForces():
        print(f"FORCE {type(force).__name__} {force.getName()!r} group {force.getForceGroup()}", flush=True)

    timestep = integrator.getStepSize().value_in_unit(unit.femtosecond)
    ms_per_step = 1000 * elapsed / args.steps
    ns_per_day = args.steps * timestep * 1e-6 / elapsed * 86400
    settings = (
        [f"dt={args.timestep:g}fs"]
        + (["shared" + ("-serial" if args.no_overlap else "")] if args.shared_context else [])
        + (["correction"] if args.correction else [])
        + ([f"mts={args.mts}"] if args.mts else [])
        + ([f"hmr={args.hmr:g}"] if args.hmr else [])
    )
    options = " ".join(settings + args.option)
    print(
        f"RESULT {args.model:18s} {args.mode:6s} {options:30s} {ms_per_step:7.3f} ms/step {ns_per_day:8.1f} ns/day"
        f"  ({state.system.getNumParticles()} atoms, {ligand_atoms} ML; build {built:.0f} s, warm-up {warmup:.0f} s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
