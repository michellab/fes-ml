"""The sire strategy on benzene in vacuum, and its helpers, against plain OpenMM."""

import os

import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

pytest.importorskip("sire")

from fes_ml.alchemical.strategies.sire_strategy import SireCreationStrategy as Strategy  # noqa: E402

GAS = os.path.join(os.path.dirname(__file__), "..", "..", "test_data", "benzene_sage_gas")


def _energy(system, positions):
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def test_vacuum_state_has_the_energy_of_the_amber_files(tmp_path):
    from fes_ml import FES, Group

    ligand = Group("ligand", list(range(12))).add("ChargeScaling", [1.0])
    dynamics = {"cutoff_type": "no_cutoff", "constraint": "none", "timestep": "1fs", "temperature": "300K", "platform": "Reference"}
    (state,) = FES(restart=False).create_alchemical_states(
        groups=[ligand],
        strategy_name="sire",
        top_file=GAS + ".prm7",
        crd_file=GAS + ".rst7",
        dynamics_kwargs=dynamics,
        keep_tmp_files=False,
    )
    assert state.work_dir is None  # the files of the strategy are removed
    assert [atom.residue.name for atom in state.topology.atoms()][:1] == ["LIG"]
    assert state.integrator.getTemperature().value_in_unit(unit.kelvin) == pytest.approx(300.0)

    prmtop = app.AmberPrmtopFile(GAS + ".prm7")
    positions = state.context.getState(getPositions=True).getPositions(asNumpy=True)  # after one step of minimisation
    assert positions.value_in_unit(unit.nanometer) != pytest.approx(
        app.AmberInpcrdFile(GAS + ".rst7").getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    )
    expected = _energy(prmtop.createSystem(nonbondedMethod=app.NoCutoff), positions)
    assert _energy(state.system, positions) == pytest.approx(expected, abs=1e-3)


def _periodic_system(n_nonbonded):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    system.addParticle(1.0)
    for _ in range(n_nonbonded):
        nonbonded = mm.NonbondedForce()
        nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        nonbonded.setUseDispersionCorrection(False)
        nonbonded.addParticle(0.0, 0.3, 1.0)
        system.addForce(nonbonded)
    other = mm.CustomVolumeForce("2*v")  # a volume force that is not the dispersion correction
    system.addForce(other)
    lrc = mm.CustomVolumeForce("lrc_background/v")
    lrc.addGlobalParameter("lrc_background", 0.0)
    system.addForce(lrc)
    return system


def _context(system, lrc_background):
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions([mm.Vec3(0, 0, 0)])
    context.setParameter("lrc_background", lrc_background)
    return context


@pytest.mark.parametrize(("lrc_background", "dispersion_correction"), [(-5.0, True), (0.0, False)])
def test_background_dispersion_correction_moves_to_the_nonbonded_force(lrc_background, dispersion_correction):
    system = _periodic_system(1)
    Strategy._use_nonbonded_dispersion_correction(_context(system, lrc_background), system)
    volume_forces = [force for force in system.getForces() if isinstance(force, mm.CustomVolumeForce)]
    assert [force.getEnergyFunction() for force in volume_forces] == ["2*v"]
    (nonbonded,) = [force for force in system.getForces() if isinstance(force, mm.NonbondedForce)]
    assert nonbonded.getUseDispersionCorrection() is dispersion_correction


def test_background_dispersion_correction_needs_one_nonbonded_force():
    system = _periodic_system(2)
    with pytest.raises(ValueError, match="Expected one NonbondedForce to carry the dispersion correction, found 2"):
        Strategy._use_nonbonded_dispersion_correction(_context(system, -5.0), system)


@pytest.mark.parametrize(("temperature", "kelvin"), [("298.15K", 298.15), ("310X", 310.0), ("hot", None), (None, None)])
def test_kelvin(temperature, kelvin):
    assert Strategy._kelvin(temperature) == (None if kelvin is None else pytest.approx(kelvin))
