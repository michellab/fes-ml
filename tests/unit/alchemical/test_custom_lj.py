"""
CustomLJ: the LJ parameters of the alchemical atoms go from the original offxml (lambda 0) to another offxml (lambda 1).

The reference is the system that OpenFF Interchange builds with the original force field, evaluated
with plain OpenMM. For each benzene-water pair, an exception in its NonbondedForce sets the LJ
parameters that CustomLJ should give: the per-atom sigma and epsilon of the benzene atoms are
``(1 - lambda) * original + lambda * modified``, where "modified" are the values in the system that
Interchange builds with the modified offxml. The benzene intramolecular terms keep the original
parameters.
"""

import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml.alchemical.modifications.base_modification import AlchemicalContext, GroupModification, ModificationName

pytestmark = pytest.mark.requires_openff

BENZENE = list(range(12))
N_WATERS = 4
FORCEFIELDS = ["openff_unconstrained-2.0.0.offxml", "tip3p.offxml"]
# New vdW parameters (A, kcal/mol): the benzene carbon and hydrogen types of Sage, and the water oxygen
MODIFIED = {"n14": (3.9, 0.12), "n7": (2.7, 0.02), "n-tip3p-O": (3.3, 0.2)}


@pytest.fixture(scope="module")
def lj_offxml(tmp_path_factory):
    from openff.toolkit import ForceField
    from openff.units import unit as offunit

    forcefield = ForceField(FORCEFIELDS[0])
    vdw = forcefield.get_parameter_handler("vdW")
    for parameter_id, (sigma, epsilon) in MODIFIED.items():
        parameter = vdw.get_parameter({"id": parameter_id})[0]
        parameter.sigma = sigma * offunit.angstrom
        parameter.epsilon = epsilon * offunit.kilocalorie_per_mole
    path = tmp_path_factory.mktemp("custom_lj") / "lj.offxml"
    forcefield.to_file(str(path))
    return str(path)


def _molecules():
    from openff.toolkit import Molecule

    benzene = Molecule.from_smiles("c1ccccc1")
    benzene.assign_partial_charges("gasteiger")  # does not depend on the conformer
    return benzene, [Molecule.from_smiles("O") for _ in range(N_WATERS)]


def _interchange_system(*offxml):
    """The vacuum system that Interchange builds for benzene and the waters, without fes-ml."""
    from openff.interchange.components.mdconfig import MDConfig
    from openff.toolkit import ForceField, Topology

    from fes_ml.alchemical.strategies.openff_strategy import OpenFFCreationStrategy

    benzene, waters = _molecules()
    interchange = ForceField(*offxml).create_interchange(Topology.from_molecules([benzene, *waters]), charge_from_molecules=[benzene])
    mdconfig = MDConfig()
    for key, value in OpenFFCreationStrategy._MDCONFIG_DICT_VACUUM.items():
        setattr(mdconfig, key, value)
    mdconfig.apply(interchange)
    return interchange.to_openmm_system(combine_nonbonded_forces=True, add_constrained_forces=True)


def _nonbonded(system):
    (force,) = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    return force


def _lj(system):
    """(sigma in nm, epsilon in kJ/mol) of each particle."""
    force = _nonbonded(system)
    return [
        (sigma.value_in_unit(unit.nanometer), epsilon.value_in_unit(unit.kilojoule_per_mole))
        for _, sigma, epsilon in (force.getParticleParameters(i) for i in range(force.getNumParticles()))
    ]


def _reference(original, modified, lambda_value, atoms):
    """The original system, with the ligand-water LJ pairs set to the CustomLJ parameters of ``atoms`` at ``lambda_value``."""
    system = mm.XmlSerializer.clone(original)
    force = _nonbonded(system)
    lj = [
        tuple((1 - lambda_value) * o + lambda_value * m for o, m in zip(orig, mod)) if index in atoms else orig
        for index, (orig, mod) in enumerate(zip(_lj(original), _lj(modified)))
    ]
    charges = [force.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(force.getNumParticles())]
    for i in BENZENE:
        for j in range(len(BENZENE), system.getNumParticles()):
            force.addException(i, j, charges[i] * charges[j], 0.5 * (lj[i][0] + lj[j][0]), (lj[i][1] * lj[j][1]) ** 0.5)
    return system


def _energy(system, positions):
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _states(lambdas, lj_offxml, **options):
    from fes_ml import FES, Group
    from fes_ml.alchemical.strategies.openff_strategy import OpenFFCreationStrategy

    group = Group("default", BENZENE).add("LJSoftCore", [1.0] * len(lambdas)).add("CustomLJ", lambdas, lj_offxml=lj_offxml, **options)
    return FES(restart=False).create_alchemical_states(
        groups=[group],
        strategy_name="openff",
        smiles_ligand="c1ccccc1",
        smiles_solvent="O",
        mdconfig_dict=OpenFFCreationStrategy._MDCONFIG_DICT_VACUUM,
        packmol_kwargs={"number_of_copies": {"solvent": N_WATERS}},
        partial_charges_method="gasteiger",
        forcefields=FORCEFIELDS,
        pressure=None,
        write_pdb=False,
        write_system_xml=False,
    )


def test_custom_lj_interpolates_the_benzene_parameters(lj_offxml):
    original, modified = _interchange_system(*FORCEFIELDS), _interchange_system(lj_offxml)
    # The modified offxml changes the benzene atoms (and the water oxygen), so the test can see it
    assert all(_lj(original)[i] != pytest.approx(_lj(modified)[i]) for i in BENZENE)

    lambdas = [0.0, 0.5, 1.0]
    for lambda_value, state in zip(lambdas, _states(lambdas, lj_offxml)):
        assert state.modifications["CustomLJ:default"] == lambda_value
        positions = state.context.getState(getPositions=True).getPositions()
        expected = _energy(_reference(original, modified, lambda_value, BENZENE), positions)
        assert _energy(state.system, positions) == pytest.approx(expected, abs=1e-6)
        if lambda_value == 0.0:
            assert expected == pytest.approx(_energy(original, positions), abs=1e-6)
        else:
            assert expected != pytest.approx(_energy(original, positions), abs=1e-3)


def test_custom_lj_can_change_the_environment_atoms_only(lj_offxml):
    """With non_alchemical_atoms_only, the water parameters change and the benzene ones stay."""
    original, modified = _interchange_system(*FORCEFIELDS), _interchange_system(lj_offxml)
    (state,) = _states([1.0], lj_offxml, alchemical_atoms_only=False, non_alchemical_atoms_only=True)
    positions = state.context.getState(getPositions=True).getPositions()
    waters = range(len(BENZENE), state.system.getNumParticles())
    expected = _energy(_reference(original, modified, 1.0, waters), positions)
    assert _energy(state.system, positions) == pytest.approx(expected, abs=1e-6)
    assert expected != pytest.approx(_energy(original, positions), abs=1e-3)


def _custom_lj(name="CustomLJ:default"):
    from fes_ml.alchemical.modifications.custom_lj import CustomLJModification

    return CustomLJModification(modification_name=name)


def test_custom_lj_errors():
    system = mm.System()
    system.addParticle(1.0)
    arguments = {"alchemical_atoms": [0], "lambda_value": 0.5, "original_offxml": FORCEFIELDS, "lj_offxml": "x.offxml", "topology_off": None}

    with pytest.raises(ValueError, match="Cannot set both"):
        _custom_lj().apply(system, **arguments, non_alchemical_atoms_only=True)
    with pytest.raises(ValueError, match="no LJSoftCore force found for alchemical group 'default'"):
        _custom_lj().apply(system, **arguments)

    two_groups = _custom_lj("CustomLJ:a")
    two_groups.alchemical_context = AlchemicalContext(
        tuple(GroupModification(ModificationName(f"LJSoftCore:{group}"), 1.0, (index,)) for index, group in enumerate("ab"))
    )
    with pytest.raises(NotImplementedError, match="more than one LJSoftCore group"):
        two_groups.apply(system, **arguments)
