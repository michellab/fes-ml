"""MLPotential names the forces that openmm-ml adds, whatever their type, so that the other ML modifications find them."""

import openmm as mm
import openmm.app as app
import pytest

openmmml = pytest.importorskip("openmmml")

from fes_ml.alchemical.modifications.ml_potential import MLPotentialModification  # noqa: E402


class _PluginImpl(openmmml.mlpotential.MLPotentialImpl):
    """An openmm-ml model that adds a plugin force with its own name, as DeepMD does."""

    def addForces(self, topology, system, atoms, forceGroup, **args):
        force = mm.CustomExternalForce("0")
        force.setName("DeepmdForce")
        force.setForceGroup(forceGroup)
        system.addForce(force)


class _PluginFactory(openmmml.mlpotential.MLPotentialImplFactory):
    def createImpl(self, name, **args):
        return _PluginImpl()


@pytest.mark.parametrize(("group", "expected"), [("default", "TorchForce"), ("ligand", "TorchForce:ligand")])
def test_a_plugin_force_of_openmm_ml_gets_the_name_of_an_ml_force(group, expected):
    openmmml.MLPotential.registerImplFactory("test-plugin", _PluginFactory())
    system = mm.System()
    system.addParticle(12.0)
    topology = app.Topology()
    topology.addAtom("C", app.Element.getBySymbol("C"), topology.addResidue("LIG", topology.addChain()))
    MLPotentialModification(modification_name=f"MLPotential:{group}").apply(system, [0], topology, name="test-plugin")
    assert [force.getName() for force in system.getForces()] == [expected]
