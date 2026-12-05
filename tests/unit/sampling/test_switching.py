"""
Non-equilibrium switches (fes_ml.sampling.switching, FES.run_switching) and their estimators (fes_ml.analysis).

The references are independent of the code: the exact free energy of a harmonic oscillator whose
force constant is switched, Crooks' relation on its work distributions, and Gaussian work
distributions whose free energy is known in closed form.
"""

import dataclasses
import json
import os

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from fes_ml import FES, analysis, protocol
from fes_ml.io import output
from fes_ml.sampling import SharedContext, thermal_energy
from fes_ml.sampling.switching import interpolate, run_switches, switching_path

from ..toy_systems import kT as kT_kj_mol, toy_alchemical_state

# A particle in a 3D harmonic well whose force constant (kJ/mol/nm^2) is switched from K0 to K1.
# Z(k) = (2 pi kT / k)^(3/2), so F(K1) - F(K0) = -kT ln(Z(K1) / Z(K0)) = (3/2) kT ln(K1 / K0).
K0, K1 = 1000.0, 2000.0
EXACT_KT = 1.5 * np.log(K1 / K0)
TEMPERATURE = 300.0


def _oscillator_states(platform, lambdas=(0.0, 1.0), offsets=None):
    """
    Windows of the switched oscillator that share one Context.

    The force constant is K0 + lambda_k (K1 - K0). With ``offsets`` (kJ/mol), two more global
    parameters add the constant energy offset_a * lambda_a + offset_b * lambda_b.
    """
    system = mm.System()
    system.addParticle(10.0)
    force = mm.CustomExternalForce("0.5*(k0 + lambda_k*(k1 - k0))*(x^2 + y^2 + z^2) + lambda_a*offset_a + lambda_b*offset_b")
    for name, value in (("lambda_k", 0.0), ("k0", K0), ("k1", K1), ("lambda_a", 0.0), ("lambda_b", 0.0)):
        force.addGlobalParameter(name, value)
    force.addGlobalParameter("offset_a", offsets[0] if offsets else 0.0)
    force.addGlobalParameter("offset_b", offsets[1] if offsets else 0.0)
    force.addParticle(0, [])
    system.addForce(force)
    base = toy_alchemical_state(system, platform, [mm.Vec3(0.0, 0.0, 0.0)] * unit.nanometer, temperature=TEMPERATURE)
    base.integrator.setFriction(10.0 / unit.picosecond)
    shared = SharedContext(base.context)
    states = []
    for value in lambdas:
        parameters = value if isinstance(value, dict) else {"lambda_k": value}
        states.append(dataclasses.replace(base, parameters=dict(parameters), shared=shared, modifications={"Spring": value}))
    shared.activate(states[0])
    return states


@pytest.fixture(scope="module")
def oscillator_works(tmp_path_factory, reference_platform):
    """Forward and reverse works of the oscillator, through FES.run_switching, and the output file."""
    fes = FES(output_prefix=str(tmp_path_factory.mktemp("switching") / "osc"), restart=False)
    fes.alchemical_states = _oscillator_states(reference_platform)
    fes._lambda_schedule = {"Spring": [0.0, 1.0]}
    fes.equilibrate(1000)
    works = fes.run_switching(nswitches=400, nsteps=50, steps_between=500)
    return works, output.switching_file(fes.output_prefix)


# ------------------------------------------------------------------------------------------
# The switched harmonic oscillator
# ------------------------------------------------------------------------------------------


def test_oscillator_free_energy_is_exact(oscillator_works):
    pytest.importorskip("pymbar")
    works, _ = oscillator_works
    result = analysis.neq(works["forward"], works["reverse"], TEMPERATURE)

    assert set(result.estimates) == {"bar", "jarzynski_forward", "jarzynski_reverse"}
    for name, (value, error) in result.estimates.items():
        assert abs(value - EXACT_KT) < 4 * error, name
        assert error < 0.2, name
    # The switches are not reversible: the mean works bound the free energy (second law)
    assert np.mean(works["forward"]) > EXACT_KT > -np.mean(works["reverse"])


def test_oscillator_works_satisfy_crooks(oscillator_works):
    works, _ = oscillator_works
    forward, reverse = np.asarray(works["forward"]), -np.asarray(works["reverse"])
    edges = np.arange(-2.0, 5.0, 0.3)
    n_forward, _ = np.histogram(forward, edges)
    n_reverse, _ = np.histogram(reverse, edges)
    centres = 0.5 * (edges[1:] + edges[:-1])
    both = (n_forward >= 10) & (n_reverse >= 10)
    assert both.sum() >= 4  # the distributions overlap

    # ln P_F(W) - ln P_R(-W) = W - dF, with the counts of each bin
    log_ratio = np.log(n_forward[both] / forward.size) - np.log(n_reverse[both] / reverse.size)
    residual = log_ratio - (centres[both] - EXACT_KT)
    sigma = np.sqrt(1.0 / n_forward[both] + 1.0 / n_reverse[both])
    assert np.mean((residual / sigma) ** 2) < 3.0
    weights = 1.0 / sigma**2
    assert abs(np.sum(weights * residual) / np.sum(weights)) < 3.0 / np.sqrt(np.sum(weights))


def test_works_and_settings_are_written(oscillator_works):
    works, path = oscillator_works
    data = output.read_switching(path)

    np.testing.assert_allclose(data.forward_work, works["forward"])
    np.testing.assert_allclose(data.reverse_work, works["reverse"])
    assert data.nsteps == 50 and data.temperature_K == pytest.approx(TEMPERATURE)
    assert data.lambda_schedule == {"Spring": [0.0, 1.0]}
    assert data.provenance[0]["settings"]["run"]["nswitches"] == 400


def test_work_of_a_known_energy_change(reference_platform):
    # The offsets do not depend on the positions: each switch has the work (2 + 3) kJ/mol, whatever
    # the dynamics. lambda_a switches in the first half and lambda_b in the second.
    path = [{"lambda_a": 0.0, "lambda_b": 0.0}, {"lambda_a": 1.0, "lambda_b": 0.0}, {"lambda_a": 1.0, "lambda_b": 1.0}]
    states = _oscillator_states(reference_platform, lambdas=path, offsets=(2.0, 3.0))
    states[0].simulation.step(100)
    before = states[0].context.getState(getPositions=True).getPositions(asNumpy=True)

    works = run_switches(states[0], switching_path(states), 3, 7, 0, thermal_energy(states[0]))

    np.testing.assert_allclose(works, 5.0 / kT_kj_mol(TEMPERATURE), rtol=1e-10)
    # The switches leave the start state as it was
    after = states[0].context.getState(getPositions=True).getPositions(asNumpy=True)
    np.testing.assert_array_equal(before, after)
    assert states[0].context.getParameter("lambda_b") == 0.0 and states[0].shared.active is states[0]


def test_interpolation_between_windows():
    path = [{"a": 0.0, "b": 0.0}, {"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 1.0}]
    assert interpolate(path, 0.25) == pytest.approx({"a": 0.5, "b": 0.0})
    assert interpolate(path, 0.75) == pytest.approx({"a": 1.0, "b": 0.5})
    assert interpolate(path, 1.0) == pytest.approx({"a": 1.0, "b": 1.0})
    assert interpolate(path[::-1], 0.25) == pytest.approx({"a": 1.0, "b": 0.5})


def test_switching_needs_a_shared_context(tmp_path, reference_platform):
    fes = FES(output_prefix=str(tmp_path / "fes"), restart=False)
    fes.alchemical_states = [dataclasses.replace(state, shared=None, parameters=None) for state in _oscillator_states(reference_platform)]
    with pytest.raises(ValueError, match="shared_context=True"):
        fes.run_switching(1, 1, 0)
    fes.alchemical_states = _oscillator_states(reference_platform)
    with pytest.raises(ValueError, match="directions"):
        fes.run_switching(1, 1, 0, directions=["sideways"])


# ------------------------------------------------------------------------------------------
# Estimators on Gaussian works
# ------------------------------------------------------------------------------------------


def _gaussian_works(rng, delta_f, sigma, n):
    """
    Forward and reverse works that satisfy Crooks' relation for the free energy ``delta_f`` (kT).

    For Gaussian works of variance sigma^2, dF = <W_F> - sigma^2 / 2 = -<W_R> + sigma^2 / 2.
    """
    forward = rng.normal(delta_f + sigma**2 / 2, sigma, n)
    reverse = rng.normal(-delta_f + sigma**2 / 2, sigma, n)
    return forward, reverse


def test_estimators_on_gaussian_works():
    pytest.importorskip("pymbar")
    forward, reverse = _gaussian_works(np.random.default_rng(11), 2.0, 1.5, 100_000)

    result = analysis.neq(forward, reverse, TEMPERATURE)

    for name, (value, error) in result.estimates.items():
        assert abs(value - 2.0) < 4 * error, name
        assert error < 0.05, name


@pytest.mark.parametrize("estimator", ["jarzynski_forward", "jarzynski_reverse", "bar"])
def test_uncertainties_match_the_spread_of_the_estimates(estimator):
    if estimator == "bar":
        pytest.importorskip("pymbar")
    rng = np.random.default_rng(5)
    values, errors = [], []
    for _ in range(300):
        forward, reverse = _gaussian_works(rng, -1.0, 1.0, 200)
        if estimator == "bar":
            value, error = analysis.bar(forward, reverse)
        elif estimator == "jarzynski_forward":
            value, error = analysis.jarzynski(forward)
        else:
            value, error = analysis.jarzynski(reverse)
            value = -value
        values.append(value)
        errors.append(error)

    assert abs(np.mean(values) - (-1.0)) < 4 * np.std(values) / np.sqrt(len(values))
    assert 0.8 < np.std(values) / np.mean(errors) < 1.25


def test_jarzynski_does_not_overflow():
    for shift in (1000.0, -1000.0):
        value, error = analysis.jarzynski([shift, shift + 1.0, shift + 2.0])
        assert value == pytest.approx(shift - np.log((1.0 + np.exp(-1.0) + np.exp(-2.0)) / 3.0), abs=1e-12)
        assert np.isfinite(error)
    value, error = analysis.jarzynski([0.7])
    assert value == 0.7 and np.isnan(error)


def test_result_of_one_direction():
    forward, _ = _gaussian_works(np.random.default_rng(3), 1.0, 0.5, 1000)
    result = analysis.neq(forward, None, TEMPERATURE)

    assert result.estimator == "jarzynski_forward"
    value, _ = analysis.jarzynski(forward)
    assert result.free_energy(unit="kT") == value
    assert result.free_energy() == pytest.approx(value * kT_kj_mol(TEMPERATURE), rel=1e-6)
    assert result.free_energy(unit="kcal/mol") == pytest.approx(value * kT_kj_mol(TEMPERATURE) / 4.184, rel=1e-6)
    summary = json.loads(json.dumps(result.summary()))
    assert summary["n_forward"] == 1000 and summary["n_reverse"] == 0
    assert summary["estimates_kT"]["jarzynski_forward"]["free_energy"] == value
    with pytest.raises(ValueError, match="No 'bar' estimate"):
        result.free_energy("bar")


def test_bad_works_are_refused():
    with pytest.raises(ValueError, match="No works"):
        analysis.neq(None, [], TEMPERATURE)
    with pytest.raises(ValueError, match="not finite"):
        analysis.jarzynski([1.0, np.nan])
    with pytest.raises(ValueError, match="both directions"):
        analysis.bar([1.0], [])


# ------------------------------------------------------------------------------------------
# Protocol files
# ------------------------------------------------------------------------------------------

PROTOCOL = {
    "name": "osc",
    "system": {"strategy": "sire", "topology": "system.prm7", "coordinates": "system.rst7"},
    "alchemical_groups": {"default": {"atoms": [0]}},
    "lambda_schedule": {"Spring": [0.0, 0.5, 1.0]},
    "dynamics": {"temperature": "300 K", "nonbonded": {"method": "none"}, "shared_context": True},
    "sampling": {
        "minimisation": {"max_iterations": 5},
        "production": {"method": "switching", "iterations": 20, "steps_per_iteration": 10},
        "switching": {"steps": 10},
    },
    "output": {"directory": "results"},
}


def _protocol_problems(data):
    with pytest.raises(protocol.ProtocolError) as error:
        protocol.check(data)
    return str(error.value)


def test_switching_protocol_is_checked():
    assert protocol.check(PROTOCOL).data["sampling"]["switching"] == {"steps": 10, "directions": "both"}
    no_steps = json.loads(json.dumps(PROTOCOL))
    no_steps["sampling"]["switching"] = {"directions": "up"}
    no_steps["dynamics"]["shared_context"] = False
    problems = _protocol_problems(no_steps)
    assert "sampling.switching.steps: required by the switching method" in problems
    assert "sampling.switching.directions: use one of" in problems
    assert "dynamics.shared_context: the switching method needs true" in problems
    independent = json.loads(json.dumps(PROTOCOL))
    independent["sampling"]["production"]["method"] = "independent"
    assert "used only by the switching method" in _protocol_problems(independent)
    with_legs = json.loads(json.dumps(PROTOCOL))
    with_legs["legs"] = {"vacuum": None, "water": None}
    assert "legs: the switching method does not combine legs yet" in _protocol_problems(with_legs)


def test_switching_protocol_runs_and_analyses(tmp_path, monkeypatch, reference_platform):
    yaml = pytest.importorskip("yaml")
    pytest.importorskip("pymbar")
    runs = []

    def create(self, **kwargs):
        self.alchemical_states = _oscillator_states(reference_platform, lambdas=(0.0, 0.5, 1.0))
        self._lambda_schedule = kwargs["lambda_schedule"]
        runs.append(kwargs)
        return self.alchemical_states

    monkeypatch.setattr(FES, "create_alchemical_states", create)
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(PROTOCOL))
    proto = protocol.load(str(path))

    result = protocol.run(proto)

    data = output.read_switching(os.path.join(proto.output_dir, "osc_switching.h5"))
    assert data.forward_work.size == data.reverse_work.size == 20
    with open(os.path.join(proto.output_dir, "result.json")) as handle:
        summary = json.load(handle)
    assert summary["estimator"] == "bar" and summary["free_energy_kj_mol"] == pytest.approx(result.free_energy())
    assert dict(protocol.describe(proto))["production"].startswith("20 switches of 10 steps (both)")
    # A rerun finds the switches complete
    protocol.run(proto)
    assert len(runs) == 1
    with pytest.raises(protocol.ProtocolError, match="do not select windows"):
        protocol.run(proto, windows=[0])
