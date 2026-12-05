"""
Torch modules of the ML potentials that fes-ml runs itself as OpenMM torch forces.

An energy module takes the positions of the ML atoms in Angstrom, on its device, and returns
their in vacuo energy in kJ/mol. A wrapper takes the positions of all atoms in nm (and the box)
from OpenMM, and multiplies the energy by lambda if it takes one. They are in their own module,
which imports torch, so that fes-ml imports torch only for them.
"""

from typing import List

import torch

from .emle_potential import HARTREE_TO_KJ_MOL


def whole(xyz: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """
    The atoms put next to the first atom, by the minimum image: the ML region made whole.

    OpenMM's reduced box vectors are lower triangular, so the images are removed along c, then b,
    then a, with no matrix inverse (which a CUDA graph cannot capture).
    """
    delta = xyz - xyz[0]
    delta = delta - torch.outer(torch.round(delta[:, 2] / cell[2, 2]), cell[2])
    delta = delta - torch.outer(torch.round(delta[:, 1] / cell[1, 1]), cell[1])
    delta = delta - torch.outer(torch.round(delta[:, 0] / cell[0, 0]), cell[0])
    return xyz[0] + delta


class TorchANIEnergy(torch.nn.Module):
    """A TorchANI model. TorchANI does not run in a CUDA graph."""

    species: torch.Tensor

    def __init__(self, model: torch.nn.Module, atomic_numbers: List[int]) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("species", torch.tensor([atomic_numbers], dtype=torch.long))
        self.hartree_to_kj_mol = HARTREE_TO_KJ_MOL

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        energy = self.model((self.species, xyz.unsqueeze(0))).energies.sum()
        result: torch.Tensor = energy.to(torch.float64) * self.hartree_to_kj_mol
        return result


class EMLEVacuumEnergy(torch.nn.Module):
    """
    The in vacuo energy of an emle-engine combined model (ANI2xEMLE or MACEEMLE), with no MM atoms.

    With no MM atoms, the model computes only the in vacuo energy, which a CUDA graph can capture
    (with ``dense_aev`` and, for MACE, ``dense_graph``).
    """

    atomic_numbers: torch.Tensor
    no_charges: torch.Tensor
    no_positions: torch.Tensor

    def __init__(self, model: torch.nn.Module, atomic_numbers: List[int]) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.long))
        self.register_buffer("no_charges", torch.zeros(0, dtype=torch.float32))
        self.register_buffer("no_positions", torch.zeros((0, 3), dtype=torch.float32))
        self.hartree_to_kj_mol = HARTREE_TO_KJ_MOL

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        energy = self.model(self.atomic_numbers, self.no_charges, xyz, self.no_positions)[0].sum()
        result: torch.Tensor = energy.to(torch.float64) * self.hartree_to_kj_mol
        return result


class _Positions(torch.nn.Module):
    """Takes the ML atoms from OpenMM's positions (nm), on the device of the energy module."""

    ml: torch.Tensor

    def __init__(self, energy: torch.nn.Module, ml: List[int]) -> None:
        super().__init__()
        self.energy = energy
        self.register_buffer("ml", torch.tensor(ml, dtype=torch.long))

    def ml_positions(self, positions: torch.Tensor) -> torch.Tensor:
        # OpenMM's minimiser can evaluate the System on the CPU: compute on the model's device
        return positions.to(device=self.ml.device, dtype=torch.float32)[self.ml] * 10.0

    def periodic_energy(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        cell = boxvectors.to(device=self.ml.device, dtype=torch.float32) * 10.0
        result: torch.Tensor = self.energy(whole(self.ml_positions(positions), cell))
        return result


class Periodic(_Positions):
    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        return self.periodic_energy(positions, boxvectors).to(positions.device)


class PeriodicScaled(_Positions):
    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        energy: torch.Tensor = self.periodic_energy(positions, boxvectors) * lam.to(device=self.ml.device, dtype=torch.float64)
        return energy.to(positions.device)


class Vacuum(_Positions):
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = self.energy(self.ml_positions(positions)).to(positions.device)
        return result


class VacuumScaled(_Positions):
    def forward(self, positions: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        energy: torch.Tensor = self.energy(self.ml_positions(positions)) * lam.to(device=self.ml.device, dtype=torch.float64)
        return energy.to(positions.device)
