"""
TorchScript modules of the EMLE force (see :mod:`fes_ml.alchemical.modifications.emle_potential`).

They are in their own module, which imports torch, so that fes-ml imports torch only for EMLE.
"""

from typing import List, Optional

import torch

from .emle_potential import HARTREE_TO_KJ_MOL


class _Embedding(torch.nn.Module):
    """``lambda * E_EMLE`` in kJ/mol, from the positions in nm (and the box, if periodic)."""

    ml: torch.Tensor
    mm: torch.Tensor
    atomic_numbers: torch.Tensor
    charges_mm: torch.Tensor

    def __init__(
        self,
        model: torch.nn.Module,
        ml: List[int],
        n_atoms: int,
        atomic_numbers: List[int],
        charges: List[float],
        qm_charge: int,
        cutoff_mode: bool,
    ) -> None:
        super().__init__()
        is_mm = torch.ones(n_atoms, dtype=torch.bool)
        is_mm[torch.tensor(ml, dtype=torch.long)] = False
        self.model = model
        self.register_buffer("ml", torch.tensor(ml, dtype=torch.long))
        self.register_buffer("mm", torch.arange(n_atoms, dtype=torch.long)[is_mm])
        self.register_buffer("atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.long))
        self.register_buffer("charges_mm", torch.tensor(charges, dtype=torch.float32)[is_mm])
        self.qm_charge = int(qm_charge)
        self.cutoff_mode = cutoff_mode
        self.hartree_to_kj_mol = HARTREE_TO_KJ_MOL

    def embedding(self, positions: torch.Tensor, cell: Optional[torch.Tensor], lam: torch.Tensor) -> torch.Tensor:
        # OpenMM's minimiser can evaluate the System on the CPU: compute on the model's
        # device, and give the energy back on the device of the positions
        device = self.ml.device
        xyz = positions.to(device=device, dtype=torch.float32) * 10.0
        if cell is not None:
            cell = cell.to(device=device, dtype=torch.float32) * 10.0
        energies = self.model(
            self.atomic_numbers,
            self.charges_mm,
            xyz[self.ml],
            xyz[self.mm],
            cell=cell,
            qm_charge=self.qm_charge,
            preprocess=self.cutoff_mode and cell is not None,
            use_switching_function=self.cutoff_mode,
        )
        energy = lam.to(device=device, dtype=torch.float32) * energies.sum()
        result: torch.Tensor = (energy.to(torch.float64) * self.hartree_to_kj_mol).to(positions.device)
        return result


class PeriodicEmbedding(_Embedding):
    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        return self.embedding(positions, boxvectors, lam)


class VacuumEmbedding(_Embedding):
    def forward(self, positions: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        return self.embedding(positions, None, lam)
