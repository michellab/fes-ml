"""
Torch modules of the forces that fes-ml runs itself: ML potentials and the EMLE embedding.

Each module takes the positions of all atoms in nm from OpenMM, then the box vectors in nm if the
System is periodic, then one tensor per lambda, and returns the energy in kJ/mol on the device of
the positions. OpenMM's minimiser can evaluate the System on the CPU, so the models run on their
own device. The ``forward`` methods differ only in their arguments, which TorchScript needs fixed;
each subclass is one signature. They are in their own module, which imports torch, so that fes-ml
imports torch only for them.
"""

from typing import Any, List, Optional

import torch

HARTREE_TO_KJ_MOL = 2625.4996394798254


def whole(xyz: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """
    Put the atoms next to the first atom, by the minimum image: the ML region made whole.

    OpenMM's reduced box vectors are lower triangular, so the images are removed along c, then b,
    then a, with no matrix inverse (which a CUDA graph cannot capture).

    Parameters
    ----------
    xyz : torch.Tensor
        Positions, shape (N, 3).
    cell : torch.Tensor
        Box vectors as rows, shape (3, 3), in the units of ``xyz``.

    Returns
    -------
    torch.Tensor
        The positions, made whole.
    """
    delta = xyz - xyz[0]
    delta = delta - torch.outer(torch.round(delta[:, 2] / cell[2, 2]), cell[2])
    delta = delta - torch.outer(torch.round(delta[:, 1] / cell[1, 1]), cell[1])
    delta = delta - torch.outer(torch.round(delta[:, 0] / cell[0, 0]), cell[0])
    return xyz[0] + delta


def _angstrom(nm: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Convert positions or box vectors in nm to Angstrom, as float32 on ``device``.

    Parameters
    ----------
    nm : torch.Tensor
        Positions or box vectors in nm.
    device : torch.device
        The device of the result.

    Returns
    -------
    torch.Tensor
        The values in Angstrom, as float32 on ``device``.
    """
    return nm.to(device=device, dtype=torch.float32) * 10.0


# ML potentials: the in vacuo energy of the ML atoms, from their positions in Angstrom


class TorchANIEnergy(torch.nn.Module):
    """
    A TorchANI model. TorchANI does not run in a CUDA graph.

    Parameters
    ----------
    model : torch.nn.Module
        The TorchANI model.
    atomic_numbers : list of int
        The atomic numbers of the ML atoms.
    """

    species: torch.Tensor

    def __init__(self, model: torch.nn.Module, atomic_numbers: List[int]) -> None:
        """Register the model and its buffers (see the class docstring for the parameters)."""
        super().__init__()
        self.model = model
        self.register_buffer("species", torch.tensor([atomic_numbers], dtype=torch.long))
        self.hartree_to_kj_mol = HARTREE_TO_KJ_MOL

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol of the ML atoms at ``xyz`` (Angstrom)."""
        energy = self.model((self.species, xyz.unsqueeze(0))).energies.sum()
        result: torch.Tensor = energy.to(torch.float64) * self.hartree_to_kj_mol
        return result


class EMLEVacuumEnergy(torch.nn.Module):
    """
    The in vacuo energy of an emle-engine combined model (ANI2xEMLE or MACEEMLE), with no MM atoms.

    With no MM atoms, the model computes only the in vacuo energy, which a CUDA graph can capture
    (with ``dense_aev`` and, for MACE, ``dense_graph``).

    Parameters
    ----------
    model : torch.nn.Module
        The emle-engine model.
    atomic_numbers : list of int
        The atomic numbers of the ML atoms.
    """

    atomic_numbers: torch.Tensor
    no_charges: torch.Tensor
    no_positions: torch.Tensor

    def __init__(self, model: torch.nn.Module, atomic_numbers: List[int]) -> None:
        """Register the model and its buffers (see the class docstring for the parameters)."""
        super().__init__()
        self.model = model
        self.register_buffer("atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.long))
        self.register_buffer("no_charges", torch.zeros(0, dtype=torch.float32))
        self.register_buffer("no_positions", torch.zeros((0, 3), dtype=torch.float32))
        self.hartree_to_kj_mol = HARTREE_TO_KJ_MOL

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol of the ML atoms at ``xyz`` (Angstrom)."""
        energy = self.model(self.atomic_numbers, self.no_charges, xyz, self.no_positions)[0].sum()
        result: torch.Tensor = energy.to(torch.float64) * self.hartree_to_kj_mol
        return result


class TorchMDNetEnergy(torch.nn.Module):
    """
    A TorchMD-Net model, such as AceFF, as openmm-ml loads it (with ``static_shapes``).

    The ML region is evaluated without periodic images. Its images are further away than the
    cutoffs of the model in any box that the model accepts (at least twice the cutoff wide).

    Parameters
    ----------
    model : torch.nn.Module
        The TorchMD-Net model, loaded with ``derivative=False``.
    atomic_numbers : torch.Tensor
        The atomic numbers of the ML atoms.
    charge : torch.Tensor
        The total charge of the ML region, shape (1,).
    length_scale : float
        The length unit of the model in nm (0.1 for Angstrom).
    energy_scale : float
        The energy unit of the model in kJ/mol (96.4916 for eV).
    """

    atomic_numbers: torch.Tensor
    charge: torch.Tensor
    batch: torch.Tensor

    # torch.compile (Inductor) of PyTorch 2.10 to 2.12 adds a constant 0.2037 eV to AceFF 2.0's energy;
    # that of PyTorch 2.13 and later does not. With an older PyTorch the model runs uncompiled, in a CUDA graph.
    compile_safe = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 13)

    def __init__(
        self, model: torch.nn.Module, atomic_numbers: torch.Tensor, charge: torch.Tensor, length_scale: float, energy_scale: float
    ) -> None:
        """Register the model and its buffers (see the class docstring for the parameters)."""
        super().__init__()
        self.model = model
        self.register_buffer("atomic_numbers", atomic_numbers.detach().clone().to(torch.long))
        self.register_buffer("charge", charge.detach().clone().to(torch.float32).reshape(1))
        self.register_buffer("batch", torch.zeros_like(self.atomic_numbers))
        self.angstrom_to_model = 0.1 / length_scale
        self.energy_scale = energy_scale

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol of the ML atoms at ``xyz`` (Angstrom)."""
        position = xyz.to(torch.float32) * self.angstrom_to_model
        energy = self.model(self.atomic_numbers, position, self.batch, None, self.charge)[0].sum()
        result: torch.Tensor = energy.to(torch.float64) * self.energy_scale
        return result


class _MemberLayer(torch.nn.Module):
    """
    One linear layer of the networks of one element, for every ensemble member at once.

    Parameters
    ----------
    layers : list of torch.nn.Linear
        The layer of each ensemble member.
    """

    weight: torch.Tensor
    bias: torch.Tensor

    def __init__(self, layers: List[torch.nn.Linear]) -> None:
        """Stack the weights of the members (see the class docstring for the parameters)."""
        super().__init__()
        self.register_buffer("weight", torch.stack([layer.weight.detach().T for layer in layers]).contiguous())
        self.register_buffer("bias", torch.stack([layer.bias.detach() for layer in layers]).unsqueeze(1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the output for ``x``, of shape (members, atoms, features)."""
        return torch.baddbmm(self.bias, x, self.weight)


class _ElementNetworks(torch.nn.Module):
    """
    The networks of one element, for every ensemble member, applied to the atoms of that element.

    The first layer, which has most of the weights, is a single matrix product with the members
    side by side. A batch of a few atoms is then wide enough to use the GPU well.

    Parameters
    ----------
    networks : list of torch.nn.Module
        The TorchANI network of the element of each ensemble member.
    start : int
        The index of the first atom of the element, in the atoms sorted by element.
    count : int
        The number of atoms of the element.
    """

    first_weight: torch.Tensor
    first_bias: torch.Tensor

    def __init__(self, networks: List[Any], start: int, count: int) -> None:
        """Lay out the weights (see the class docstring for the parameters)."""
        super().__init__()
        self.start = start
        self.count = count
        self.members = len(networks)
        first = [network.layers[0] for network in networks]
        self.register_buffer("first_weight", torch.cat([layer.weight.detach().T for layer in first], dim=1).contiguous())
        self.register_buffer("first_bias", torch.cat([layer.bias.detach() for layer in first]))
        hidden = len(networks[0].layers)
        self.layers = torch.nn.ModuleList(
            [_MemberLayer([network.layers[i] for network in networks]) for i in range(1, hidden)]
            + [_MemberLayer([network.final_layer for network in networks])]
        )

    def forward(self, aev: torch.Tensor) -> torch.Tensor:
        """Return the energy in Hartree of the atoms of the element, from all AEVs sorted by element."""
        x = aev.narrow(0, self.start, self.count)
        h = torch.nn.functional.celu(torch.addmm(self.first_bias, x, self.first_weight), alpha=0.1)
        h = h.view(self.count, self.members, -1).transpose(0, 1)
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < last:
                h = torch.nn.functional.celu(h, alpha=0.1)
        return h.sum() / self.members


class ANINetworks(torch.nn.Module):
    """
    The atomic networks of an ANI model, for a fixed molecule, in place of emle-engine's.

    emle-engine evaluates the network of every element for every atom, as one stack of weights.
    For a small molecule the matrix products are then too narrow to use the GPU. This module
    evaluates each element's networks only for the atoms of that element, and takes the same
    arguments, so it replaces ``model._networks`` of an emle-engine ANI2xEMLE model. That makes
    the energy and forces of ANI-2x about 1.5 times faster on a GPU, for the same result.

    Parameters
    ----------
    networks : torch.nn.Module
        TorchANI's atomic networks of the model: an ensemble, or one member.
    element_indices : list of int
        The element index of each ML atom, in TorchANI's order of the elements of the model.
    """

    order: torch.Tensor

    def __init__(self, networks: Any, element_indices: List[int]) -> None:
        """Group the networks by element (see the class docstring for the parameters)."""
        super().__init__()
        if hasattr(networks, "members"):
            members = [networks.members[i] for i in networks.active_members_idxs]
        else:
            members = [networks]
        for member in members:
            for network in member.atomics.values():
                if type(network.activation).__name__ != "TightCELU":
                    raise ValueError("Only ANI networks with CELU activations are supported")
        indices = torch.tensor(element_indices, dtype=torch.long)
        self.register_buffer("order", torch.argsort(indices, stable=True))
        groups = []
        start = 0
        for element in sorted(set(element_indices)):
            count = element_indices.count(element)
            groups.append(_ElementNetworks([list(member.atomics.values())[element] for member in members], start, count))
            start += count
        self.groups = torch.nn.ModuleList(groups)

    def forward(self, elem_idxs: torch.Tensor, aev: torch.Tensor) -> torch.Tensor:
        """
        Return the energy in Hartree, without the self energies, as emle-engine's networks.

        Parameters
        ----------
        elem_idxs : torch.Tensor
            The element indices, of shape (1, atoms). They are those given to the constructor.
        aev : torch.Tensor
            The atomic environment vectors, of shape (1, atoms, features).

        Returns
        -------
        torch.Tensor
            The energy, of shape (1,).
        """
        sorted_aev = aev[0].index_select(0, self.order)
        energy = torch.zeros((), dtype=aev.dtype, device=aev.device)
        for group in self.groups:
            energy = energy + group(sorted_aev)
        return energy.unsqueeze(0)

    @classmethod
    def install(cls, model: Any, atomic_numbers: List[int]) -> None:
        """
        Put the networks of the molecule with ``atomic_numbers`` in an emle-engine ANI2xEMLE ``model``.

        Parameters
        ----------
        model : torch.nn.Module
            An ANI2xEMLE model. Without ``dense_aev`` or ``use_fused_ops`` it runs TorchANI, and
            is left as it is.
        atomic_numbers : list of int
            The atomic numbers of the ML atoms, in the order the model is given them.
        """
        if not model._capturable:
            return
        conversion = model._ani2x._species_converter.conv_tensor.cpu()
        element_indices = [int(conversion[z]) for z in atomic_numbers]
        device = model._elem_idx_map.device
        model._networks = cls(model._ani2x._neural_networks, element_indices).to(device)


class _MLForce(torch.nn.Module):
    """
    An ML energy module as an OpenMM force: takes the ML atoms from all of OpenMM's positions.

    Parameters
    ----------
    energy : torch.nn.Module
        The energy module (:class:`TorchANIEnergy` or :class:`EMLEVacuumEnergy`).
    ml : list of int
        The indices of the ML atoms.
    """

    ml: torch.Tensor

    def __init__(self, energy: torch.nn.Module, ml: List[int]) -> None:
        """Register the energy module and the ML atoms (see the class docstring for the parameters)."""
        super().__init__()
        self.energy = energy
        self.register_buffer("ml", torch.tensor(ml, dtype=torch.long))

    def ml_energy(self, positions: torch.Tensor, boxvectors: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Return the energy in kJ/mol, on the model's device, of the ML atoms.

        Parameters
        ----------
        positions : torch.Tensor
            The positions of all atoms in nm, shape (N, 3).
        boxvectors : torch.Tensor, optional
            The box vectors in nm, shape (3, 3), or None for a non-periodic System. With box
            vectors, the ML region is made whole first.

        Returns
        -------
        torch.Tensor
            The energy of the ML atoms in kJ/mol.
        """
        xyz = _angstrom(positions, self.ml.device)[self.ml]
        if boxvectors is not None:
            xyz = whole(xyz, _angstrom(boxvectors, self.ml.device))
        result: torch.Tensor = self.energy(xyz)
        return result

    def scaled(self, energy: torch.Tensor, lam: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Return ``lam * energy`` on the device of the positions.

        Parameters
        ----------
        energy : torch.Tensor
            The energy in kJ/mol, on the model's device.
        lam : torch.Tensor
            The lambda.
        positions : torch.Tensor
            The positions, whose device the result goes to.

        Returns
        -------
        torch.Tensor
            The scaled energy, as float64.
        """
        return (energy * lam.to(device=self.ml.device, dtype=torch.float64)).to(positions.device)


class Periodic(_MLForce):
    """The energy of the ML atoms in a periodic System."""

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol."""
        return self.ml_energy(positions, boxvectors).to(positions.device)


class PeriodicScaled(_MLForce):
    """The energy of the ML atoms in a periodic System, times lambda."""

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol."""
        return self.scaled(self.ml_energy(positions, boxvectors), lam, positions)


class Vacuum(_MLForce):
    """The energy of the ML atoms in a non-periodic System."""

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol."""
        return self.ml_energy(positions, None).to(positions.device)


class VacuumScaled(_MLForce):
    """The energy of the ML atoms in a non-periodic System, times lambda."""

    def forward(self, positions: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol."""
        return self.scaled(self.ml_energy(positions, None), lam, positions)


# EMLE (see fes_ml.alchemical.modifications.emle_potential)


class _Embedding(torch.nn.Module):
    """
    The EMLE energy in kJ/mol.

    For EMLE alone, the energy is ``lambda_emb * E_EMLE``. For a combined model (ANI2xEMLE or
    MACEEMLE), which also gives the in vacuo energy of the ML atoms, it is
    ``lambda_vac * E_vac + lambda_emb * E_EMLE``. The forward methods of the subclasses take one
    lambda (``lambda_vac`` is then the same lambda, or 1) or two.

    Parameters
    ----------
    model : torch.nn.Module
        The emle-engine model.
    ml : list of int
        The indices of the ML atoms.
    n_atoms : int
        The number of atoms in the System.
    atomic_numbers : list of int
        The atomic numbers of the ML atoms.
    charges : list of float
        The charges of all atoms, in e; those of the MM atoms are used.
    qm_charge : int
        The total charge of the ML region.
    cutoff_mode : bool
        Embed within a cutoff, with a switching function, rather than with all MM atoms.
    with_vacuum : bool, optional, default=False
        Whether the model also gives the in vacuo energy (combined models).
    vacuum_uses_lambda : bool, optional, default=False
        Whether one lambda scales the in vacuo energy too.
    """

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
        with_vacuum: bool = False,
        vacuum_uses_lambda: bool = False,
    ) -> None:
        """Register the model and its buffers (see the class docstring for the parameters)."""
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
        self.with_vacuum = with_vacuum
        self.vacuum_uses_lambda = vacuum_uses_lambda
        self.hartree_to_kj_mol = HARTREE_TO_KJ_MOL

    def energy(
        self, positions: torch.Tensor, cell: Optional[torch.Tensor], lambda_vac: Optional[torch.Tensor], lambda_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Return the energy in kJ/mol, on the device of the positions (nm).

        Parameters
        ----------
        positions : torch.Tensor
            The positions of all atoms in nm, shape (N, 3).
        cell : torch.Tensor, optional
            The box vectors in nm, shape (3, 3), or None for a non-periodic System.
        lambda_vac : torch.Tensor, optional
            The lambda of the in vacuo energy (combined models only). None scales it by 1.
        lambda_emb : torch.Tensor
            The lambda of the EMLE energy.

        Returns
        -------
        torch.Tensor
            The energy in kJ/mol, as float64.
        """
        device = self.ml.device
        xyz = _angstrom(positions, device)
        if cell is not None:
            cell = _angstrom(cell, device)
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
        lambda_emb = lambda_emb.to(device=device, dtype=torch.float32)
        if self.with_vacuum:
            energy = lambda_emb * (energies[1] + energies[2])
            if lambda_vac is None:
                energy = energy + energies[0]
            else:
                energy = energy + lambda_vac.to(device=device, dtype=torch.float32) * energies[0]
        else:
            energy = lambda_emb * energies.sum()
        result: torch.Tensor = (energy.to(torch.float64) * self.hartree_to_kj_mol).to(positions.device)
        return result

    def one_lambda(self, positions: torch.Tensor, cell: Optional[torch.Tensor], lam: torch.Tensor) -> torch.Tensor:
        """
        Return the energy in kJ/mol with one lambda.

        Parameters
        ----------
        positions : torch.Tensor
            The positions of all atoms in nm, shape (N, 3).
        cell : torch.Tensor, optional
            The box vectors in nm, or None for a non-periodic System.
        lam : torch.Tensor
            The lambda of the EMLE energy, and of the in vacuo energy if ``vacuum_uses_lambda``.

        Returns
        -------
        torch.Tensor
            The energy in kJ/mol.
        """
        if self.vacuum_uses_lambda:
            return self.energy(positions, cell, lam, lam)
        return self.energy(positions, cell, None, lam)


class PeriodicEmbedding(_Embedding):
    """EMLE in a periodic System, with one lambda."""

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol."""
        return self.one_lambda(positions, boxvectors, lam)


class VacuumEmbedding(_Embedding):
    """EMLE in a non-periodic System, with one lambda."""

    def forward(self, positions: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol."""
        return self.one_lambda(positions, None, lam)


class PeriodicCombined(_Embedding):
    """A combined model in a periodic System, with a lambda for each energy."""

    def forward(self, positions: torch.Tensor, boxvectors: torch.Tensor, lambda_vac: torch.Tensor, lambda_emb: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol."""
        return self.energy(positions, boxvectors, lambda_vac, lambda_emb)


class VacuumCombined(_Embedding):
    """A combined model in a non-periodic System, with a lambda for each energy."""

    def forward(self, positions: torch.Tensor, lambda_vac: torch.Tensor, lambda_emb: torch.Tensor) -> torch.Tensor:
        """Return the energy in kJ/mol."""
        return self.energy(positions, None, lambda_vac, lambda_emb)


class VdWEmbedding(torch.nn.Module):
    """
    An emle-engine model with a van der Waals energy between the ML and MM atoms added to its
    embedding energy.

    The energy (Hartree) of ``vdw`` is added to the last component of the model's energies, the
    induction energy, so that the embedding modules above scale it with the lambda of the EMLE
    embedding, as the static and induction energies.

    For an EMLE or ANI2xEMLE model whose EMLE has ``set_vdw`` (emle-engine with the van der Waals
    energy in ``EMLE.forward``), ``vdw`` is installed in it and computed from the same TensorNet
    pass and Thole matrix as the embedding, as a third EMLE component; otherwise ``vdw`` is called
    on its own, with a second TensorNet pass.

    Parameters
    ----------
    model : torch.nn.Module
        The emle-engine model (EMLE, ANI2xEMLE or MACEEMLE).
    vdw : torch.nn.Module
        The van der Waals energy, called with the ML and MM positions (Angstrom) and the box
        vectors (Angstrom, or None), such as ``emle.models.ContMieXDM``.
    """

    def __init__(self, model: torch.nn.Module, vdw: torch.nn.Module) -> None:
        """Register the two modules (see the class docstring for the parameters)."""
        super().__init__()
        self.model = model
        self.vdw = vdw
        emle = getattr(model, "_emle", model)
        self.shared = type(model).__name__ in ("EMLE", "ANI2xEMLE") and hasattr(emle, "set_vdw") and hasattr(vdw, "energy_from")
        if self.shared:
            emle.set_vdw(vdw)

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        charges_mm: torch.Tensor,
        xyz_qm: torch.Tensor,
        xyz_mm: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
        qm_charge: int = 0,
        preprocess: bool = False,
        use_switching_function: bool = False,
    ) -> torch.Tensor:
        """Return the energies of the model, with the van der Waals energy in the last one (Hartree)."""
        energies = self.model(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell=cell,
            qm_charge=qm_charge,
            preprocess=preprocess,
            use_switching_function=use_switching_function,
        )
        last = energies.shape[0] - 1
        if self.shared:
            # The van der Waals energy is the last component: fold it into the induction one
            return torch.cat([energies[: last - 1], energies[last - 1 : last] + energies[last:]])
        vdw = self.vdw(xyz_qm, xyz_mm, cell).to(energies.dtype)
        return torch.cat([energies[:last], energies[last:] + vdw.reshape(1)])
