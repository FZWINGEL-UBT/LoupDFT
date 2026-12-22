"""A LoupDFT calculation (the ``ldft_system`` handle)."""

from __future__ import annotations

import ctypes
import warnings
from typing import Sequence

import numpy as np

from ._lib import check, lib, ptr


# Parameters that shape what the engine builds: they are accepted at construction only (the engine refuses
# them afterwards). Smearing and fixed moment may also change later, but the default number of bands
# allows for them only when known at construction.
BUILD_KEYS = ("ecut", "ecut_rho", "arena_mb", "fft1", "fft2", "fft3", "nbands", "fft_batch", "nspin", "chefsi_degree",
              "band_tile", "projector_tile",
              "symmetry_all_translations", "gemm_emulation", "k_window", "mgga_core_tau", "mgga_alpha_reg",
              "gemm_mantissa_bits", "gemm_emulation_work", "xc", "eigensolver", "precision",
              "tau_gradient_form", "real_gamma", "fp32_ritz", "tail_eig", "dual_grid", "nmr_dual", "nmr_eig",
              "fft_prune", "fft_fused", "sym_orbits", "rho_real_fft", "table_cache", "search_metric",
              "conj_reuse", "tail_metric", "tail_gram", "fft_coop", "tail_rot", "tail_ortho",
              "paw_device", "paw_device_share", "hubbard_projectors", "profile", "smearing", "xc_orbits", "rs_projectors",
              "rs_mask", "nmr", "gpus", "ngpu", "gpu_split", "gpu_split_rows",
              "dipole_correction", "dipole_emaxpos", "dipole_eopreg", "dipole_eamp", "coulomb_truncation",
              "tot_charge", "empty_bands", "fixed_moment", "countercharge_z",
              "solvent_epsilon", "solvent_zmin", "solvent_zmax")
BUILD_PREFIXES = ("hubbard_u:", "hubbard_shell:")


def _empty_bands(value):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or not 0 <= value <= np.iinfo(np.intc).max):
        raise ValueError("empty_bands must be a nonnegative C integer")
    return int(value)


def split_params(params: dict):
    """(parameters for the System constructor, parameters for scf()) of a mixed dictionary."""
    build = {k: v for k, v in params.items() if k in BUILD_KEYS or k.startswith(BUILD_PREFIXES)}
    if build.get("eigensolver") == "streamed" and "mix_history" in params:
        build["mix_history"] = params["mix_history"]
    run = {k: v for k, v in params.items() if k not in build}
    return build, run


class _StreamedShape(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in (
        "npw_pad", "ng", "fft1", "fft2", "fft3", "nbands", "nspin", "nk", "mix_history",
        "band_tile", "projector_tile", "fft_batch", "rho_real_fft", "natoms", "nspecies")]


class _StreamedPlan(ctypes.Structure):
    _terms = ("orbital_bytes", "basis_bytes", "fft_bytes", "fields_bytes", "projector_bytes",
              "mixer_bytes", "scratch_bytes", "guard_bytes")
    _scratch = ("solver_bytes", "potential_bytes", "screening_bytes", "force_bytes")
    _counts = ("ngpu", "gpu", "nproj", "nproj_hubbard", "projector_capacity", "hubbard_capacity")
    _sizes = ("arena_bytes", "requested_arena_bytes", "host_orbital_bytes")
    _fields_ = ([("shape", _StreamedShape)] + [(name, ctypes.c_int) for name in _counts] +
                [(name, ctypes.c_int64) for name in (*_sizes, *_terms, *_scratch, "external_dense_allowance_bytes")])

    def as_dict(self):
        row = {name: getattr(self.shape, name) for name, _ in self.shape._fields_}
        row["fft_dims"] = tuple(row.pop(f"fft{i}") for i in (1, 2, 3))
        row["nfft"] = int(np.prod(row["fft_dims"]))
        for name in (*self._counts, *self._sizes, "external_dense_allowance_bytes"):
            row[name] = getattr(self, name)
        row["breakdown"] = {name: getattr(self, name) for name in self._terms}
        row["scratch"] = {name: getattr(self, name) for name in self._scratch}
        return row


def _memory_summary(ranks):
    # A test may put multiple ranks on one card. The rank reservations then add, not max.
    per_device = ("arena_bytes", "requested_arena_bytes", "external_dense_allowance_bytes", "peer_staging_bytes")
    devices = {}
    for rank, row in enumerate(ranks):
        # Comm::scratch on a staged peer reduction: one chunk on root, two on other
        # ranks. No staging for direct peers; RCCL/NCCL manage their own workspaces.
        n = row["nspin"] * row["nfft"]
        chunk = n * (rank + 1) // len(ranks) - n * rank // len(ranks)
        row["peer_staging_bytes"] = (16 if rank else 8) * chunk if len(ranks) > 1 else 0
        totals = devices.setdefault(row["gpu"], {})
        for key in per_device:
            totals[key] = totals.get(key, 0) + row[key]
    return dict({key: ranks[0][key] for key in (
        "ng", "nfft", "fft_dims", "nbands", "nspin", "natoms", "nspecies", "nproj", "nproj_hubbard",
        "projector_capacity", "hubbard_capacity", "band_tile", "projector_tile", "fft_batch", "mix_history")},
        streamed=True, ranks=ranks, ngpu=len(ranks), nk=sum(r["nk"] for r in ranks),
        npw_pad=max(r["npw_pad"] for r in ranks), host_orbital_bytes=sum(r["host_orbital_bytes"] for r in ranks),
        exclusions="Not measured. Arena guard is reserved, not available to the GPU context, vendor pools, "
                   "collectives, cached devices or extra FFT work areas. External dense allowance (HIP) and "
                   "staged-peer estimates are separate, not guarantees. Host bytes cover orbitals only.",
        **{key: max(t[key] for t in devices.values()) for key in per_device})


def _streamed_int(name, value, minimum=1):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not minimum <= value <= np.iinfo(np.intc).max):
        raise ValueError(f"{name} must be a C integer >= {minimum}")
    return int(value)


def streamed_memory(*, npw_pad, ng, fft_dims, nbands, nspin, nk, atom_species, projectors,
                    ngpu=1, hubbard_projectors=None, mix_history=8, band_tile=64, projector_tile=96,
                    fft_batch=1, rho_real_fft=True):
    """Dimension-only native estimate; prefer System.streamed_memory for actual UPFs and geometry.

    Supply a padded plane-wave count common to all ranks, the density-sphere count ``ng``,
    three FFT lengths, total ``nk`` and per-species projector counts including angular
    multiplicity. ``atom_species`` is the ordered sequence of zero-based species indices.
    No symmetry tables or radial data are assumed; the calculation uses one rank per GPU.
    """
    ngpu = _streamed_int("ngpu", ngpu)
    nk = _streamed_int("nk", nk)
    if nk < ngpu:
        raise ValueError("streamed mode needs at least one k-point per GPU")
    if len(fft_dims) != 3:
        raise ValueError("fft_dims must contain three lengths")
    if hubbard_projectors is None:
        hubbard_projectors = [0] * len(projectors)
    if len(hubbard_projectors) != len(projectors):
        raise ValueError("hubbard_projectors and projectors must have the same number of species")
    arrays = [np.array([_streamed_int(name, x, 0) for x in values], dtype=np.intc)
              for name, values in (("atom_species", atom_species), ("projectors", projectors),
                                   ("hubbard_projectors", hubbard_projectors))]
    values = (npw_pad, ng, *fft_dims, nbands, nspin, nk, mix_history, band_tile, projector_tile,
              fft_batch, int(bool(rho_real_fft)), len(atom_species), len(projectors))
    shape = _StreamedShape(*(_streamed_int(key, value, 0 if key == "rho_real_fft" else 1)
                             for (key, _), value in zip(_StreamedShape._fields_, values)))
    ranks = []
    for rank in range(ngpu):
        shape.nk = nk * (rank + 1) // ngpu - nk * rank // ngpu
        plan = _StreamedPlan()
        check(lib().ldft_streamed_memory_for_shape(ctypes.byref(shape), *map(ptr, arrays), ctypes.byref(plan)))
        plan.gpu, plan.ngpu = rank, ngpu
        ranks.append(plan.as_dict())
    return _memory_summary(ranks)


def band_gap(eigenvalues: np.ndarray, occupations: np.ndarray) -> float:
    """Lowest empty minus highest filled band energy (Ha) over all k-points and spins, when every band is
    either filled or empty (fixed occupations); NaN otherwise (a smearing, or no empty band)."""
    occ = np.asarray(occupations)
    if occ.size == 0:
        return float("nan")
    top = np.abs(occ).max(axis=1, keepdims=True)  # the filling of a full band at each k-point and spin
    empty = np.abs(occ) <= 1e-12 * np.maximum(top, 1e-300)
    full = np.abs(occ - top) <= 1e-12 * np.maximum(top, 1e-300)
    if not np.all(empty | full) or not empty.any() or not full.any():
        return float("nan")
    e = np.asarray(eigenvalues)
    return float(e[empty].min() - e[full].max())


class System:
    """Builds and commits an ``ldft_system``.

    cell: (3, 3) rows are lattice vectors in Bohr. species: UPF paths. atom_species: index per atom.
    frac: (natoms, 3) fractional coordinates. ecut in Hartree. kpts: (nk, 3) fractional, weights sum to 1.
    Further keyword parameters are passed by name (integers, reals, strings), including slab electrostatics
    build-time options ``dipole_correction`` (bool/int, Neugebauer-Scheffler/Bengtsson z-dipole correction),
    ``dipole_emaxpos`` (``"auto"``, ``None``, or float in ``[0, 1)``), ``dipole_eopreg`` (float in ``(0, 1)``),
    ``dipole_eamp`` (external uniform z-field in Ha/Bohr), and ``coulomb_truncation`` (``"none"`` or ``"2d"``,
    Sohier-Calandra-Mauri 2017). Positive ``tot_charge`` removes electrons. A supported slab can have a
    fixed counterelectrode at fractional ``countercharge_z``; ``solvent_epsilon``, ``solvent_zmin`` and
    ``solvent_zmax`` describe a fixed planar dielectric. ``empty_bands`` replaces the automatic band
    margin, not the occupied bands. Supply ``fixed_moment`` at build time for majority-spin sizing.
    """

    def __init__(self, cell, species: Sequence[str], atom_species, frac, ecut: float, kpts=None, weights=None,
                 basis_cell=None, kmesh=None, kshift=(0, 0, 0), symmetry=False, **params):
        self._configure(cell, species, atom_species, frac, ecut, kpts, weights, basis_cell, kmesh, kshift,
                        symmetry, **params)
        check(lib().ldft_system_commit(self._h))

    @classmethod
    def streamed_memory(cls, *args, **params):
        """Plan a streamed System on the host without selecting a GPU or allocating orbitals.

        Accepts the constructor inputs, defaulting to ``eigensolver="streamed"``. Uses the real
        UPFs, symmetry-reduced k mesh and rank-local plane-wave bases. ``arena_bytes`` is the
        largest automatic reservation on one GPU, **not** measured VRAM. ``ranks`` gives
        additive ``breakdown`` terms, alternative ``scratch`` peaks, and the request after any
        ``arena_mb`` override. ``host_orbital_bytes`` sums all k/spin backing stores. Vendor,
        context, collective and extra FFT-plan allocations are outside this estimate.
        """
        params.setdefault("eigensolver", "streamed")
        with cls.__new__(cls) as inputs:
            inputs._configure(*args, **params)
            ranks = []
            while True:
                plan = _StreamedPlan()
                check(lib().ldft_system_streamed_memory(inputs._h, len(ranks), ctypes.byref(plan)))
                ranks.append(plan.as_dict())
                if len(ranks) == plan.ngpu:
                    return _memory_summary(ranks)

    def _configure(self, cell, species, atom_species, frac, ecut, kpts=None, weights=None,
                   basis_cell=None, kmesh=None, kshift=(0, 0, 0), symmetry=False, **params):
        L = lib()
        L.ldft_system_new.restype = ctypes.c_void_p
        self._h = ctypes.c_void_p(L.ldft_system_new())
        if not self._h:
            raise MemoryError("ldft_system_new failed")
        self.cell = np.ascontiguousarray(cell, dtype=np.float64).reshape(3, 3)
        self.species = [str(p) for p in species]
        self.atom_species = np.ascontiguousarray(atom_species, dtype=np.int32)
        self.frac = np.ascontiguousarray(frac, dtype=np.float64).reshape(-1, 3)
        if self.atom_species.shape != (len(self.frac),):
            raise ValueError("atom_species must have one entry per fractional position")
        self.ecut = float(ecut)
        check(L.ldft_system_set_cell(self._h, ptr(self.cell)))
        if basis_cell is not None:
            bc = np.ascontiguousarray(basis_cell, dtype=np.float64).reshape(3, 3)
            check(L.ldft_system_set_basis_cell(self._h, ptr(bc)))
        for p in self.species:
            check(L.ldft_system_add_species(self._h, p.encode()))
        check(L.ldft_system_set_atoms(self._h, len(self.atom_species), ptr(self.atom_species), ptr(self.frac)))
        if kmesh is not None:
            assert kpts is None, "give either kpts or kmesh"
            n = np.ascontiguousarray(kmesh, dtype=np.int32).reshape(3)
            sh = np.ascontiguousarray(kshift, dtype=np.int32).reshape(3)
            check(L.ldft_system_set_kmesh(self._h, ptr(n), ptr(sh), int(bool(symmetry))))
            self.kpts = self.weights = None
        elif kpts is not None:
            self.kpts = np.ascontiguousarray(kpts, dtype=np.float64).reshape(-1, 3)
            self.weights = (np.full(len(self.kpts), 1.0 / len(self.kpts)) if weights is None
                            else np.ascontiguousarray(weights, dtype=np.float64))
            if self.weights.size != len(self.kpts):
                raise ValueError("weights must have one entry per k-point")
            check(L.ldft_system_set_kpoints(self._h, len(self.kpts), ptr(self.kpts), ptr(self.weights)))
        else:
            self.kpts = np.zeros((1, 3))
            self.weights = np.ones(1)
        self.set(ecut=self.ecut, **params)

    def set(self, **params):
        L = lib()
        if "ngpu" in params and "gpus" in params:
            raise ValueError("specify either gpus or ngpu, not both")
        if "empty_bands" in params and params.get("nbands", 0):
            raise ValueError("specify either empty_bands or nbands, not both")
        for key, val in params.items():
            k = key.encode()
            if key == "empty_bands":
                val = _empty_bands(val)
            elif key in ("band_tile", "projector_tile") or (
                    key == "mix_history" and params.get("eigensolver") == "streamed"):
                val = _streamed_int(key, val)
            elif key in ("tot_charge", "fixed_moment", "countercharge_z", "solvent_epsilon",
                         "solvent_zmin", "solvent_zmax"):
                if isinstance(val, (bool, np.bool_, str)) or not np.isfinite(float(val)):
                    raise ValueError(f"{key} must be a finite real number")
                val = float(val)
            elif key == "dipole_emaxpos":
                if val is None:
                    val = "auto"
                elif isinstance(val, bool):
                    raise ValueError("dipole_emaxpos must be 'auto', None, or a real number in [0, 1)")
                elif isinstance(val, str):
                    val = val.lower()
                else:
                    check(L.ldft_system_set_d(self._h, k, ctypes.c_double(float(val))))
                    continue
            elif key == "coulomb_truncation":
                if val is None:
                    val = "none"
                elif isinstance(val, str):
                    val = val.lower()
            elif key in ("dipole_eopreg", "dipole_eamp") and not isinstance(val, (str, bool)):
                check(L.ldft_system_set_d(self._h, k, ctypes.c_double(float(val))))
                continue
            if isinstance(val, str):
                check(L.ldft_system_set_s(self._h, k, val.encode()))
            elif isinstance(val, (bool, int, np.integer)):
                if key == "mix_fcc_repeats" and not 0 <= int(val) <= np.iinfo(np.intc).max:
                    raise ValueError("mix_fcc_repeats must fit a nonnegative C integer")
                check(L.ldft_system_set_i(self._h, k, int(val)))
            else:
                check(L.ldft_system_set_d(self._h, k, ctypes.c_double(float(val))))

    def close(self):
        if getattr(self, "_h", None):
            lib().ldft_system_free(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- introspection ----
    def get_i(self, key: str) -> int:
        v = ctypes.c_int64()
        check(lib().ldft_system_get_i(self._h, key.encode(), ctypes.byref(v)))
        return v.value

    def get_d(self, key: str) -> float:
        v = ctypes.c_double()
        check(lib().ldft_system_get_d(self._h, key.encode(), ctypes.byref(v)))
        return v.value

    def array(self, name: str, dtype, shape, index: int = 0) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        check(lib().ldft_system_get_array(self._h, name.encode(), index, ptr(out), ctypes.c_int64(out.nbytes)))
        return out

    @property
    def gpu_layout(self):
        """Actual backend and rank ownership of k-points or full-width band transforms."""
        backend = self.array("gpu_backend", np.uint8, 16).tobytes().split(b"\0", 1)[0].decode()
        ranks = self.array("gpu_ranks", np.int64, (self.get_i("ngpu"), 3))
        return dict(backend=backend, split="bands" if self.get_i("band_split") else "k",
                    ranks=[dict(gpu=g, first=i, count=n) for g, i, n in ranks.tolist()])

    @property
    def fft_dims(self):
        return (self.get_i("fft1"), self.get_i("fft2"), self.get_i("fft3"))

    @property
    def nk(self):
        return self.get_i("nk")

    @property
    def npw_pad(self):
        return self.get_i("npw_pad")

    @property
    def ng(self):
        return self.get_i("ng")

    def npw(self, ik: int) -> int:
        return self.get_i(f"npw:{ik}")

    def op(self, name: str, inp: np.ndarray, out_dtype, out_shape) -> np.ndarray:
        """Run an operator-level test entry (``ldft_system_test_op``) on host arrays."""
        inp = np.ascontiguousarray(inp)
        out = np.empty(out_shape, dtype=out_dtype)
        check(lib().ldft_system_test_op(self._h, name.encode(), ptr(inp), ctypes.c_int64(inp.nbytes), ptr(out),
                                        ctypes.c_int64(out.nbytes)))
        return out

    @property
    def nfft(self):
        n1, n2, n3 = self.fft_dims
        return n1 * n2 * n3

    @property
    def nspin(self):
        return self._nspin if hasattr(self, "_nspin") else 1

    def potential(self, rho: np.ndarray):
        """Effective potential of rho[nspin, nfft]: (veff[nspin, nfft], dict of energies)."""
        rho = np.ascontiguousarray(rho, dtype=np.float64).reshape(-1, self.nfft)
        ns = rho.shape[0]
        raw = self.op("potential", rho, np.float64, (ns * self.nfft + 4,))
        e = raw[-4:]
        return raw[:-4].reshape(ns, self.nfft), dict(hartree=e[0], xc=e[1], local=e[2], veff_rho=e[3])

    def test_dipole(self, rho: np.ndarray) -> dict:
        """Evaluate the dipole / external-field operator on a frozen density ``rho`` (operator-level test hook).

        Wraps ``ldft_system_test_op(..., "dipole", ...)``.

        Args:
            rho: Electron density array of shape ``(nspin, nfft)`` (or ``(nfft,)`` when ``nspin == 1``,
                or ``(nspin, n1, n2, n3)``), ``float64``, in e/Bohr^3.

        Returns:
            Dictionary with keys:
            - ``"v_saw"``: ``(nfft,)`` sawtooth potential in Ha.
            - ``"forces_dipole"``: ``(natoms, 3)`` ionic field forces in Ha/Bohr.
            - ``"stress_dipole"``: ``(3, 3)`` analytic dipole/field stress in Ha/Bohr^3.
            - ``"e_dipole"``: variational dipole/field energy in Ha.
            - ``"dipole"``: total z-dipole moment in e*Bohr.
            - ``"dipole_el"``: electronic z-dipole moment in e*Bohr.
            - ``"dipole_ion"``: ionic z-dipole moment in e*Bohr.
            - ``"dipole_field"``: compensating dipole electric field in Ha/Bohr.
            - ``"dipole_jump_charge"``: integrated electron charge inside the sawtooth jump region in e.
        """
        nspin = self.get_i("nspin")
        nfft = self.nfft
        nat = len(self.atom_species)
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        if rho.size != nspin * nfft:
            raise ValueError(f"rho has {rho.size} elements, expected nspin * nfft = {nspin * nfft}")
        rho = rho.reshape(nspin, nfft)
        raw = self.op("dipole", rho, np.float64, (nfft + 3 * nat + 15,))
        i1 = nfft
        i2 = i1 + 3 * nat
        i3 = i2 + 9
        sc = raw[i3:]
        return {
            "v_saw": raw[:i1].copy(),
            "forces_dipole": raw[i1:i2].reshape(nat, 3).copy(),
            "stress_dipole": raw[i2:i3].reshape(3, 3).copy(),
            "e_dipole": float(sc[0]),
            "dipole": float(sc[1]),
            "dipole_el": float(sc[2]),
            "dipole_ion": float(sc[3]),
            "dipole_field": float(sc[4]),
            "dipole_jump_charge": float(sc[5]),
        }

    def test_elstat_planar(self, rho: np.ndarray) -> dict:
        """Evaluate planar-averaged electrostatic potential and density on a frozen density ``rho``.

        Wraps ``ldft_system_test_op(..., "elstat_planar", ...)``. Excludes ``v_xc``.

        Args:
            rho: Electron density array of shape ``(nspin, nfft)`` (or ``(nfft,)`` when ``nspin == 1``,
                or ``(nspin, n1, n2, n3)``), ``float64``, in e/Bohr^3.

        Returns:
            Dictionary matching :meth:`planar_potential`:
            - ``"z"``: ``(n3,)`` fractional z coordinates ``np.arange(n3) / n3``.
            - ``"v_elstat"``: ``(n3,)`` planar-averaged ``V_loc + V_H + V_saw`` in Ha.
            - ``"rho"``: ``(n3,)`` planar-averaged total electron density in e/Bohr^3.
        """
        nspin = self.get_i("nspin")
        nfft = self.nfft
        n3 = self.fft_dims[2]
        rho = np.ascontiguousarray(rho, dtype=np.float64)
        if rho.size != nspin * nfft:
            raise ValueError(f"rho has {rho.size} elements, expected nspin * nfft = {nspin * nfft}")
        rho = rho.reshape(nspin, nfft)
        raw = self.op("elstat_planar", rho, np.float64, (2 * n3,))
        return {
            "z": np.arange(n3, dtype=np.float64) / n3,
            "v_elstat": raw[:n3].copy(),
            "rho": raw[n3:].copy(),
        }

    def planar_potential(self) -> dict:
        """Planar-averaged electrostatic potential and charge density along the z-grid of the last SCF state.

        Excludes the exchange-correlation potential ``v_xc`` (matching Quantum ESPRESSO ``plot_num=11``
        and ``work_function.f90``): ``v_elstat = V_loc + V_H + V_saw`` averaged over the ``(n1, n2)``
        in-plane FFT grid.

        Returns:
            Dictionary with 1D ``float64`` arrays of length ``n3 = fft_dims[2]``:
            - ``"z"``: fractional z coordinates ``np.arange(n3) / n3`` in ``[0, 1)``.
            - ``"v_elstat"``: planar-averaged electrostatic potential in Ha.
            - ``"rho"``: planar-averaged total electron density in e/Bohr^3.
        """
        n3 = self.fft_dims[2]
        return {
            "z": np.arange(n3, dtype=np.float64) / n3,
            "v_elstat": self.array("v_elstat_planar", np.float64, (n3,)),
            "rho": self.array("rho_planar", np.float64, (n3,)),
        }

    def scf(self, **params) -> dict:
        """Run the SCF loop (parameters by name, see ``ldft_system_scf``) and return its results.

        In addition to standard energy components, convergence diagnostics, eigenvalues, and occupations,
        the returned dictionary includes slab electrostatics outputs in Hartree atomic units:
        ``e_dipole``, ``dipole``, ``dipole_el``, ``dipole_ion``, ``dipole_field``, ``v_vac_low``,
        ``v_vac_high``, ``work_function_low``, ``work_function_high``, ``dipole_emaxpos``,
        ``dipole_jump_charge``, and ``vacuum_slope`` (``NaN`` where undefined or inactive).
        ``nelec`` and ``tot_charge`` are cell totals. With a fixed counterelectrode,
        ``electron_mu`` is the derivative dF/dN, not the raw ``fermi`` in the cell's gauge.
        """
        if params:
            self.set(**params)
        check(lib().ldft_system_scf(self._h))
        nks = self.get_i("nspin") * self.nk
        nb = self.get_i("nbands")
        res = {k: self.get_d(k) for k in ("energy", "e_band", "e_one", "e_hartree", "e_xc", "e_local", "e_ewald",
                                         "e_hubbard", "e_dipole", "dipole", "dipole_el", "dipole_ion", "dipole_field",
                                         "v_vac_low", "v_vac_high", "work_function_low", "work_function_high",
                                         "dipole_jump_charge", "vacuum_slope", "hubbard_err", "top_occupation",
                                         "smearing_term", "fermi", "fermi_up", "fermi_down", "rho_err", "rho_err_first", "tau_err", "scf_de", "eig_residual", "final_residual", "final_orthonormality",
                                         "magnetization", "abs_magnetization", "e_paw", "e_paw_hartree_ae",
                                         "e_paw_hartree_ps", "e_paw_xc_ae", "e_paw_xc_ps")}
        for key in ("nelec", "tot_charge", "countercharge_z", "v_reference", "electron_mu",
                    "e_countercharge", "e_solvation", "dipole_countercharge"):
            res[key] = self.get_d(key)
        res["countercharge_side"] = self.get_i("countercharge_side")
        res["dipole_emaxpos"] = self.get_d("dipole_emaxpos_used")
        res["converged"] = bool(self.get_i("scf_converged"))
        res["restarted"] = bool(self.get_i("scf_restarted"))  # started from the state before set_positions
        res["waves_extrapolated"] = bool(self.get_i("waves_extrapolated"))  # ... with extrapolated wavefunctions
        res["xl_propagated"] = bool(self.get_i("xl_propagated"))  # ... from the propagated density (restart_xl)
        res["xl_accepted"] = bool(self.get_i("xl_accepted"))  # ... and ended by restart_xl_steps
        res["xl_reset"] = bool(self.get_i("xl_reset"))  # ... or too far off (restart_xl_reset): converged
        res["iterations"] = self.get_i("scf_iterations")
        res["h_applications"] = self.get_i("h_applications")
        res["fp32_iterations"] = self.get_i("fp32_iterations")
        res["repeated_steps"] = self.get_i("repeated_steps")
        res["mix_resets"] = self.get_i("mix_resets")
        res["graph_replays"] = self.get_i("graph_replays")
        res["eig_iter_used"] = self.get_i("eig_iter_used")  # eigensolver iterations per step (eig_iter_slab)
        res["direct_iterations"] = self.get_i("direct_iterations")  # of the iterations: direct_min
        res["start_guess"] = self.get_i("start_guess")
        res["mix_kerker_q0"] = self.get_d("mix_kerker_q0_used")  # the mixing parameters used (automatic resolved)
        res["mix_alpha"] = self.get_d("mix_alpha_used")
        res["mix_diel_local"] = self.get_i("mix_diel_local_used")  # dielectric model: -1 off, 0 uniform, 1 local
        res["mix_diel_eps"] = self.get_d("mix_diel_eps_used")  # its permittivity in the last step (0: off)
        res["eigenvalues"] = self.array("eigenvalues", np.float64, (nks, nb))
        res["occupations"] = self.array("occupations", np.float64, (nks, nb))
        if self.get_i("nspin") == 2:
            # per spin: with a fixed moment the two spins fill to their own levels
            gaps = [band_gap(res["eigenvalues"][h], res["occupations"][h]) for h in (slice(0, self.nk), slice(self.nk, None))]
            gaps = [g for g in gaps if not np.isnan(g)]
            res["gap"] = min(gaps) if gaps else float("nan")
        else:
            res["gap"] = band_gap(res["eigenvalues"], res["occupations"])
        if not res["converged"] and not res["xl_accepted"] and res["gap"] < 0.1 / 27.211386245988:
            warnings.warn(f"the SCF did not converge and the gap between the occupied and the empty bands is "
                          f"{res['gap'] * 27.211386245988:.3f} eV: with fixed occupations the occupied set can switch "
                          f"between steps; use a smearing (smearing='gaussian', smearing_width=...)", RuntimeWarning,
                          stacklevel=2)
        return res

    def hirshfeld(self) -> np.ndarray:
        """Periodic valence Hirshfeld labels ``[natoms, 2]``: charge in e and moment in Bohr magnetons.

        Integrates the spin densities with the same normalized stockholder weights from the UPF pseudo-
        atoms. No core, uniform background, gate or bound solvent charge is assigned to atoms.
        """
        return self.array("hirshfeld", np.float64, (len(self.atom_species), 2))

    def hubbard_occupations(self) -> np.ndarray:
        """DFT+U occupations of the last SCF state: [nspin, natoms, nmax, nmax] (zero blocks without U)."""
        nm = self.get_i("hubbard_nmax")
        return self.array("hubbard_ns", np.float64, (self.get_i("nspin"), len(self.atom_species), nm, nm))

    def label_packed(self, frames, forces: bool = True) -> list:
        """Label several frames (fractional positions [nframes, natoms, 3]) in one packed SCF.

        Returns one dict per frame: energy, converged, iterations and (with forces) forces [natoms, 3].
        """
        fr = np.ascontiguousarray(frames, dtype=np.float64)
        nf, nat = fr.shape[0], len(self.atom_species)
        assert fr.shape == (nf, nat, 3)
        e = np.zeros(nf)
        f = np.zeros((nf, nat, 3))
        conv = np.zeros(nf, dtype=np.int32)
        its = np.zeros(nf, dtype=np.int32)
        check(lib().ldft_system_label_packed(self._h, nf, ptr(fr), 1 if forces else 0, ptr(e), ptr(f), ptr(conv), ptr(its)))
        out = []
        for k in range(nf):
            d = dict(energy=e[k], converged=bool(conv[k]), iterations=int(its[k]))
            if forces:
                d["forces"] = f[k]
            out.append(d)
        return out

    def set_positions(self, frac) -> None:
        """New fractional positions (natoms, 3) of the same atoms in the same cell.

        Basis, transforms and the electronic state stay: the next scf() starts from the wavefunctions and the
        density it has, the density carried along with the atoms (``restarted`` in its result). Raises
        RuntimeError, changing nothing, if a symmetry operation in use does not map the new positions onto
        themselves: those need a new System.
        """
        frac = np.ascontiguousarray(frac, dtype=np.float64).reshape(-1, 3)
        if len(frac) != len(self.atom_species):
            raise ValueError(f"{len(frac)} positions for {len(self.atom_species)} atoms")
        check(lib().ldft_system_set_positions(self._h, ptr(frac)))
        self.frac = frac

    def adopt(self, source: "System"):
        """Before the first scf(): start from the converged state of ``source``, the same atoms in a slightly
        different cell (a step of a cell relaxation). Wavefunctions are carried over by their Miller
        indices, the density and kinetic energy density rebuilt on this grid. Raises RuntimeError if the two
        systems do not fit (atoms, pseudopotentials, bands, spin, Hubbard shells; ultrasoft is not built). With
        DFT+U the Hubbard occupations of the carried wavefunctions start the potential."""
        check(lib().ldft_system_adopt(self._h, source._h))

    def _exchange(self, function, args=(), extra=()) -> dict:
        keys = ("e_x", "e_x_lr", "e_x_sr", "chi", "chi_lr", "chi_sr", "gap") + extra
        values = np.empty(len(keys))
        counts = np.empty(3, dtype=np.int32)
        check(function(self._h, *args, ptr(values), ptr(counts)))
        return {**dict(zip(keys, values.tolist())), **dict(zip(("nocc", "nk", "fft_batch"), counts.tolist()))}

    def exx(self, omega: float = .42) -> dict:
        """Frozen valence exact exchange in Ha per input cell; does not change the SCF.

        Returns e_x, e_x_lr (erf), e_x_sr (erfc), their zero-mode weights chi,
        chi_lr, chi_sr (Ha), indirect gap (Ha), nocc, nk and fft_batch. omega is
        nonnegative in Bohr^-1; zero assigns all exchange to the short range.
        Requires converged spin-paired insulating orbitals with fixed occupations,
        empty bands, norm-conserving pseudopotentials, one GPU, no k windows and
        a full uniform mesh (symmetry=False). No exchange potential or derivatives.
        """
        return self._exchange(lib().ldft_system_exx, (ctypes.c_double(omega),))

    def tenxc_base(self) -> dict:
        """Frozen periodic r2SCAN base energy diagnostic, not a correlated TenXC energy.

        Includes all exx(.42) outputs, unscaled e_x_sr_semilocal and e_c_sr_semilocal,
        and e_base in Ha per input cell. Requires r2SCAN without NLCC or Hubbard U
        in addition to the exx restrictions. Neither the SCF nor its forces change.
        """
        return self._exchange(lib().ldft_system_tenxc_base,
                              extra=("e_x_sr_semilocal", "e_c_sr_semilocal", "e_base"))

    def tenxc(self, *, orbital_space: str = "pw", ncore: int = 0, max_iter: int = 60,
              etol: float = 1.e-10, gtol: float = 1.e-8) -> dict:
        """Restricted periodic TenXC energy (Ha/cell) starting from a converged r²SCAN state.

        Requires the same converged insulator as tenxc_base(), with reciprocal-space
        projectors. All bands enter GKS and target singles. ``ncore`` freezes the
        lowest occupied pseudopotential bands per k in dRPA and OS only.
        The SR components are unscaled except ``e_c_sr_os`` (half full minus LR OS).
        ``e_tot`` includes the target base, rSE, LR dRPA and this OS correction.

        ``orbital_space="pw"`` converges both occupied and retained virtual
        subspaces in the full plane-wave basis (``full_residual`` and
        ``virtual_residual``). ``"bands"`` holds the parent span fixed and
        gates only ``residual`` (the occupied–virtual block). ``outside_residual``
        measures occupied coupling to omitted directions. The residuals are
        max-k Frobenius norms in Ha; ``gtol`` bounds the applicable norms and
        ``etol`` bounds |last_de| per cell. Check nbands, cutoff and mesh convergence.
        Raises on failure. The parent SCF and its forces never change.
        """
        if orbital_space not in ("pw", "bands"):
            raise ValueError("orbital_space must be 'pw' or 'bands'")
        for key, v in (("ncore", ncore), ("max_iter", max_iter)):
            if (isinstance(v, bool) or not isinstance(v, (int, np.integer))
                    or not 0 <= v <= np.iinfo(np.intc).max):
                raise ValueError(f"{key} must fit a nonnegative C integer")
        names = ("e_one", "e_hartree", "e_ewald", "e_x_lr", "e_x_sr",
                 "e_x_sr_semilocal", "e_c_sr_semilocal", "e_scf", "e_base", "e_c_rse",
                 "e_c_drpa", "e_c_os_full", "e_c_os_lr", "e_c_sr_os", "e_tot",
                 "gap", "last_de", "residual", "outside_residual", "full_residual", "virtual_residual")
        sizes = ("iterations", "nk", "nbands", "nocc", "ncore", "ntrans", "nq", "ngmax")
        values = np.empty(len(names))
        counts = np.empty(len(sizes), dtype=np.intc)
        check(lib().ldft_system_tenxc(self._h, int(orbital_space == "bands"), int(ncore), int(max_iter),
                                      ctypes.c_double(etol), ctypes.c_double(gtol), ptr(values), ptr(counts)))
        return {**dict(zip(names, values.tolist())), **dict(zip(sizes, counts.tolist())),
                "orbital_space": orbital_space, "converged": True}

    def rvv10(self, b: float = 10.0, c: float = 0.0093) -> float:
        """Periodic rVV10 nonlocal van der Waals correlation energy (Ha/cell) on the converged SCF density."""
        out = ctypes.c_double(0.0)
        check(lib().ldft_system_rvv10(self._h, ctypes.c_double(b), ctypes.c_double(c), ctypes.byref(out)))
        return float(out.value)

    def tenxc_v4(self, *, orbital_space: str = "pw", ncore: int = 0, max_iter: int = 60,
                 etol: float = 1.e-8, gtol: float = 1.e-6, omega: float = 0.42,
                 sr_x: str = "r2scan_ityh", sr_c: str = "r2scan_drpa",
                 a_lr_scf: float | str = 1.0, a_sr_scf: float = 0.0, a_sr: float = 0.0,
                 c_sr_c: float = 1.0, vtau_floor: float = -0.9,
                 vv10_scale: float = 0.0, vv10_b: float = 10.0, vv10_c: float = 0.0093,
                 nomega: int = 28, pcut_sigma: float = 9.0, ddh_max_iter: int = 3,
                 ddh_init_alpha: float = -1.0, ddh_escape_false_metal: bool = False,
                 include_head_wings: bool = True, include_exx_velocity: bool = True,
                 include_exx_quadrupole: bool = False) -> dict:
        """Periodic TenXC v4/v5 (Ha/cell) with G-space LR-dRPA, exact q->0 head/wings, rVV10,
        collinear spin (nspin=1,2), metallic smearing, NLCC, ITYH SR-r2SCAN exchange,
        SR-r2SCAN or SR-PBE correlation, self-consistent DDH screening, rank-revealing ACE,
        and optional analytical O(1/V_super) LR-EXX q->0 quadrupole finite-size correction.

        ``orbital_space``: ``"pw"`` (full PW GKS), ``"bands"`` (band-space GKS), or ``"frozen"`` (parent + rSE).
        ``sr_c``: ``"r2scan_drpa"`` (default) or ``"pbe_drpa"`` (zero built-in medium-range vdW).
        ``a_lr_scf``: float in [0, 1], ``"ddh"`` (auto 1/eps_inf, 0 for metals; Skone-Govoni-Galli PRB 89, 195112),
        or ``"ddh_global"`` (auto a_sr_scf = a_lr_scf = 1/eps_inf). Target energy always uses exact 100% LR-EXX + rSE.
        ``ddh_init_alpha``: ``< 0`` (default ``-1.0``) probes the parent state for DDH iter 0; ``>= 0`` in ``[0, 1]``
        explicitly seeds DDH iter 0 (e.g. ``0.20`` to escape a false-metal semilocal parent such as cubic LiMn2O4);
        ``<= -1.5`` acts as shorthand for ``ddh_escape_false_metal=True``.
        ``ddh_escape_false_metal``: if True and the iter-0 dielectric probe yields ``0.0`` on an integer-electron
        spin-polarized or multi-species insulator candidate, runs a single ``a_seed = 0.20`` trial step and keeps it
        only if it opens a stable insulating gap (``wp2_tr < 1e-4``), reverting real metals cleanly to ``a = 0.0``.
        ``include_exx_quadrupole``: if True, adds analytical anisotropic Carrier-Rohra-Gorling / Sundararaman-Arias
        O(1/V_super) quadrupole finite-size correction to e_x_lr/e_base/e_tot, continuous across insulators and metals
        (always reported as e_x_lr_quad).
        """
        space_map = {"pw": 0, "bands": 1, "frozen": 2}
        if orbital_space not in space_map:
            raise ValueError("orbital_space must be 'pw', 'bands', or 'frozen'")
        srx_map = {"r2scan": 0, "r2scan_ratio": 0, "r2scan_ityh": 1, "ityh": 1}
        if sr_x not in srx_map:
            raise ValueError("sr_x must be 'r2scan_ityh' or 'r2scan'")
        src_map = {"r2scan_drpa": 0, "r2scan": 0, "pbe_drpa": 1, "pbe": 1}
        if sr_c not in src_map:
            raise ValueError("sr_c must be 'r2scan_drpa' or 'pbe_drpa'")
        if isinstance(a_lr_scf, str):
            ddh_map = {"ddh": -1.0, "ddh_global": -2.0}
            if a_lr_scf not in ddh_map:
                raise ValueError("string a_lr_scf must be 'ddh' or 'ddh_global'")
            a_lr_val = ddh_map[a_lr_scf]
        else:
            a_lr_val = float(a_lr_scf)
            if not (0.0 <= a_lr_val <= 1.0):
                raise ValueError("numeric a_lr_scf must lie in [0, 1]")
        ddh_init_val = float(ddh_init_alpha)
        if not np.isfinite(ddh_init_val) or ddh_init_val > 1.0:
            raise ValueError("ddh_init_alpha must be finite and <= 1.0")
        flags = (
            (1 if include_head_wings else 0)
            | (2 if include_exx_velocity else 0)
            | (4 if include_exx_quadrupole else 0)
            | (8 if ddh_escape_false_metal else 0)
        )
        names = (
            "e_one", "e_hartree", "e_ewald", "e_x_lr", "e_x_sr",
            "e_x_sr_semilocal", "e_c_sr_semilocal", "e_scf", "e_base", "e_c_rse",
            "e_c_drpa_body", "e_c_drpa_head_wings", "e_c_drpa",
            "e_c_rvv10", "e_smearing", "e_tot",
            "gap", "last_de", "residual",
            "eps_inf_x", "eps_inf_y", "eps_inf_z",
            "omega_p2_x", "omega_p2_y", "omega_p2_z",
            "a_lr_scf_used", "e_x_lr_quad",
        )
        sizes = ("iterations", "nk", "nbands", "nspin", "ncore", "nq", "ng_lr_max", "nomega")
        values = np.empty(len(names), dtype=np.float64)
        counts = np.empty(len(sizes), dtype=np.intc)
        check(lib().ldft_system_tenxc_v4(
            self._h, int(space_map[orbital_space]), int(ncore), int(max_iter),
            ctypes.c_double(etol), ctypes.c_double(gtol), ctypes.c_double(omega),
            int(srx_map[sr_x]), int(src_map[sr_c]),
            ctypes.c_double(a_lr_val), ctypes.c_double(a_sr_scf), ctypes.c_double(a_sr), ctypes.c_double(c_sr_c),
            ctypes.c_double(vtau_floor), ctypes.c_double(vv10_scale), ctypes.c_double(vv10_b),
            ctypes.c_double(vv10_c), int(nomega), ctypes.c_double(pcut_sigma), int(ddh_max_iter),
            ctypes.c_double(ddh_init_val), int(flags),
            ptr(values), ptr(counts),
        ))
        res = {**dict(zip(names, values.tolist())), **dict(zip(sizes, counts.tolist())),
               "orbital_space": orbital_space, "sr_x": sr_x, "sr_c": sr_c}
        res["converged"] = (orbital_space == "frozen") or (
            res["residual"] <= gtol and abs(res["last_de"]) <= etol
        )
        res["eps_inf"] = [res["eps_inf_x"], res["eps_inf_y"], res["eps_inf_z"]]
        res["omega_p2"] = [res["omega_p2_x"], res["omega_p2_y"], res["omega_p2_z"]]
        return res

    def tenxc_v5(self, *, orbital_space: str = "bands", ncore: int = 0, max_iter: int = 45,
                 etol: float = 1.e-7, gtol: float = 1.e-5, omega: float = 0.25,
                 sr_x: str = "r2scan_ityh", sr_c: str = "r2scan_drpa",
                 a_lr_scf: float | str = "ddh", a_sr_scf: float = 0.0, a_sr: float = 0.0,
                 c_sr_c: float = 1.0, vtau_floor: float = -0.9,
                 vv10_scale: float = 0.0, vv10_b: float = 10.0, vv10_c: float = 0.0093,
                 nomega: int = 24, pcut_sigma: float = 9.0, ddh_max_iter: int = 3,
                 ddh_init_alpha: float = -1.0, ddh_escape_false_metal: bool = False,
                 include_head_wings: bool = True, include_exx_velocity: bool = True,
                 include_exx_quadrupole: bool = True) -> dict:
        """Blessed Periodic TenXC v5 preset (Ha/cell): zero-parameter dielectric-dependent hybrid
        (DDH, a_lr_scf = 1/eps_inf for insulators, auto 0 for metals; Skone, Govoni & Galli, PRB 89, 195112 (2014))
        with omega = 0.25 Bohr^-1, exact-constraint ITYH SR-r2SCAN exchange, SR-dRPA-r2SCAN correlation
        (or sr_c='pbe_drpa'), universal 100% LR-EXX + semi-canonical rSE + G-space LR-dRPA with exact
        q -> 0 optical head/wings, and exact complete-basis anisotropic O(1/V_super) LR-EXX quadrupole
        finite-size correction (Carrier, Rohra & Gorling, PRB 75, 205126 (2007); Sundararaman & Arias,
        PRB 87, 165122 (2013)).
        """
        return self.tenxc_v4(
            orbital_space=orbital_space, ncore=ncore, max_iter=max_iter, etol=etol, gtol=gtol,
            omega=omega, sr_x=sr_x, sr_c=sr_c, a_lr_scf=a_lr_scf, a_sr_scf=a_sr_scf, a_sr=a_sr,
            c_sr_c=c_sr_c, vtau_floor=vtau_floor, vv10_scale=vv10_scale, vv10_b=vv10_b, vv10_c=vv10_c,
            nomega=nomega, pcut_sigma=pcut_sigma, ddh_max_iter=ddh_max_iter,
            ddh_init_alpha=ddh_init_alpha, ddh_escape_false_metal=ddh_escape_false_metal,
            include_head_wings=include_head_wings, include_exx_velocity=include_exx_velocity,
            include_exx_quadrupole=include_exx_quadrupole,
        )

    def tenxc_v6(self, *, orbital_space: str = "bands", ncore: int = 0, max_iter: int = 45,
                 etol: float = 1.e-7, gtol: float = 1.e-5, omega: float = 0.25,
                 sr_x: str = "r2scan_ityh", sr_c: str = "r2scan_sosex",
                 a_lr_scf: float | str = "ddh", a_sr_scf: float = 0.0, a_sr: float = 0.0,
                 c_sr_c: float = 1.0, vtau_floor: float = -0.9,
                 vv10_scale: float = 0.0, vv10_b: float = 10.0, vv10_c: float = 0.0093,
                 nomega: int = 24, pcut_sigma: float = 9.0, ddh_max_iter: int = 3,
                 ddh_init_alpha: float = -1.0, ddh_escape_false_metal: bool = True,
                 include_head_wings: bool = True, include_exx_velocity: bool = True,
                 include_exx_quadrupole: bool = True,
                 xring: str = "sosex", nomega_xring: int = 16, xring_lr_tol: float = 1.e-7,
                 rse_mode: str = "resum", xring_use_ibz: bool = True, xring_fp64: bool = False,
                 xring_order: str = "auto", response_gpus=None) -> dict:
        """Periodic TenXC v6 (Ha/cell): unifies beyond-dRPA long-range exchange-ring correlation
        (G-space LR-AC-SOSEX / LR-AXK with analytic EX2 + low-rank Delta M_x, TR+IBZ folding,
        exact q -> 0 Lebedev head/wings + p -> 0 dipole head, and optional multi-GPU sharding)
        with exact non-negative UEG short-range correlation complements (``sr_c='r2scan_sosex'``,
        ``'r2scan_axk'``, ``'r2scan_pure'``, ``'r2scan_drpa_damp'``, ``'r2scan_drpa'``,
        ``'pbe_drpa'``, ``'pbe_pure'``), exact resummed ``rSE(inf)`` singles (Ren et al. PRB 88,
        035120 (2013); Klimes et al. JCP 143, 102816 (2015)), and upgraded false-metal DDH escape
        (handling both metallic parents and collapsed-gap traps such as cubic LiMn2O4 and Ge).
        """
        space_map = {"pw": 0, "bands": 1, "frozen": 2}
        if orbital_space not in space_map:
            raise ValueError("orbital_space must be 'pw', 'bands', or 'frozen'")
        srx_map = {"r2scan": 0, "r2scan_ratio": 0, "r2scan_ityh": 1, "ityh": 1}
        if sr_x not in srx_map:
            raise ValueError("sr_x must be 'r2scan_ityh' or 'r2scan'")
        src_map = {
            "r2scan_drpa": 0,
            "pbe_drpa": 1,
            "r2scan": 2,
            "r2scan_pure": 2,
            "r2scan_sosex": 3,
            "r2scan_axk": 4,
            "r2scan_drpa_damp": 5,
            "pbe": 6,
            "pbe_pure": 6,
        }
        if sr_c not in src_map:
            raise ValueError(f"sr_c must be one of {sorted(src_map)}")
        xring_map = {"none": 0, "sosex": 1, "ac_sosex": 1, "axk": 2}
        if xring not in xring_map:
            raise ValueError("xring must be 'none', 'sosex', 'ac_sosex', or 'axk'")
        rse_map = {"legacy": 0, "resum": 1, "resummed": 1, "pt2": 2}
        if rse_mode not in rse_map:
            raise ValueError("rse_mode must be 'resum', 'pt2', or 'legacy'")
        order_map = {"auto": 0, "A": 1, "a": 1, "B": 2, "b": 2}
        if xring_order not in order_map:
            raise ValueError("xring_order must be 'auto', 'A', or 'B'")
        if isinstance(a_lr_scf, str):
            ddh_map = {"ddh": -1.0, "ddh_global": -2.0}
            if a_lr_scf not in ddh_map:
                raise ValueError("string a_lr_scf must be 'ddh' or 'ddh_global'")
            a_lr_val = ddh_map[a_lr_scf]
        else:
            a_lr_val = float(a_lr_scf)
            if not (0.0 <= a_lr_val <= 1.0):
                raise ValueError("numeric a_lr_scf must lie in [0, 1]")
        ddh_init_val = float(ddh_init_alpha)
        if not np.isfinite(ddh_init_val) or ddh_init_val > 1.0:
            raise ValueError("ddh_init_alpha must be finite and <= 1.0")
        flags = (
            (1 if include_head_wings else 0)
            | (2 if include_exx_velocity else 0)
            | (4 if include_exx_quadrupole else 0)
            | (8 if ddh_escape_false_metal else 0)
        )
        xring_flags = (
            (1 if xring_use_ibz else 0)
            | (2 if xring_fp64 else 0)
            | (int(order_map[xring_order]) << 2)
        )
        if response_gpus is None:
            rgpu_arr = np.empty(0, dtype=np.intc)
        else:
            rgpu_arr = np.ascontiguousarray([int(g) for g in response_gpus], dtype=np.intc)
        names = (
            "e_one", "e_hartree", "e_ewald", "e_x_lr", "e_x_sr",
            "e_x_sr_semilocal", "e_c_sr_semilocal", "e_scf", "e_base", "e_c_rse",
            "e_c_drpa_body", "e_c_drpa_head_wings", "e_c_drpa",
            "e_c_rvv10", "e_smearing", "e_tot",
            "gap", "last_de", "residual",
            "eps_inf_x", "eps_inf_y", "eps_inf_z",
            "omega_p2_x", "omega_p2_y", "omega_p2_z",
            "a_lr_scf_used", "e_x_lr_quad",
            "e_c_xring_ex2", "e_c_xring_ho", "e_c_xring",
        )
        sizes = (
            "iterations", "nk", "nbands", "nspin", "ncore", "nq", "ng_lr_max", "nomega",
            "nq_xring", "xring_avg_rank", "xring_flags_used",
        )
        values = np.empty(len(names), dtype=np.float64)
        counts = np.empty(len(sizes), dtype=np.intc)
        check(lib().ldft_system_tenxc_v6(
            self._h, int(space_map[orbital_space]), int(ncore), int(max_iter),
            ctypes.c_double(etol), ctypes.c_double(gtol), ctypes.c_double(omega),
            int(srx_map[sr_x]), int(src_map[sr_c]),
            ctypes.c_double(a_lr_val), ctypes.c_double(a_sr_scf), ctypes.c_double(a_sr), ctypes.c_double(c_sr_c),
            ctypes.c_double(vtau_floor), ctypes.c_double(vv10_scale), ctypes.c_double(vv10_b),
            ctypes.c_double(vv10_c), int(nomega), ctypes.c_double(pcut_sigma), int(ddh_max_iter),
            ctypes.c_double(ddh_init_val), int(flags),
            int(xring_map[xring]), int(nomega_xring), ctypes.c_double(xring_lr_tol),
            int(rse_map[rse_mode]), int(xring_flags),
            int(rgpu_arr.size), ptr(rgpu_arr) if rgpu_arr.size > 0 else ctypes.c_void_p(0),
            ptr(values), ptr(counts),
        ))
        res = {**dict(zip(names, values.tolist())), **dict(zip(sizes, counts.tolist())),
               "orbital_space": orbital_space, "sr_x": sr_x, "sr_c": sr_c,
               "xring": xring, "rse_mode": rse_mode}
        res["converged"] = (orbital_space == "frozen") or (
            res["residual"] <= gtol and abs(res["last_de"]) <= etol
        )
        res["eps_inf"] = [res["eps_inf_x"], res["eps_inf_y"], res["eps_inf_z"]]
        res["omega_p2"] = [res["omega_p2_x"], res["omega_p2_y"], res["omega_p2_z"]]
        res["xring_used_ibz"] = bool(res["xring_flags_used"] & 1)
        res["xring_used_handoff"] = bool(res["xring_flags_used"] & 2)
        res["xring_used_streaming"] = bool(res["xring_flags_used"] & 4)
        return res

    def tenxc_v7(self, **kwargs) -> dict:
        """Periodic TenXC v7.1 (Ha/cell): SEX-1shot (``W_0 = W[r2SCAN]``, zero outer DDH loop)
        + pure LR-only ``LR-ph-Dyson`` (``Full-PGG`` at ``omega_lo=0.45`` default, plus exact-FFT
        ``PGG+UEG(c_s=1.0)``, ``Iso-PGG``, and ``dRPA``) with uniform ``nspin=1/2`` neutral-X
        rALDA flooring + exact resummed ``rSE(inf)`` + optional Periodic ``MR-OS-Ring``.

        Delegates to :func:`loupdft.periodic_tenxc_v7.periodic_tenxc_v7`.
        """
        from .periodic_tenxc_v7 import periodic_tenxc_v7
        return periodic_tenxc_v7(self, **kwargs)

    def tenxc_v7_tm(self, **kwargs) -> dict:
        """Periodic TenXC v7.1-TM preset (Ha/cell): ``SEX-1shot + Full-PGG(0.45) + MR-OS-Ring(2.20, alpha=1.0)``
        for 3d transition-metal cathodes, itinerant magnets, and 3d coordination polymers.

        Delegates to :func:`loupdft.periodic_tenxc_v7.periodic_tenxc_v7_tm`.
        """
        from .periodic_tenxc_v7 import periodic_tenxc_v7_tm
        return periodic_tenxc_v7_tm(self, **kwargs)

    def tenxc_v7_forces_and_stress(self, **kwargs) -> dict:
        """Exact analytic nuclear forces (Ha/Bohr) and Cauchy stress (Ha/Bohr^3) for Periodic TenXC v7
        on converged closed-shell insulating cells (PLAN.md §5.5).

        Delegates to :func:`loupdft.periodic_tenxc_v7.periodic_tenxc_v7_derivatives`.
        """
        from .periodic_tenxc_v7 import periodic_tenxc_v7_derivatives
        return periodic_tenxc_v7_derivatives(self, **kwargs)

    def forces(self) -> dict:
        """Forces (natoms, 3) in Ha/Bohr of the last SCF state, with their terms (no stress is computed)."""
        check(lib().ldft_system_derivatives(self._h, 1, 0))
        return self._force_terms()

    def _force_terms(self) -> dict:
        nat = len(self.atom_species)
        out = {"forces": self.array("forces", np.float64, (nat, 3))}
        for t in ("ewald", "local", "core", "nonlocal", "hubbard", "augmentation", "dipole"):
            out["forces_" + t] = self.array("forces_" + t, np.float64, (nat, 3))
        return out

    def stress(self) -> dict:
        """Stress (3, 3) in Ha/Bohr^3 of the last SCF state, with its terms (no forces are computed)."""
        check(lib().ldft_system_derivatives(self._h, 0, 1))
        return self._stress_terms()

    def _stress_terms(self) -> dict:
        out = {"stress": self.array("stress", np.float64, (3, 3))}
        for t in ("kinetic", "hartree", "local", "xc", "core", "nonlocal", "hubbard", "augmentation", "ewald", "dipole"):
            out["stress_" + t] = self.array("stress_" + t, np.float64, (3, 3))
        return out

    def forces_and_stress(self) -> dict:
        """Forces (natoms, 3) in Ha/Bohr and stress (3, 3) in Ha/Bohr^3 of the last SCF state, with terms.

        One request: the two share their common terms (a quarter to a third less than forces() and stress())."""
        check(lib().ldft_system_derivatives(self._h, 1, 1))
        return {**self._force_terms(), **self._stress_terms()}

    def nmr(self, q: float = 0.01, projector: str = "smooth", cg_tol: float = 1e-7, time_reversal: bool = True,
            eig_tol: float = 0.0) -> dict:
        """NMR shielding tensors (GIPAW, Pickard and Mauri 2001) of the last SCF state, in ppm.

        Norm-conserving, ultrasoft or PAW data sets with GIPAW reconstruction (PAW: paw_as_gipaw), one spin.
        Accepts real Gamma, a full k-mesh (time reversal halves the passes) or a symmetric wedge (kmesh with
        symmetry=True: all passes on the irreducible k-points, tensors symmetrised). Returns total, bare, para, dia,
        and for ultrasoft / PAW sets para_oo (occupied-space part) and para_lq (L_R Q_R term) (natoms, 3, 3; zero for
        norm-conserving ones; bare holds all three currents, as QE-GIPAW prints it), core (natoms,), shape (3, 3)
        (-(8 pi / 3) chi), fsum and the susceptibilities chi_pgv, chi_vgv (3, 3; per volume, Gaussian), and
        iso = trace / 3 of total. `sigma[atom][b][a] = -dB_in,a / dB_b` (field B along b; QE-GIPAW's order).

        Build with nmr=1 to size device memory for the response. At a single k-point a band-split SCF
        distributes the zero-shift velocity columns and then whole nonzero shifts. ``work`` lists the
        velocity columns, shifted k-points, eigen-correction columns (eig_rhs) and accepted Newton
        solves (eig_newton) on each rank in gpu_layout order. With one k-point and a mixed-precision
        warm start, nmr_eig=1 (default) corrects each shifted subspace on its owner. nmr_eig=2
        shares the first correction when time reversal, at least three ranks and workspace allow.
        Both check the residual in double precision and fall back to LOBPCG (nmr_eig=0).
        ``seconds`` covers the native call: eig, cg and current on the rank with the longest response,
        and other (including setup and the final reduction). The ranks share host reconstruction
        tables; table_cache=0 rebuilds them on each call."""
        check(lib().ldft_system_nmr(self._h, ctypes.c_double(q), projector.encode(), ctypes.c_double(cg_tol),
                                    ctypes.c_int(int(time_reversal)), ctypes.c_double(eig_tol)))
        nat = len(self.atom_species)
        out = {t: self.array("nmr_" + t, np.float64, (nat, 3, 3))
               for t in ("total", "bare", "para", "dia", "para_oo", "para_lq")}
        out["core"] = self.array("nmr_core", np.float64, (nat,))
        for t in ("fsum", "chi_pgv", "chi_vgv", "shape"):
            out[t] = self.array("nmr_" + t, np.float64, (3, 3))
        st = self.array("nmr_stats", np.float64, (12,))
        out["cg_iterations"], out["cg_residual"], out["eig_residual"] = int(st[0]), st[1], st[2]
        out["seconds"] = dict(eig=st[3], cg=st[4], current=st[5], other=st[6])
        out["eig_iterations"], out["warm_start"], out["k_chunk"] = int(st[7]), bool(st[8]), int(st[9])
        out["time_reversal"], out["cg_rounds"] = bool(st[10]), int(st[11])
        work = self.array("nmr_work", np.int64, (self.get_i("ngpu"), 2))
        eig = self.array("nmr_eig_work", np.int64, work.shape)
        out["work"] = [dict(zero_rhs=int(z), shifted_k=int(k), eig_rhs=int(rhs), eig_newton=int(done))
                       for (z, k), (rhs, done) in zip(work, eig)]
        out["iso"] = np.trace(out["total"], axis1=1, axis2=2) / 3.0
        return out

    @property
    def kpoints(self):
        """(k-points (nk, 3) fractional, weights (nk,)) of the committed system."""
        nk = self.nk
        return self.array("kpoints", np.float64, (nk, 3)), self.array("kweights", np.float64, (nk,))

    @property
    def symmetry_ops(self):
        """(rotations (nsym, 3, 3) int, translations (nsym, 3)) in fractional coordinates."""
        n = self.get_i("nsym")
        return self.array("sym_rot", np.int32, (n, 3, 3)), self.array("sym_trans", np.float64, (n, 3))

    @property
    def invariant_operations(self):
        """(rotations (n, 3, 3) int, translations (n, 3), atom images (n, natoms)) in fractional coordinates:
        the operations of the crystal at its present positions under which the calculation as discretised
        (FFT grids, k-point mesh) is invariant, whether or not the system uses symmetry. An explicit list of
        k-points other than Gamma alone leaves the identity."""
        n = self.get_i("invariant_nsym")
        nat = len(self.atom_species)
        return (self.array("invariant_rot", np.int32, (n, 3, 3)), self.array("invariant_trans", np.float64, (n, 3)),
                self.array("invariant_map", np.int32, (n, nat)))

    def profile(self) -> str:
        """Wall time per phase (needs the parameter profile=1, at construction or later: setting it starts the
        count again)."""
        L = lib()
        L.ldft_system_profile.restype = ctypes.c_char_p
        return L.ldft_system_profile(self._h).decode()
