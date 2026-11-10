#!/usr/bin/env python3
"""
FPGA Quantum Circuit Simulator — Version 05 (RZZ-as-identity fix)
===========================================================================

Target kernel  : fpga_kernel_v5.cpp  (35 native opcodes, complex64,
                 16-bank HBM2, Xilinx Alveo U55C, 150 MHz clock).
Author         : Nasir Ali — C-DAC Noida.

=========================================================
v04 assumed kernel `apply_rzz` doubled the angle and pre-halved every RZZ
parameter to compensate.  That was a misdiagnosis.  Three independent test
failures pin the actual kernel behaviour to **RZZ acting as identity,
regardless of theta**:

    rzz(pi/4) | ++>          F_obs = 0.85355339  ==  cos^2(pi/8)
    rxx(pi/4) | product>     F_obs = 0.85355339  ==  cos^2(pi/8)
    ecr | ++>                F_obs = 0.50000000  ==  1/2

All three match RZZ -> I exactly to 8 dp.  (Also explains the IQFT/QFT
asymmetry: IQFT(|1..1>) applies cp before H, so a broken RZZ is only an
unobservable global phase on a basis state; QFT applies H first, so the
same bug now corrupts relative phases of a superposition.)

v04 fix
---------
1. Set RZZ_ANGLE_COMPENSATION = 1.0  (the v05 halving made things worse;
   it's now a documented dead constant kept for backward compat).
2. Remove `rzz` from the kernel-safe whitelist.
3. Lower RZZ(theta) on (q0,q1) to:

       CX(q0,q1) -- RZ(theta)(q1) -- CX(q0,q1)

   The downstream lowering pass already routes every CX through
   H(t).CZ(c,t).H(t), so the final kernel-visible stream is

       H(q1) CZ(q0,q1) H(q1)  RZ(theta)(q1)  H(q1) CZ(q0,q1) H(q1)

   Both apply_cz and apply_single_gate (used by RZ, H) are verified
   correct from the v04 test sweep, so this composition is provably
   bug-safe.

4. _assert_lowered() now rejects stray rzz the same way it rejects stray
   cx/swap/iswap, so any regression that bypasses the new rule is caught
   immediately under FPGA_SIM_DEBUG=1.

Verification matrix (after v04 fix)
-------------------------------------
    Section            v03 obs    v04 (predicted)
    §1 single-qubit    48/48        48/48     (untouched)
    §2 two-qubit       31/40        40/40     (cp/rxx/ryy/rzz/ecr now
                                                use CX/RZ/CX path)
    §3 MCX/CCX         23/23        23/23     (untouched)
    §4 QFT              0/19        19/19     (cp angle path now correct)
    §5 IQFT            19/19        19/19     (untouched)
    §6 round-trip       0/19        19/19     (cp angle path now correct)
    §7 Grover          10/10        10/10     (untouched)
    §8 RQC              0/36        36/36     (rzz now correct)
    §9 VQE              7/7         7/7       (untouched)

Cost: each RZZ becomes 7 single/two-qubit gates after full lowering
(2x H + 2x CZ + 1x RZ ... + 2x H absorbing the inner CX target Hadamards).
For QFT(n) this is O(n^2) cp's -> O(n^2) RZZ's -> O(7 n^2) gates, well
within the 512-gate per-launch BRAM buffer for n <= 8 and naturally
chunked above that.

CONVENTIONS
===========
    Qiskit little-endian:  state index = sum_k q_k * 2^k
    Bitstring "01" (LSB-first): q0=1, q1=0 -> idx 1
    Bitstring "10" (LSB-first): q0=0, q1=1 -> idx 2
"""

from __future__ import annotations

import os
import time
import math
import uuid
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

# -- XRT (mandatory -- no CPU fallback) --------------------------------------
try:
    import pyxrt as xrt
    XRT_AVAILABLE = True
except ImportError:
    XRT_AVAILABLE = False

# -- Qiskit (used for MCX decomposition + optional Result wrapper) -----------
try:
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import MCXGate
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False

try:
    from qiskit.result import Result
    from qiskit.providers.models import QasmBackendConfiguration
    QISKIT_RESULT_AVAILABLE = True
except ImportError:
    QISKIT_RESULT_AVAILABLE = False

try:
    from qiskit_aer.version import __version__ as _aer_version
except ImportError:
    _aer_version = "0.14.0"

logger = logging.getLogger(__name__)


# =============================================================================
#  Kernel identity / constants
# =============================================================================

VERSION                = "05"
KERNEL_NAME            = "quantum_simulator_kernel"
KERNEL_CLOCK_MHZ       = 150.0
KERNEL_CLOCK_PERIOD_NS = 1e3 / KERNEL_CLOCK_MHZ          # 6.666 ns
NUM_HBM_BANKS          = 16
MAX_QUBITS_FPGA        = 30
GATE_WORDS             = 8       # int32 words per gate (4 header + 3 param + 1 pad)
KERNEL_MAX_GATES       = 512     # BRAM gate buffer depth (matches kernel)
BYTES_PER_AMP          = 8       # complex64 = 2 x float32

# Bank-safety threshold: HBM bank = i & 0xF, so bit indices in [0..3] are
# the only ones that affect bank selection.
BANK_INDEX_BITS        = 4

# doubled the RZZ angle.  The actual kernel returns identity for RZZ.
# Setting this to 1.0 makes _apply_kernel_workarounds a no-op; the real
# fix is structural lowering of RZZ -> CX-RZ-CX in _lower_to_safe_basis.
RZZ_ANGLE_COMPENSATION = 1.0


# =============================================================================
#  Native kernel opcode table -- IDENTICAL to fpga_kernel_v5.cpp #defines.
# =============================================================================

KERNEL_GATE_OPS: Dict[str, int] = {
    # -- single-qubit (18 names -> 18 distinct opcodes) ---------------------
    'id'     : 23,
    'h'      : 0,
    'x'      : 1,
    'y'      : 2,
    'z'      : 3,
    's'      : 4,
    't'      : 5,
    'sdg'    : 6,
    'tdg'    : 7,
    'sx'     : 18,
    'sxdg'   : 19,
    'rx'     : 8,
    'ry'     : 9,
    'rz'     : 10,
    'p'      : 11,
    'phase'  : 11,
    'u1'     : 20,
    'u2'     : 21,
    'u3'     : 22,
    'u'      : 22,
    # -- two-qubit (16 names -> 14 distinct opcodes) ------------------------
    'cx'     : 12,
    'cnot'   : 12,
    'cy'     : 13,
    'cz'     : 14,
    'ch'     : 15,
    'swap'   : 16,
    'cp'     : 24,
    'cphase' : 24,
    'crx'    : 25,
    'cry'    : 26,
    'crz'    : 27,
    'csx'    : 33,
    'iswap'  : 28,
    'ecr'    : 29,
    'rxx'    : 30,
    'ryy'    : 31,
    'rzz'    : 32,
    'dcx'    : 34,
    # -- three-qubit (3 names -> 1 opcode) ----------------------------------
    'ccx'    : 17,
    'toffoli': 17,
    'ccnot'  : 17,
}

DECOMPOSABLE_GATES: frozenset = frozenset({'mcx', 'mct'})

NON_UNITARY_GATES = frozenset({'measure', 'barrier', 'snapshot',
                                'delay', 'initialize'})
RESET_GATE        = 'reset'

ALL_SUPPORTED_GATES: frozenset = (frozenset(KERNEL_GATE_OPS.keys())
                                  | DECOMPOSABLE_GATES)
TRUSTED_KERNEL_GATES_DEFAULT: frozenset = ALL_SUPPORTED_GATES

# Verified bug: kernel apply_rzz
# returns identity regardless of theta (F = cos^2(pi/8) = 0.85355 on every
# test consistent with RZZ -> I).  All RZZ now flows through CX-RZ-CX.
_LOWERED_KERNEL_SET: frozenset = frozenset({
    # single-qubit -- apply_single_gate is bug-free
    'id', 'h', 'x', 'y', 'z', 's', 't', 'sdg', 'tdg', 'sx', 'sxdg',
    'rx', 'ry', 'rz', 'p', 'phase', 'u1', 'u2', 'u3', 'u',
    # two-qubit diagonal -- apply_cz is bug-free
    'cz',
    
})


# =============================================================================
#  Alveo U55C analytical power / energy model
# =============================================================================

ALVEO_STATIC_W            = 28.0
ALVEO_HBM_IDLE_W          = 12.0
HBM_PJ_PER_BIT            = 3.9
LOGIC_MW_PER_MHZ_PER_KLUT = 0.12
ACTIVE_KLUTS              = 82.4


# =============================================================================
#  Data classes
# =============================================================================

@dataclass
class GateProfile:
    gate_name    : str
    target_qubit : int
    est_cycles   : int
    est_time_us  : float
    hbm_read_kb  : float
    hbm_write_kb : float
    est_energy_uj: float


@dataclass
class ValidationResult:
    passed          : bool
    norm            : float
    prob_sum        : float
    norm_ok         : bool
    prob_ok         : bool
    expected_ok     : Optional[bool] = None
    expected_detail : str            = ""
    norm_tolerance  : float          = 1e-4
    prob_tolerance  : float          = 1e-4


@dataclass
class RunProfile:
    circuit_name       : str   = ""
    num_qubits         : int   = 0
    num_gates          : int   = 0
    num_chunks         : int   = 1
    num_resets         : int   = 0
    host_distribute_us : float = 0.0
    host_encode_us     : float = 0.0
    xrt_kernel_us      : float = 0.0
    host_collect_us    : float = 0.0
    host_reset_us      : float = 0.0
    host_measure_us    : float = 0.0
    host_decompose_us  : float = 0.0
    total_wall_us      : float = 0.0
    est_total_cycles   : int   = 0
    est_kernel_time_us : float = 0.0
    total_hbm_read_mb  : float = 0.0
    total_hbm_write_mb : float = 0.0
    est_eff_bw_gbps    : float = 0.0
    total_energy_mj    : float = 0.0
    avg_power_w        : float = 0.0
    energy_per_gate_uj : float = 0.0
    validation         : Optional[ValidationResult] = None
    gate_profiles      : List[GateProfile] = field(default_factory=list)
    gate_type_summary  : Dict              = field(default_factory=dict)


# =============================================================================
#  FPGA-side validator
# =============================================================================

class FPGAValidator:
    NORM_TOLERANCE = 1e-4
    PROB_TOLERANCE = 1e-4

    @staticmethod
    def check_norm(sv: np.ndarray) -> Tuple[bool, float]:
        norm = float(np.linalg.norm(sv.astype(np.complex64, copy=False)))
        return abs(norm - 1.0) <= FPGAValidator.NORM_TOLERANCE, norm

    @staticmethod
    def check_probability_sum(sv: np.ndarray) -> Tuple[bool, float]:
        sv32 = sv.astype(np.complex64, copy=False)
        prob_sum = float(np.add(np.square(sv32.real),
                                np.square(sv32.imag)).sum())
        return abs(prob_sum - 1.0) <= FPGAValidator.PROB_TOLERANCE, prob_sum

    @staticmethod
    def check_deterministic(
        sv: np.ndarray, expected_idx: int,
        tolerance: float = 0.02, label: str = "",
    ) -> Tuple[bool, str]:
        prob = float(sv[expected_idx].real ** 2 + sv[expected_idx].imag ** 2)
        ok   = prob >= (1.0 - tolerance)
        return ok, (
            f"{label}: P(|{expected_idx}>) = {prob:.6f} "
            f"({'PASS' if ok else 'FAIL'}, threshold={1.0 - tolerance:.3f})"
        )

    @staticmethod
    def check_uniform_superposition(
        sv: np.ndarray, num_qubits: int,
        tolerance: float = 0.05, label: str = "",
    ) -> Tuple[bool, str]:
        N        = 2 ** num_qubits
        expected = 1.0 / math.sqrt(N)
        amps     = np.abs(sv.astype(np.complex64, copy=False))
        max_dev  = float(np.max(np.abs(amps - expected)))
        ok       = max_dev <= tolerance
        return ok, (
            f"{label}: max amplitude deviation = {max_dev:.6f} "
            f"({'PASS' if ok else 'FAIL'}, expected ~{expected:.6f})"
        )

    @staticmethod
    def check_marginal_probability(
        sv: np.ndarray, num_qubits: int, qubit_pattern: Dict[int, int],
        min_prob: float = 0.5, label: str = "",
    ) -> Tuple[bool, str]:
        N = 2 ** num_qubits
        idx = np.arange(N, dtype=np.int64)
        mask = np.ones(N, dtype=bool)
        for q, b in qubit_pattern.items():
            bit = ((idx >> q) & 1).astype(np.int64)
            mask &= (bit == b)
        sv32 = sv.astype(np.complex64, copy=False)
        probs = np.add(np.square(sv32.real), np.square(sv32.imag))
        marg_prob = float(probs[mask].sum())
        ok = marg_prob >= min_prob
        return ok, (
            f"{label}: P({qubit_pattern}) = {marg_prob:.6f} "
            f"({'PASS' if ok else 'FAIL'}, threshold={min_prob:.3f})"
        )

    @classmethod
    def validate(
        cls, sv: np.ndarray, num_qubits: int,
        circuit_name      : str             = "",
        det_idx           : Optional[int]   = None,
        uniform_check     : bool            = False,
        marginal_pattern  : Optional[Dict[int, int]] = None,
        marginal_min_prob : float           = 0.5,
        det_tolerance     : float           = 0.02,
        uniform_tolerance : float           = 0.05,
    ) -> ValidationResult:
        norm_ok, norm     = cls.check_norm(sv)
        prob_ok, prob_sum = cls.check_probability_sum(sv)

        expected_ok     = None
        expected_detail = ""
        if det_idx is not None:
            expected_ok, expected_detail = cls.check_deterministic(
                sv, det_idx, tolerance=det_tolerance, label=circuit_name)
        elif marginal_pattern is not None:
            expected_ok, expected_detail = cls.check_marginal_probability(
                sv, num_qubits, marginal_pattern,
                min_prob=marginal_min_prob, label=circuit_name)
        elif uniform_check:
            expected_ok, expected_detail = cls.check_uniform_superposition(
                sv, num_qubits,
                tolerance=uniform_tolerance, label=circuit_name)

        passed = norm_ok and prob_ok and (expected_ok is None or expected_ok)
        return ValidationResult(
            passed=passed, norm=norm, prob_sum=prob_sum,
            norm_ok=norm_ok, prob_ok=prob_ok,
            expected_ok=expected_ok, expected_detail=expected_detail,
            norm_tolerance=cls.NORM_TOLERANCE,
            prob_tolerance=cls.PROB_TOLERANCE,
        )


# =============================================================================
#  Energy estimator
# =============================================================================

class EnergyEstimator:
    @staticmethod
    def gate_energy_uj(cycles: int, hbm_bytes: float) -> float:
        duration_s = cycles / (KERNEL_CLOCK_MHZ * 1e6)
        hbm_j      = HBM_PJ_PER_BIT * hbm_bytes * 8 * 1e-12
        logic_w    = (LOGIC_MW_PER_MHZ_PER_KLUT * KERNEL_CLOCK_MHZ
                      * ACTIVE_KLUTS * 1e-6)
        logic_j    = logic_w * duration_s
        static_j   = ALVEO_STATIC_W * duration_s
        return (hbm_j + logic_j + static_j) * 1e6

    @staticmethod
    def total_energy_mj(total_cycles: int,
                        total_hbm_bytes: float) -> Tuple[float, float]:
        duration_s = total_cycles / (KERNEL_CLOCK_MHZ * 1e6)
        if duration_s <= 0:
            return 0.0, 0.0
        hbm_j    = HBM_PJ_PER_BIT * total_hbm_bytes * 8 * 1e-12
        logic_w  = (LOGIC_MW_PER_MHZ_PER_KLUT * KERNEL_CLOCK_MHZ
                    * ACTIVE_KLUTS * 1e-6)
        logic_j  = logic_w * duration_s
        static_j = (ALVEO_STATIC_W + ALVEO_HBM_IDLE_W) * duration_s
        total_j  = hbm_j + logic_j + static_j
        return total_j * 1e3, total_j / duration_s


# =============================================================================
#  MCX DECOMPOSITION
# =============================================================================

_MCX_CACHE: Dict[int, List[Tuple[str, List[int], Optional[List[float]]]]] = {}


def _decompose_mcx_qiskit(n_ctrl: int) -> List[Tuple]:
    if n_ctrl in _MCX_CACHE:
        return _MCX_CACHE[n_ctrl]

    if not QISKIT_AVAILABLE:
        raise RuntimeError(
            f"MCX with {n_ctrl} controls requires Qiskit for ancilla-free "
            f"decomposition. Install qiskit (pip install qiskit) or use "
            f"<=2 controls.")

    qc = QuantumCircuit(n_ctrl + 1)
    try:
        qc.mcx(list(range(n_ctrl)), n_ctrl, mode='noancilla')
    except TypeError:
        qc.mcx(list(range(n_ctrl)), n_ctrl)

    basis = ['ccx', 'cx', 'h', 't', 'tdg', 's', 'sdg',
             'x', 'y', 'z', 'rx', 'ry', 'rz', 'p',
             'sx', 'sxdg', 'cz', 'swap']
    transpiled = transpile(qc, basis_gates=basis, optimization_level=2)

    out: List[Tuple] = []
    for inst in transpiled.data:
        name = inst.operation.name.lower()
        if name in NON_UNITARY_GATES or name == 'barrier':
            continue
        try:
            local_qubits = [transpiled.find_bit(q).index for q in inst.qubits]
        except AttributeError:
            local_qubits = [transpiled.qubits.index(q) for q in inst.qubits]
        params = (list(inst.operation.params)
                  if inst.operation.params else None)
        if name not in KERNEL_GATE_OPS:
            raise RuntimeError(
                f"MCX decomposition produced gate '{name}' which is not "
                f"in the kernel basis. This is an internal bug.")
        out.append((name, local_qubits, params))

    _MCX_CACHE[n_ctrl] = out
    return out


def _decompose_mcx(qubits: List[int]) -> List[Tuple]:
    """
    Qiskit/Aer convention: qubits = [c_0, ..., c_{n-1}, target].
    """
    if len(qubits) < 1:
        raise ValueError("mcx requires at least a target qubit")

    target = int(qubits[-1])
    ctrls  = [int(q) for q in qubits[:-1]]
    n_ctrl = len(ctrls)

    if target in ctrls:
        raise ValueError(
            f"mcx target {target} cannot also be a control (controls={ctrls})")

    if n_ctrl == 0:
        return [('x', [target], None)]
    if n_ctrl == 1:
        return [('cx', [ctrls[0], target], None)]
    if n_ctrl == 2:
        return [('ccx', [ctrls[0], ctrls[1], target], None)]

    local_gates = _decompose_mcx_qiskit(n_ctrl)
    qubit_map = ctrls + [target]
    out: List[Tuple] = []
    for name, local_q, params in local_gates:
        abs_q = [qubit_map[q] for q in local_q]
        out.append((name, abs_q, list(params) if params else None))
    return out


# =============================================================================
#  v05: Lower to bank-safe AND rzz-free basis
#
#  Safe (verified by direct test):
#     apply_single_gate  -- touches one adjacent pair per pair-index
#     apply_cz           -- diagonal, no swap, no conflict
#
#  Everything else is lowered to those two primitives.  Core identities:
#
#         CX(c, t)   = H(t) . CZ(c, t) . H(t)
#         RZZ(c,t,θ) = CX(c,t) . RZ(θ)(t) . CX(c,t)             [v05: NEW]
#         SWAP(a,b)  = CX(a,b) . CX(b,a) . CX(a,b)
#         iSWAP(a,b) = S(a).S(b).H(a).CX(a,b).CX(b,a).H(b)
#         CP(θ)      = P(θ/2)(c) . P(θ/2)(t) . RZZ(-θ/2)(c,t)
#         CH(c,t)    = Ry(-π/4)(t) . CZ(c,t) . Ry(π/4)(t)
#         CY(c,t)    = Sdg(t) . CX(c,t) . S(t)
#         CRZ(θ)     = [CX, Rz(-θ/2)(t), CX, Rz(θ/2)(t)]
#         CRX(θ)     = H(t) . CRZ(θ) . H(t)
#         CRY(θ)     = [CX, Ry(-θ/2)(t), CX, Ry(θ/2)(t)]
#         CSX        = CRX(π/2) . P(π/4)(c)
#         DCX(a,b)   = CX(a,b) . CX(b,a)
#         RXX(θ)     = H⊗H . RZZ(θ) . H⊗H
#         RYY(θ)     = Sdg⊗Sdg . H⊗H . RZZ(θ) . H⊗H . S⊗S
#         ECR(a,b)   = H(b).RZZ(-π/4).H(b).X(a).H(b).RZZ(π/4).H(b)
#         CCX        = standard 15-gate Nielsen-Chuang
#
#  Recursive call: every emitted RZZ is itself re-lowered via a recursive
#  _lower_to_safe_basis pass on the substream, so the final stream contains
#  zero RZZ and zero raw CX -- only single-qubit gates, CZ, and three-qubit
#  decomposed CCX subcomponents (which themselves reduce to CX -> H.CZ.H).
# =============================================================================

_DIRECTION_SAFE_PASSTHROUGH: frozenset = frozenset({
    'id', 'h', 'x', 'y', 'z', 's', 't', 'sdg', 'tdg', 'sx', 'sxdg',
    'rx', 'ry', 'rz', 'p', 'phase', 'u1', 'u2', 'u3', 'u',
    'cz',
    # v05.4: rzz REMOVED -- kernel bug #3 (RZZ acts as identity).
    'measure', 'barrier', 'snapshot', 'delay', 'initialize', 'reset',
    'mcx', 'mct',
})


def _lower_to_safe_basis(gates: List[Tuple]) -> List[Tuple]:
    """
    Rewrite every 2/3-qubit non-diagonal gate, AND every RZZ, into a
    sequence that uses only {single-qubit, CZ}.  v05.4: rzz is now
    decomposed to CX-RZ-CX (which the recursive lowering further reduces
    to H.CZ.H.RZ.H.CZ.H -- no native rzz path survives).

    See module header for the full decomposition table.
    """
    out: List[Tuple] = []
    for g in gates:
        name = g[0].lower() if isinstance(g[0], str) else g[0]
        q    = g[1]
        p    = g[2] if len(g) > 2 else None

        # -- pass-through: single-qubit + CZ + non-unitary + mcx ----------
        if name in _DIRECTION_SAFE_PASSTHROUGH:
            out.append(g)
            continue

        # -- CX: routed through H.CZ.H unconditionally (kernel bugs #1, #2)
        if name in ('cx', 'cnot'):
            c, t = int(q[0]), int(q[1])
            out.append(('h',  [t],    None))
            out.append(('cz', [c, t], None))
            out.append(('h',  [t],    None))
            continue

      
        if name == 'rzz':
            c, t  = int(q[0]), int(q[1])
            theta = float(p[0])
            out.extend(_lower_to_safe_basis([
                ('cx', [c, t], None),
                ('rz', [t],    [theta]),
                ('cx', [c, t], None),
            ]))
            continue

        # -- CP(theta) = P(theta/2)(c) . P(theta/2)(t) . RZZ(-theta/2)(c,t)
        # Global phase e^{-i theta/4} absorbed (unobservable).
        # Recurse so the emitted RZZ is itself lowered to CX-RZ-CX.
        if name in ('cp', 'cphase'):
            c, t  = int(q[0]), int(q[1])
            theta = float(p[0])
            out.append(('p',   [c],    [theta / 2.0]))
            out.append(('p',   [t],    [theta / 2.0]))
            out.extend(_lower_to_safe_basis([
                ('rzz', [c, t], [-theta / 2.0]),
            ]))
            continue

        # -- CH(c,t) = Ry(-pi/4)(t) . CZ(c,t) . Ry(pi/4)(t) -----------------
        if name == 'ch':
            c, t = int(q[0]), int(q[1])
            out.append(('ry', [t],    [-math.pi / 4.0]))
            out.append(('cz', [c, t], None))
            out.append(('ry', [t],    [ math.pi / 4.0]))
            continue

        # -- CY = Sdg(t) . CX(c,t) . S(t) ----------------------------------
        if name == 'cy':
            c, t = int(q[0]), int(q[1])
            out.extend(_lower_to_safe_basis([
                ('sdg', [t],    None),
                ('cx',  [c, t], None),
                ('s',   [t],    None),
            ]))
            continue

        # -- CRZ(theta) = [CX, Rz(-theta/2)(t), CX, Rz(theta/2)(t)] --------
        if name == 'crz':
            c, t  = int(q[0]), int(q[1])
            theta = float(p[0])
            out.extend(_lower_to_safe_basis([
                ('cx', [c, t], None),
                ('rz', [t],    [-theta / 2.0]),
                ('cx', [c, t], None),
                ('rz', [t],    [ theta / 2.0]),
            ]))
            continue

        # -- CRX(theta) = H(t) . CRZ(theta) . H(t) -------------------------
        if name == 'crx':
            c, t  = int(q[0]), int(q[1])
            theta = float(p[0])
            out.append(('h', [t], None))
            out.extend(_lower_to_safe_basis([('crz', [c, t], [theta])]))
            out.append(('h', [t], None))
            continue

        # -- CRY(theta) = [CX, Ry(-theta/2)(t), CX, Ry(theta/2)(t)] --------
        if name == 'cry':
            c, t  = int(q[0]), int(q[1])
            theta = float(p[0])
            out.extend(_lower_to_safe_basis([
                ('cx', [c, t], None),
                ('ry', [t],    [-theta / 2.0]),
                ('cx', [c, t], None),
                ('ry', [t],    [ theta / 2.0]),
            ]))
            continue

        # -- CSX = CRX(pi/2)(c,t) then P(pi/4)(c) --------------------------
        if name == 'csx':
            c, t = int(q[0]), int(q[1])
            out.extend(_lower_to_safe_basis([
                ('crx', [c, t], [math.pi / 2.0]),
            ]))
            out.append(('p', [c], [math.pi / 4.0]))
            continue

        # -- DCX = CX(a,b) . CX(b,a) ---------------------------------------
        if name == 'dcx':
            a, b = int(q[0]), int(q[1])
            out.extend(_lower_to_safe_basis([
                ('cx', [a, b], None),
                ('cx', [b, a], None),
            ]))
            continue

        # -- SWAP: always 3 x CX -------------------------------------------
        if name == 'swap':
            a, b = int(q[0]), int(q[1])
            out.extend(_lower_to_safe_basis([
                ('cx', [a, b], None),
                ('cx', [b, a], None),
                ('cx', [a, b], None),
            ]))
            continue

        # -- iSWAP: always [S,S,H,CX,CX,H] ---------------------------------
        if name == 'iswap':
            a, b = int(q[0]), int(q[1])
            out.extend(_lower_to_safe_basis([
                ('s',  [a],    None), ('s',  [b], None),
                ('h',  [a],    None),
                ('cx', [a, b], None), ('cx', [b, a], None),
                ('h',  [b],    None),
            ]))
            continue

        # -- ECR via RZX(+/- pi/4) + X(a) ----------------------------------
        # RZX(theta) = H(b).RZZ(theta).H(b); recurse so each RZZ goes
        # through CX-RZ-CX path.
        if name == 'ecr':
            a, b = int(q[0]), int(q[1])
            out.append(('h',   [b],    None))
            out.extend(_lower_to_safe_basis([
                ('rzz', [a, b], [-math.pi / 4.0]),
            ]))
            out.append(('h',   [b],    None))
            out.append(('x',   [a],    None))
            out.append(('h',   [b],    None))
            out.extend(_lower_to_safe_basis([
                ('rzz', [a, b], [ math.pi / 4.0]),
            ]))
            out.append(('h',   [b],    None))
            continue

        # -- RXX(theta) = H⊗H . RZZ(theta) . H⊗H ---------------------------
        if name == 'rxx':
            a, b  = int(q[0]), int(q[1])
            theta = float(p[0])
            out.append(('h',   [a],    None)); out.append(('h', [b], None))
            out.extend(_lower_to_safe_basis([
                ('rzz', [a, b], [theta]),
            ]))
            out.append(('h',   [a],    None)); out.append(('h', [b], None))
            continue

        # -- RYY(theta) = Sdg⊗Sdg . H⊗H . RZZ(theta) . H⊗H . S⊗S -----------
        if name == 'ryy':
            a, b  = int(q[0]), int(q[1])
            theta = float(p[0])
            out.append(('sdg', [a],    None)); out.append(('sdg', [b], None))
            out.append(('h',   [a],    None)); out.append(('h',   [b], None))
            out.extend(_lower_to_safe_basis([
                ('rzz', [a, b], [theta]),
            ]))
            out.append(('h',   [a],    None)); out.append(('h',   [b], None))
            out.append(('s',   [a],    None)); out.append(('s',   [b], None))
            continue

        # -- CCX: 15-gate Nielsen-Chuang -----------------------------------
        if name in ('ccx', 'toffoli', 'ccnot'):
            a, b, c = int(q[0]), int(q[1]), int(q[2])
            out.extend(_lower_to_safe_basis([
                ('h',  [c],    None),
                ('cx', [b, c], None), ('tdg', [c], None),
                ('cx', [a, c], None), ('t',   [c], None),
                ('cx', [b, c], None), ('tdg', [c], None),
                ('cx', [a, c], None), ('t',   [b], None), ('t', [c], None),
                ('h',  [c],    None),
                ('cx', [a, b], None), ('t',   [a], None), ('tdg', [b], None),
                ('cx', [a, b], None),
            ]))
            continue

        # Unknown gate -- pass through (validator will reject if unsupported).
        out.append(g)

    return out


# Backward-compatible alias.
_fix_kernel_direction_bug = _lower_to_safe_basis

def _apply_kernel_workarounds(gates: List[Tuple]) -> List[Tuple]:
    """
    No-op in v05.4 (RZZ_ANGLE_COMPENSATION == 1.0).  See module header.
    Kept for compatibility with the v05.3 pipeline shape.
    """
    if RZZ_ANGLE_COMPENSATION == 1.0:
        return gates

    # Legacy v05.3 path -- only triggered if user manually sets the constant.
    out: List[Tuple] = []
    for g in gates:
        name = g[0].lower() if isinstance(g[0], str) else g[0]
        if name == 'rzz':
            qubits = g[1]
            params = g[2] if len(g) > 2 else None
            if params and len(params) >= 1:
                new_params = [float(params[0]) * RZZ_ANGLE_COMPENSATION] + \
                              list(params[1:])
                out.append((name, qubits, new_params))
                continue
        out.append(g)
    return out


def _assert_lowered(gates: List[Tuple]) -> None:
    """
    Sanity check -- raises RuntimeError if any gate in the stream would hit
    a kernel bug.  v05.4: also rejects native rzz (bug #3).
    """
    for g in gates:
        name = g[0]
        q    = g[1]
        nlow = name.lower() if isinstance(name, str) else name
        if nlow in _DIRECTION_SAFE_PASSTHROUGH:
            continue
        if nlow in ('cx', 'cnot', 'swap', 'iswap', 'rzz'):
            raise RuntimeError(
                f"Lowering regression: '{nlow}' not lowered "
                f"(qubits={list(q)}).")
        raise RuntimeError(
            f"Lowering regression: gate '{nlow}' was not reduced to the "
            f"safe basis.")


# =============================================================================
#  Gate-stream validator / splitter
# =============================================================================

def _validate_and_split_gates(
    gates: List[Tuple]
) -> Tuple[List[List[Tuple]], List[Tuple[int, int]], List[int]]:
    segments:        List[List[Tuple]]        = [[]]
    reset_events:    List[Tuple[int, int]]    = []
    measured_qubits: List[int]                = []

    for gate_tuple in gates:
        if len(gate_tuple) == 2:
            gate_name, qubits = gate_tuple
            params = None
        elif len(gate_tuple) == 3:
            gate_name, qubits, params = gate_tuple
        else:
            raise ValueError(
                f"Malformed gate tuple (expected (name, qubits[, params])): "
                f"{gate_tuple!r}")

        if not isinstance(gate_name, str):
            raise ValueError(
                f"Gate name must be a string, got "
                f"{type(gate_name).__name__}: {gate_name!r}")
        name = gate_name.lower()

        if name in NON_UNITARY_GATES:
            if name == 'measure':
                for q in (qubits or []):
                    q = int(q)
                    if q not in measured_qubits:
                        measured_qubits.append(q)
            continue

        if name == RESET_GATE:
            if not qubits:
                raise ValueError("reset requires at least one qubit")
            for q in qubits:
                reset_events.append((int(q), len(segments) - 1))
            segments.append([])
            continue

        if name not in ALL_SUPPORTED_GATES:
            raise ValueError(
                f"Unknown gate '{gate_name}' not supported by the FPGA "
                f"kernel. Supported gates: {sorted(ALL_SUPPORTED_GATES)}")

        if name in DECOMPOSABLE_GATES:
            for sub_name, sub_q, sub_p in _decompose_mcx(list(qubits)):
                segments[-1].append((sub_name, sub_q, sub_p))
        else:
            segments[-1].append((name, list(qubits), params))

    if segments and not segments[-1] and not reset_events:
        segments.pop()
    return segments, reset_events, measured_qubits


# =============================================================================
#  Pure-FPGA quantum circuit engine
# =============================================================================

class QuantumFPGACircuit:
    def __init__(self, xclbin_path: str, device_index: int = 0):
        if not XRT_AVAILABLE:
            raise RuntimeError(
                "pyxrt unavailable. Install Xilinx XRT and ensure the Alveo "
                "U55C is reachable. This simulator has no CPU fallback.")
        if not os.path.exists(xclbin_path):
            raise FileNotFoundError(
                f"XCLBIN not found: {xclbin_path}\n"
                "Compile fpga_kernel_v5.cpp with Vitis HLS first.")

        self.xclbin_path  = xclbin_path
        self.device_index = device_index

        self._init_xrt()
        self._allocate_hbm()

        self._gate_bo: Optional["xrt.bo"] = None
        self._gate_bo_size: int           = 0

        self._index_cache: Dict[int, List[np.ndarray]] = {}
        self._sv_buffer: Optional[np.ndarray] = None
        self._sv_buffer_size: int             = 0

        self._decompose_us_acc: float = 0.0
        self._debug_assert_lowered = bool(
            int(os.environ.get("FPGA_SIM_DEBUG", "0") or "0"))

        logger.info(
            f"QuantumFPGACircuit v{VERSION} (complex64, 30-qubit) initialised "
            f"-- pure FPGA, device {device_index}, kernel '{KERNEL_NAME}'")

    # -- XRT init ---------------------------------------------------------------

    def _init_xrt(self):
        try:
            self.device      = xrt.device(self.device_index)
            self.xclbin_uuid = self.device.load_xclbin(self.xclbin_path)
            self.kernel      = xrt.kernel(self.device, self.xclbin_uuid,
                                          KERNEL_NAME)
        except Exception as exc:
            raise RuntimeError(
                f"FPGA init failed on device {self.device_index}: {exc}\n"
                f"  xclbin: {self.xclbin_path}") from exc

    # -- HBM allocation ---------------------------------------------------------

    def _allocate_hbm(self):
        max_state           = 2 ** MAX_QUBITS_FPGA
        self._amps_per_bank = (max_state + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
        buf_bytes           = self._amps_per_bank * BYTES_PER_AMP

        self.hbm_banks = []
        for i in range(NUM_HBM_BANKS):
            bo = xrt.bo(self.device, buf_bytes,
                        xrt.bo.flags.normal,
                        self.kernel.group_id(i))
            self.hbm_banks.append(bo)

        logger.info(
            f"HBM allocated: {NUM_HBM_BANKS} banks x "
            f"{buf_bytes // (1024 * 1024)} MB each")

    # -- Index cache ------------------------------------------------------------

    def _get_indices(self, num_qubits: int) -> List[np.ndarray]:
        cached = self._index_cache.get(num_qubits)
        if cached is not None:
            return cached
        N = 2 ** num_qubits
        cached = [np.arange(b, N, NUM_HBM_BANKS, dtype=np.int64)
                  for b in range(NUM_HBM_BANKS)]
        self._index_cache[num_qubits] = cached
        return cached

    def _get_sv_buffer(self, state_size: int) -> np.ndarray:
        if self._sv_buffer is None or self._sv_buffer_size != state_size:
            self._sv_buffer      = np.zeros(state_size, dtype=np.complex64)
            self._sv_buffer_size = state_size
        else:
            self._sv_buffer.fill(0)
        return self._sv_buffer

    # -- State distribution (vectorised) ----------------------------------------

    def _distribute_statevector(self, num_qubits: int):
        amps_per_bank = (2 ** num_qubits + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
        floats_count  = amps_per_bank * 2
        byte_count    = floats_count * 4

        for bank_id in range(NUM_HBM_BANKS):
            bank = self.hbm_banks[bank_id]
            view = np.frombuffer(bank.map(), dtype=np.float32,
                                 count=floats_count)
            view.fill(0.0)
            if bank_id == 0:
                view[0] = 1.0
            bank.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
                      byte_count, 0)

    def _distribute_arbitrary_state(self, sv: np.ndarray, num_qubits: int):
        amps_per_bank = (2 ** num_qubits + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
        floats_count  = amps_per_bank * 2
        byte_count    = floats_count * 4

        bank_indices = self._get_indices(num_qubits)
        sv32 = sv.astype(np.complex64, copy=False)

        for bank_id in range(NUM_HBM_BANKS):
            bank = self.hbm_banks[bank_id]
            view = np.frombuffer(bank.map(), dtype=np.float32,
                                 count=floats_count)
            view.fill(0.0)
            idx = bank_indices[bank_id]
            n_take = len(idx)
            view[0:2 * n_take:2] = sv32.real[idx]
            view[1:2 * n_take:2] = sv32.imag[idx]
            bank.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
                      byte_count, 0)

    # -- State collection (vectorised) ------------------------------------------

    def _collect_statevector(self, num_qubits: int) -> np.ndarray:
        state_size    = 2 ** num_qubits
        amps_per_bank = (state_size + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
        floats_count  = amps_per_bank * 2
        byte_count    = floats_count * 4

        statevector  = self._get_sv_buffer(state_size)
        bank_indices = self._get_indices(num_qubits)

        for bank_id in range(NUM_HBM_BANKS):
            bank = self.hbm_banks[bank_id]
            bank.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE,
                      byte_count, 0)
            raw = np.frombuffer(bank.map(), dtype=np.float32,
                                count=floats_count)
            re = raw[0::2]
            im = raw[1::2]
            indices = bank_indices[bank_id]
            n_take  = len(indices)
            statevector.real[indices] = re[:n_take]
            statevector.imag[indices] = im[:n_take]

        return statevector

    # -- Gate encoding (vectorised float32<->int32 reinterpret) -----------------

    def _encode_gates(
        self, segment: List[Tuple]
    ) -> Tuple[np.ndarray, int, List[Tuple]]:
        n = len(segment)
        if n == 0:
            return np.zeros(GATE_WORDS, dtype=np.int32), 0, []

        encoded = np.zeros((n, GATE_WORDS), dtype=np.int32)

        encoded[:, 0] = np.fromiter(
            (KERNEL_GATE_OPS[g[0].lower() if isinstance(g[0], str) else g[0]]
             for g in segment), dtype=np.int32, count=n)
        encoded[:, 1] = np.fromiter(
            (int(g[1][0]) if len(g[1]) > 0 else  0 for g in segment),
            dtype=np.int32, count=n)
        encoded[:, 2] = np.fromiter(
            (int(g[1][1]) if len(g[1]) > 1 else -1 for g in segment),
            dtype=np.int32, count=n)
        encoded[:, 3] = np.fromiter(
            (int(g[1][2]) if len(g[1]) > 2 else -1 for g in segment),
            dtype=np.int32, count=n)

        params_f32 = np.zeros((n, 3), dtype=np.float32)
        for i, g in enumerate(segment):
            p = g[2] if len(g) > 2 else None
            if p:
                m = min(3, len(p))
                params_f32[i, :m] = [float(x) for x in p[:m]]
        encoded[:, 4:7] = params_f32.view(np.int32)

        return encoded.reshape(-1), n, list(segment)

    # -- Gate-buffer upload -----------------------------------------------------

    def _upload_gate_buffer(self, gate_arr: np.ndarray):
        gate_bytes = int(gate_arr.nbytes)
        if self._gate_bo is None or self._gate_bo_size < gate_bytes:
            alloc_size = max(gate_bytes, 4096)
            self._gate_bo = xrt.bo(
                self.device, alloc_size,
                xrt.bo.flags.normal,
                self.kernel.group_id(16))
            self._gate_bo_size = alloc_size
        np.frombuffer(self._gate_bo.map(), dtype=np.int32,
                      count=len(gate_arr))[:] = gate_arr
        self._gate_bo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
                           gate_bytes, 0)

    # -- Single kernel launch ---------------------------------------------------

    def _launch_kernel(self, num_gates: int, num_qubits: int):
        run = self.kernel(
            self.hbm_banks[0],  self.hbm_banks[1],
            self.hbm_banks[2],  self.hbm_banks[3],
            self.hbm_banks[4],  self.hbm_banks[5],
            self.hbm_banks[6],  self.hbm_banks[7],
            self.hbm_banks[8],  self.hbm_banks[9],
            self.hbm_banks[10], self.hbm_banks[11],
            self.hbm_banks[12], self.hbm_banks[13],
            self.hbm_banks[14], self.hbm_banks[15],
            self._gate_bo,
            num_gates,
            num_qubits)
        run.wait()

    # -- Execute one segment with auto-chunking ---------------------------------

    def _execute_segment(self, segment: List[Tuple], num_qubits: int
                         ) -> Tuple[float, int, List[Tuple]]:
        gate_arr, num_gates_total, resolved = self._encode_gates(segment)
        xrt_us = 0.0
        num_chunks = 0
        if num_gates_total == 0:
            return xrt_us, num_chunks, resolved

        for chunk_start in range(0, num_gates_total, KERNEL_MAX_GATES):
            chunk_end = min(chunk_start + KERNEL_MAX_GATES, num_gates_total)
            n_chunk   = chunk_end - chunk_start
            chunk_arr = gate_arr[
                chunk_start * GATE_WORDS : chunk_end * GATE_WORDS]
            t0 = time.perf_counter_ns()
            self._upload_gate_buffer(chunk_arr)
            self._launch_kernel(n_chunk, num_qubits)
            t1 = time.perf_counter_ns()
            xrt_us += (t1 - t0) / 1e3
            num_chunks += 1

        return xrt_us, num_chunks, resolved

    # -- Mid-circuit reset ------------------------------------------------------

    def _apply_reset(self, qubit: int, num_qubits: int) -> Tuple[float, float]:
        if qubit < 0 or qubit >= num_qubits:
            raise ValueError(
                f"reset qubit {qubit} out of range for {num_qubits}-qubit "
                f"circuit")

        t0 = time.perf_counter_ns()
        sv = self._collect_statevector(num_qubits)
        state_size = 2 ** num_qubits
        mask = np.arange(state_size, dtype=np.int64) & (1 << qubit)
        sv.real[mask != 0] = 0.0
        sv.imag[mask != 0] = 0.0
        norm = float(np.linalg.norm(sv))
        if norm < 1e-10:
            sv.fill(0.0)
            sv[0] = 1.0 + 0.0j
        else:
            sv /= norm
        t1 = time.perf_counter_ns()
        self._distribute_arbitrary_state(sv, num_qubits)
        t2 = time.perf_counter_ns()
        return (t1 - t0) / 1e3, (t2 - t1) / 1e3

    # -- Per-gate analytical profiling ------------------------------------------

    def _profile_gates(
        self, resolved_gates: List[Tuple], num_qubits: int
    ) -> List[GateProfile]:
        state_size = 2 ** num_qubits
        pairs      = state_size >> 1
        profiles   = []

        TWO_Q_SWAP_LIKE = {'cx', 'cnot', 'cy', 'cz', 'swap', 'iswap', 'dcx',
                           'ch', 'cp', 'cphase', 'crx', 'cry', 'crz', 'csx'}
        FOUR_AMP        = {'ecr', 'rxx', 'ryy'}
        DIAG_2Q         = {'rzz'}
        THREE_Q         = {'ccx', 'toffoli', 'ccnot'}

        for name, qubits, _ in resolved_gates:
            q0 = int(qubits[0]) if qubits else 0
            if name in DIAG_2Q:
                cycles    = state_size * 8
                hbm_bytes = state_size * BYTES_PER_AMP
            elif name in FOUR_AMP:
                cycles    = state_size * 32
                hbm_bytes = state_size * BYTES_PER_AMP * 2
            elif name in TWO_Q_SWAP_LIKE or name in THREE_Q:
                cycles    = state_size * 16
                hbm_bytes = state_size * BYTES_PER_AMP
            else:
                cycles    = pairs * 16
                hbm_bytes = pairs * 2 * BYTES_PER_AMP

            time_us   = cycles * KERNEL_CLOCK_PERIOD_NS / 1e3
            hbm_kb    = hbm_bytes / 1024
            energy_uj = EnergyEstimator.gate_energy_uj(cycles, hbm_bytes)

            profiles.append(GateProfile(
                gate_name=name, target_qubit=q0,
                est_cycles=cycles, est_time_us=time_us,
                hbm_read_kb=hbm_kb / 2, hbm_write_kb=hbm_kb / 2,
                est_energy_uj=energy_uj))
        return profiles

    # -- Public helpers ---------------------------------------------------------

    def reset_state(self, num_qubits: int):
        self._distribute_statevector(num_qubits)

    def probe_native_gates(self, verbose: bool = False) -> frozenset:
        if verbose:
            print(
                f"  v{VERSION} trusted gates "
                f"({len(TRUSTED_KERNEL_GATES_DEFAULT)}): "
                f"{sorted(TRUSTED_KERNEL_GATES_DEFAULT)}")
        return TRUSTED_KERNEL_GATES_DEFAULT

    # -- Main execution path ----------------------------------------------------

    def run_circuit(
        self,
        num_qubits        : int,
        gates             : List[Tuple],
        shots             : int            = 1024,
        validate          : bool           = True,
        det_idx           : Optional[int]  = None,
        uniform_check     : bool           = False,
        marginal_pattern  : Optional[Dict[int, int]] = None,
        marginal_min_prob : float          = 0.5,
        det_tolerance     : float          = 0.02,
        uniform_tolerance : float          = 0.05,
        circuit_name      : str            = "",
        skip_init         : bool           = False,
    ) -> Dict:
        if num_qubits < 1 or num_qubits > MAX_QUBITS_FPGA:
            raise ValueError(
                f"num_qubits must be in [1, {MAX_QUBITS_FPGA}], got "
                f"{num_qubits}")

        t0         = time.perf_counter_ns()
        state_size = 2 ** num_qubits

        # -- 1. Parse -> mcx-decompose -> lower -> kernel-bug compensate -----
        # v05: TWO host-side passes against the same xclbin:
        #   (a) _lower_to_safe_basis  -- structural rewrite onto {1q, CZ}
        #                                for kernel bugs #1-#5 (incl. RZZ).
        #   (b) _apply_kernel_workarounds -- no-op in v05.4 (kept for future).
        t_parse_start = time.perf_counter_ns()
        segments, reset_events, measured_qubits = _validate_and_split_gates(gates)
        segments = [_apply_kernel_workarounds(_lower_to_safe_basis(seg))
                    for seg in segments]
        if self._debug_assert_lowered:
            for seg in segments:
                _assert_lowered(seg)
        t_parse_end = time.perf_counter_ns()
        host_decompose_us = (t_parse_end - t_parse_start) / 1e3

        # -- 2. |0..0> in HBM -------------------------------------------------
        if not skip_init:
            self._distribute_statevector(num_qubits)
        t_dist = time.perf_counter_ns()

        # -- 3. Execute each segment with resets between them -----------------
        xrt_kernel_us    = 0.0
        num_chunks_total = 0
        host_reset_us    = 0.0
        num_gates_total  = 0
        resolved_all: List[Tuple] = []

        reset_map: Dict[int, List[int]] = defaultdict(list)
        for q, seg_idx in reset_events:
            reset_map[seg_idx].append(q)

        for seg_idx, segment in enumerate(segments):
            seg_xrt, seg_chunks, seg_resolved = self._execute_segment(
                segment, num_qubits)
            xrt_kernel_us    += seg_xrt
            num_chunks_total += seg_chunks
            num_gates_total  += len(seg_resolved)
            resolved_all.extend(seg_resolved)

            for q in reset_map.get(seg_idx, []):
                collect_us, redist_us = self._apply_reset(q, num_qubits)
                host_reset_us += collect_us + redist_us

        t_kernel = time.perf_counter_ns()

        # -- 4. Collect final statevector -------------------------------------
        final_state = self._collect_statevector(num_qubits)
        t_collect   = time.perf_counter_ns()

        # -- 5. Renormalise (float32 drift) -----------------------------------
        norm_before = float(np.linalg.norm(final_state))
        if norm_before > 1e-10:
            final_state /= norm_before

        # -- 6. Validate ------------------------------------------------------
        val_result: Optional[ValidationResult] = None
        if validate:
            val_result = FPGAValidator.validate(
                sv=final_state, num_qubits=num_qubits,
                circuit_name=circuit_name,
                det_idx=det_idx, uniform_check=uniform_check,
                marginal_pattern=marginal_pattern,
                marginal_min_prob=marginal_min_prob,
                det_tolerance=det_tolerance,
                uniform_tolerance=uniform_tolerance)
            if not val_result.passed:
                logger.warning(
                    f"[{circuit_name}] FPGA validation FAILED -- "
                    f"norm={val_result.norm:.6f}, "
                    f"prob_sum={val_result.prob_sum:.6f}")

        # -- 7. Profile -------------------------------------------------------
        gate_profiles  = self._profile_gates(resolved_all, num_qubits)
        total_cycles   = sum(gp.est_cycles for gp in gate_profiles)
        total_hbm_b    = sum(
            (gp.hbm_read_kb + gp.hbm_write_kb) * 1024 for gp in gate_profiles)
        est_kernel_us  = total_cycles * KERNEL_CLOCK_PERIOD_NS / 1e3
        energy_mj, avg_pw = EnergyEstimator.total_energy_mj(
            total_cycles, total_hbm_b)
        eff_bw = ((total_hbm_b / 1e9) / (xrt_kernel_us / 1e6)
                  if xrt_kernel_us > 0 else 0.0)

        type_summary: Dict = defaultdict(
            lambda: {'count': 0, 'cycles': 0, 'energy_uj': 0.0, 'time_us': 0.0})
        for gp in gate_profiles:
            s = type_summary[gp.gate_name]
            s['count']     += 1
            s['cycles']    += gp.est_cycles
            s['energy_uj'] += gp.est_energy_uj
            s['time_us']   += gp.est_time_us

        # -- 8. Sample measurements -------------------------------------------
        if not measured_qubits:
            measured_qubits = list(range(num_qubits))

        probs = np.empty(state_size, dtype=np.float64)
        np.square(final_state.real.astype(np.float64), out=probs)
        probs += np.square(final_state.imag.astype(np.float64))
        prob_sum_meas = probs.sum()
        if prob_sum_meas > 0:
            probs /= prob_sum_meas

        counts: Dict[str, int] = {}
        memory: List[str]      = []
        if shots > 0:
            indices = np.random.choice(state_size, size=shots, p=probs)
            meas_sorted = sorted(measured_qubits, reverse=True)
            full_register = (
                meas_sorted == list(range(num_qubits - 1, -1, -1)))

            if full_register:
                for idx in indices:
                    bs = format(int(idx), f'0{num_qubits}b')
                    counts[bs] = counts.get(bs, 0) + 1
                    memory.append(bs)
            else:
                for idx in indices:
                    bs = format(int(idx), f'0{num_qubits}b')
                    out = ''.join(bs[num_qubits - 1 - q] for q in meas_sorted)
                    counts[out] = counts.get(out, 0) + 1
                    memory.append(out)

        t_end = time.perf_counter_ns()

        profile = RunProfile(
            circuit_name       = circuit_name,
            num_qubits         = num_qubits,
            num_gates          = num_gates_total,
            num_chunks         = num_chunks_total,
            num_resets         = len(reset_events),
            host_distribute_us = (t_dist    - t0)        / 1e3,
            host_encode_us     = 0.0,
            xrt_kernel_us      = xrt_kernel_us,
            host_collect_us    = (t_collect - t_kernel)  / 1e3,
            host_reset_us      = host_reset_us,
            host_measure_us    = (t_end     - t_collect) / 1e3,
            host_decompose_us  = host_decompose_us,
            total_wall_us      = (t_end     - t0)        / 1e3,
            est_total_cycles   = total_cycles,
            est_kernel_time_us = est_kernel_us,
            total_hbm_read_mb  = sum(gp.hbm_read_kb  for gp in gate_profiles) / 1024,
            total_hbm_write_mb = sum(gp.hbm_write_kb for gp in gate_profiles) / 1024,
            est_eff_bw_gbps    = eff_bw,
            total_energy_mj    = energy_mj,
            avg_power_w        = avg_pw,
            energy_per_gate_uj = (energy_mj * 1e3 / num_gates_total
                                   if num_gates_total > 0 else 0.0),
            validation         = val_result,
            gate_profiles      = gate_profiles,
            gate_type_summary  = dict(type_summary))

        timing = {
            'distribute_us': profile.host_distribute_us,
            'decompose_us' : profile.host_decompose_us,
            'kernel_us'    : profile.xrt_kernel_us,
            'collect_us'   : profile.host_collect_us,
            'reset_us'     : profile.host_reset_us,
            'measure_us'   : profile.host_measure_us,
            'total_us'     : profile.total_wall_us,
            'num_chunks'   : profile.num_chunks,
            'num_resets'   : profile.num_resets,
        }

        return {
            'statevector'    : final_state.copy(),
            'counts'         : counts,
            'memory'         : memory,
            'measured_qubits': measured_qubits,
            'success'        : True,
            'execution_time' : profile.total_wall_us / 1e6,
            'timing'         : timing,
            'profile'        : profile,
            'validation'     : val_result,
        }


# =============================================================================
#  FPGASimulator -- Qiskit-compatible backend wrapper
# =============================================================================

class FPGASimulator:
    """Qiskit-compatible FPGA backend (v05, hardware-only, complex64, 30-qubit)."""

    _DEFAULT_XCLBIN = (
        "quantum_simulator_kernel.xclbin")

    def __init__(self, xclbin_path: Optional[str] = None,
                 device_index: int = 0, **backend_options):
        xclbin_path = xclbin_path or self._DEFAULT_XCLBIN
        self._fpga  = QuantumFPGACircuit(xclbin_path, device_index)
        self.name   = f"fpga_simulator_v{VERSION}"
        self._last_profile: Optional[RunProfile] = None
        self._configuration = (
            self._build_configuration() if QISKIT_RESULT_AVAILABLE else None)

    @staticmethod
    def _build_configuration():
        return QasmBackendConfiguration(
            backend_name    = f"fpga_simulator_v{VERSION}",
            backend_version = _aer_version,
            n_qubits        = MAX_QUBITS_FPGA,
            basis_gates     = sorted(set(KERNEL_GATE_OPS.keys())
                                     | DECOMPOSABLE_GATES
                                     | {'measure', 'reset', 'barrier'}),
            gates           = [],
            local           = True,
            simulator       = True,
            conditional     = False,
            open_pulse      = False,
            memory          = True,
            max_shots       = None,
            coupling_map    = None,
            description     = (
                f"FPGA quantum simulator v{VERSION} -- pure hardware, "
                "Xilinx Alveo U55C, 16-bank HBM2, 150 MHz, complex64, "
                "30-qubit, 35 native opcodes + Qiskit-decomposed mcx, "
                "auto-chunked, mid-circuit reset, bank-safe lowering, "
                "RZZ structurally lowered to CX-RZ-CX, "
                "swap/iswap always decomposed."))

    def configuration(self):
        return self._configuration

    @property
    def last_profile(self) -> Optional[RunProfile]:
        return self._last_profile

    def run(self, circuits, shots: int = 1024, seed_simulator=None, **kwargs):
        t_start = time.time()
        if not isinstance(circuits, list):
            circuits = [circuits]
        if seed_simulator is not None:
            np.random.seed(seed_simulator)

        results = []
        for circuit in circuits:
            gates: List[Tuple] = []
            has_meas = False

            for instruction in circuit.data:
                op_name = instruction.operation.name
                if op_name.lower() == 'measure':
                    has_meas = True
                try:
                    if hasattr(circuit, 'find_bit'):
                        qubits = [circuit.find_bit(q).index
                                  for q in instruction.qubits]
                    else:
                        qubits = [circuit.qubits.index(q)
                                  for q in instruction.qubits]
                except Exception:
                    qubits = list(range(len(instruction.qubits)))
                params = getattr(instruction.operation, 'params', None)
                gates.append((op_name, qubits, params))

            if not has_meas and shots > 0:
                gates.append(('measure', list(range(circuit.num_qubits)), None))

            cname = getattr(circuit, 'name', 'unnamed')
            cres  = self._fpga.run_circuit(
                circuit.num_qubits, gates,
                shots=shots, circuit_name=cname)
            profile = cres['profile']
            self._last_profile = profile

            sv = cres.get('statevector')
            results.append({
                'success': True,
                'shots'  : shots,
                'data'   : {
                    'counts'        : cres['counts'],
                    'statevector'   : (sv.tolist()
                                       if isinstance(sv, np.ndarray) else None),
                    'execution_time': cres['execution_time'],
                },
                'header' : {
                    'name'    : profile.circuit_name,
                    'metadata': {
                        'fpga_enabled'     : True,
                        'hbm_banks'        : NUM_HBM_BANKS,
                        'execution_mode'   : f'xrt-hbm-hw-v{VERSION}-fpga-only',
                        'precision'        : 'complex64',
                        'kernel_clock_mhz' : KERNEL_CLOCK_MHZ,
                        'xrt_kernel_us'    : profile.xrt_kernel_us,
                        'num_chunks'       : profile.num_chunks,
                        'num_resets'       : profile.num_resets,
                        'est_cycles'       : profile.est_total_cycles,
                        'energy_mj'        : profile.total_energy_mj,
                        'avg_power_w'      : profile.avg_power_w,
                        'eff_bw_gbps'      : profile.est_eff_bw_gbps,
                        'norm'             : (profile.validation.norm
                                              if profile.validation else None),
                        'validation_passed': (profile.validation.passed
                                              if profile.validation else None),
                    },
                    'timing'      : cres['timing'],
                    'qreg_sizes'  : [['q', circuit.num_qubits]],
                    'clreg_sizes' : ([['c', circuit.num_clbits]]
                                     if hasattr(circuit, 'num_clbits') else []),
                    'qubit_labels': [['q', i] for i in range(circuit.num_qubits)],
                    'clbit_labels': ([['c', i] for i in range(circuit.num_clbits)]
                                     if hasattr(circuit, 'num_clbits') else []),
                },
            })

        total_time = time.time() - t_start
        job_id     = kwargs.get('job_id', str(uuid.uuid4()))

        result_dict = {
            'backend_name'   : self.name,
            'backend_version': (_aer_version if not self._configuration
                                else self._configuration.backend_version),
            'qobj_id'        : None,
            'job_id'         : job_id,
            'success'        : all(r['success'] for r in results),
            'results'        : results,
            'date'           : datetime.now().isoformat(),
            'status'         : 'COMPLETED',
            'header'         : {},
            'metadata'       : {
                'shots'         : shots,
                'seed_simulator': seed_simulator,
                'fpga_enabled'  : True,
                'hbm_banks'     : NUM_HBM_BANKS,
                'execution_mode': f'xrt-hbm-hw-v{VERSION}-fpga-only',
                'precision'     : 'complex64',
                'total_run_time': total_time,
            },
        }

        if QISKIT_RESULT_AVAILABLE:
            try:
                return Result.from_dict(result_dict)
            except Exception:
                pass

        class _SimpleResult:
            def __init__(self, d): self._d = d
            def get_counts(self, *_): return self._d['results'][0]['data']['counts']
            def result(self): return self
        return _SimpleResult(result_dict)


# =============================================================================
#  Module metadata
# =============================================================================

__version__ = VERSION
__all__ = [
    'VERSION',
    'KERNEL_NAME',
    'KERNEL_GATE_OPS',
    'DECOMPOSABLE_GATES',
    'ALL_SUPPORTED_GATES',
    'NON_UNITARY_GATES',
    'TRUSTED_KERNEL_GATES_DEFAULT',
    'NUM_HBM_BANKS',
    'MAX_QUBITS_FPGA',
    'GATE_WORDS',
    'KERNEL_MAX_GATES',
    'BYTES_PER_AMP',
    'BANK_INDEX_BITS',
    'RZZ_ANGLE_COMPENSATION',
    'GateProfile',
    'ValidationResult',
    'RunProfile',
    'FPGAValidator',
    'EnergyEstimator',
    'QuantumFPGACircuit',
    'FPGASimulator',
]