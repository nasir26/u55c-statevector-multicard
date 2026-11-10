#!/usr/bin/env python3
"""
FPGA Distributed Statevector Simulator - Single Circuit on Multiple FPGAs
=========================================================================

Distributes ONE quantum circuit's statevector across multiple FPGA cards.

Architecture:
    For N qubits on K cards (K = 2^k):
    - The top k qubits define the "partition index" (which card owns it)
    - Each card holds 2^(N-k) amplitudes (the "local" portion)
    - Card j holds amplitudes where the top k bits of the state index == j
    
    Gate classification:
    - LOCAL gates: act only on the bottom (N-k) qubits → no communication
    - GLOBAL gates: act on any of the top k "partition" qubits → requires
      inter-card amplitude exchange
    
    For 4 cards (k=2), partition qubits are [N-1, N-2]:
    - Card 0 holds states 00|xxxxx...x>
    - Card 1 holds states 01|xxxxx...x>
    - Card 2 holds states 10|xxxxx...x>
    - Card 3 holds states 11|xxxxx...x>

Communication for global gates:
    When a gate acts on a partition qubit, pairs of cards must exchange
    amplitude blocks. For a single-qubit gate on partition qubit p:
    - Cards differing only in bit p form pairs
    - Each pair exchanges their local statevectors, applies the 2x2 gate
      matrix across the paired amplitudes, and writes results back
    
    For a two-qubit gate (e.g., CX) where the control or target is a 
    partition qubit, a similar but more complex exchange occurs between
    card groups.

Author: Nasir Ali, C-DAC Noida
Date: February 2026
"""

import sys
import time
import logging
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Union
import os
import multiprocessing as mp
from multiprocessing import Process, Queue, Array
import ctypes
import signal
import atexit

# Configure logging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Try to import PyXRT
try:
    import pyxrt as xrt
    XRT_AVAILABLE = True
except ImportError:
    XRT_AVAILABLE = False
    logger.warning("PyXRT not available - running in CPU simulation mode")

try:
    from qiskit.result import Result
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False


# ============================================================================
# Constants
# ============================================================================

NUM_HBM_BANKS = 16
MAX_QUBITS = 30

GATE_TYPES = {
    'h': 0, 'x': 1, 'y': 2, 'z': 3,
    's': 4, 't': 5, 'sdg': 6, 'tdg': 7,
    'rx': 8, 'ry': 9, 'rz': 10, 'p': 11, 'phase': 11, 'u1': 11,
    'cx': 12, 'cnot': 12, 'cy': 13, 'cz': 14, 'ch': 15,
    'swap': 16, 'ccx': 17, 'toffoli': 17,
    'measure': 255, 'barrier': 254, 'reset': 253,
}

# Single-qubit gate matrices (for CPU-side global gate application)
GATE_MATRICES = {
    'h': np.array([[1, 1], [1, -1]], dtype=np.complex64) / np.sqrt(2),
    'x': np.array([[0, 1], [1, 0]], dtype=np.complex64),
    'y': np.array([[0, -1j], [1j, 0]], dtype=np.complex64),
    'z': np.array([[1, 0], [0, -1]], dtype=np.complex64),
    's': np.array([[1, 0], [0, 1j]], dtype=np.complex64),
    't': np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex64),
    'sdg': np.array([[1, 0], [0, -1j]], dtype=np.complex64),
    'tdg': np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=np.complex64),
}


def get_parametric_matrix(gate_name: str, params: list) -> np.ndarray:
    """Build 2x2 matrix for parametric single-qubit gates."""
    if gate_name == 'rx':
        theta = float(params[0])
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex64)
    elif gate_name == 'ry':
        theta = float(params[0])
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        return np.array([[c, -s], [s, c]], dtype=np.complex64)
    elif gate_name in ('rz', 'p', 'phase', 'u1'):
        lam = float(params[0])
        return np.array([[1, 0], [0, np.exp(1j * lam)]], dtype=np.complex64)
    else:
        return np.eye(2, dtype=np.complex64)


# ============================================================================
# Shared Memory Manager for Inter-Card Communication
# ============================================================================

class SharedStateManager:
    """
    Manages shared memory regions for inter-card amplitude exchange.
    
    Each card gets a shared memory buffer that other cards can read from.
    During global gate operations:
    1. Cards write their local state to shared memory
    2. Barrier synchronization
    3. Cards read partner's state from shared memory
    4. Apply gate across paired amplitudes
    5. Write result back to local state
    6. Barrier synchronization
    """
    
    def __init__(self, num_cards: int, max_local_size: int):
        """
        Args:
            num_cards: Number of FPGA cards (must be power of 2)
            max_local_size: Maximum number of complex amplitudes per card
        """
        self.num_cards = num_cards
        self.max_local_size = max_local_size
        
        # Each card gets a shared memory array for its local statevector
        # Stored as interleaved float32 (real, imag, real, imag, ...)
        self.shared_arrays = []
        for _ in range(num_cards):
            # mp.Array backed by shared memory
            arr = mp.Array(ctypes.c_float, max_local_size * 2, lock=False)
            self.shared_arrays.append(arr)
        
        # Barriers for synchronization during global gates
        self.pre_barrier = mp.Barrier(num_cards)
        self.post_barrier = mp.Barrier(num_cards)
        
        # Control signals
        self.gate_info = mp.Array(ctypes.c_int, 16, lock=False)
        # [0]: gate_type (0=none, 1=single_global, 2=cx_global_ctrl,
        #                  3=cx_global_tgt, 4=cx_both_global, 5=swap_global)
        # [1]: qubit_a (partition-relative index for single, or control)
        # [2]: qubit_b (target for two-qubit gates)
        # [3]: num_local_qubits
        # [4-7]: float params as int32 bits
        # [8]: gate_name_code
        
        # Flag array: coordinator sets, workers read
        self.execute_flag = mp.Value(ctypes.c_int, 0)
    
    def write_local_state(self, card_id: int, state: np.ndarray):
        """Write a card's local statevector to shared memory."""
        interleaved = np.empty(len(state) * 2, dtype=np.float32)
        interleaved[0::2] = state.real.astype(np.float32)
        interleaved[1::2] = state.imag.astype(np.float32)
        
        arr = self.shared_arrays[card_id]
        arr[:len(interleaved)] = interleaved
    
    def read_local_state(self, card_id: int, size: int) -> np.ndarray:
        """Read a card's local statevector from shared memory."""
        arr = self.shared_arrays[card_id]
        interleaved = np.frombuffer(arr, dtype=np.float32, count=size * 2).copy()
        return interleaved[0::2] + 1j * interleaved[1::2]


# ============================================================================
# Distributed Worker Process
# ============================================================================

def distributed_worker(
    card_id: int,
    num_cards: int,
    num_partition_bits: int,
    xclbin_path: str,
    shared_mgr_arrays: list,       # shared memory arrays
    pre_barrier: mp.Barrier,
    post_barrier: mp.Barrier,
    cmd_queue: mp.Queue,           # commands from coordinator
    result_queue: mp.Queue,        # results back to coordinator
    ready_event: mp.Event,
    shutdown_event: mp.Event,
):
    """
    Worker process for distributed statevector simulation.
    
    This worker owns card `card_id` and holds the local partition of the
    statevector. For local gates, it executes independently. For global 
    gates, it coordinates with other workers via shared memory.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    
    local_state = None   # numpy complex64 array
    device = None
    kernel = None
    hbm_banks = []
    
    try:
        # Initialize FPGA if available
        if XRT_AVAILABLE:
            try:
                device = xrt.device(card_id)
                xclbin_uuid = device.load_xclbin(xclbin_path)
                kernel = xrt.kernel(device, xclbin_uuid, "quantum_simulator_kernel")
                
                max_local = 2 ** (MAX_QUBITS - num_partition_bits)
                per_bank = (max_local + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
                bank_size = per_bank * 8
                
                for i in range(NUM_HBM_BANKS):
                    gid = kernel.group_id(i)
                    bo = xrt.bo(device, bank_size, xrt.bo.flags.normal, gid)
                    hbm_banks.append(bo)
            except Exception as e:
                logger.warning(f"Card {card_id}: FPGA init failed ({e}), using CPU")
                device = None
        
        ready_event.set()
        
        # Main command loop
        while not shutdown_event.is_set():
            try:
                cmd = cmd_queue.get(timeout=0.1)
            except:
                continue
            
            if cmd is None:
                break
            
            cmd_type = cmd[0]
            
            # ---- INIT: Allocate local state for a new circuit ----
            if cmd_type == 'init':
                num_qubits = cmd[1]
                num_local_qubits = num_qubits - num_partition_bits
                local_size = 2 ** num_local_qubits
                
                local_state = np.zeros(local_size, dtype=np.complex64)
                
                # Only card 0 gets the |0...0> amplitude
                if card_id == 0:
                    local_state[0] = 1.0 + 0j
                
                # Write to shared memory
                _write_to_shared(shared_mgr_arrays[card_id], local_state)
                
                if device and kernel and hbm_banks:
                    _write_state_to_hbm(hbm_banks, local_state, num_local_qubits)
                
                result_queue.put(('init_done', card_id))
            
            # ---- LOCAL GATE: Execute on local qubits only (no communication) ----
            elif cmd_type == 'local_gates':
                gate_list = cmd[1]  # list of (gate_name, qubits, params)
                num_local_qubits = cmd[2]
                
                if device and kernel and hbm_banks:
                    # Execute on FPGA
                    local_state = _execute_gates_fpga(
                        device, kernel, hbm_banks, local_state,
                        gate_list, num_local_qubits
                    )
                else:
                    # CPU fallback
                    local_state = _execute_gates_cpu(
                        local_state, gate_list, num_local_qubits
                    )
                
                # Update shared memory
                _write_to_shared(shared_mgr_arrays[card_id], local_state)
                result_queue.put(('local_done', card_id))
            
            # ---- GLOBAL GATE: Requires inter-card communication ----
            elif cmd_type == 'global_gate':
                gate_name = cmd[1]
                gate_qubits = cmd[2]       # original qubit indices
                gate_params = cmd[3]
                num_qubits = cmd[4]
                num_local_qubits = num_qubits - num_partition_bits
                partition_qubits = list(range(num_local_qubits, num_qubits))
                
                # Step 1: Write current state to shared memory
                _write_to_shared(shared_mgr_arrays[card_id], local_state)
                
                # Step 2: Synchronize — all cards must have written
                pre_barrier.wait()
                
                # Step 3: Apply global gate using shared memory
                local_state = _apply_global_gate(
                    card_id, num_cards, num_partition_bits,
                    gate_name, gate_qubits, gate_params,
                    num_qubits, num_local_qubits, partition_qubits,
                    local_state, shared_mgr_arrays
                )
                
                # Step 4: Write result to shared memory
                _write_to_shared(shared_mgr_arrays[card_id], local_state)
                
                # Step 5: Synchronize — all cards must have finished
                post_barrier.wait()
                
                if device and kernel and hbm_banks:
                    _write_state_to_hbm(hbm_banks, local_state, num_local_qubits)
                
                result_queue.put(('global_done', card_id))
            
            # ---- COLLECT: Return local state for measurement ----
            elif cmd_type == 'collect':
                _write_to_shared(shared_mgr_arrays[card_id], local_state)
                result_queue.put(('collect_done', card_id, local_state.tobytes(),
                                  local_state.shape))
        
    except Exception as e:
        logger.error(f"Card {card_id}: Fatal error - {e}")
        import traceback
        traceback.print_exc()
        ready_event.set()
    finally:
        hbm_banks.clear()
        device = None
        kernel = None


# ============================================================================
# Gate Execution Helpers (inside worker process)
# ============================================================================

def _write_to_shared(shared_arr, state: np.ndarray):
    """Write complex state to shared float array."""
    n = len(state)
    interleaved = np.empty(n * 2, dtype=np.float32)
    interleaved[0::2] = state.real.astype(np.float32)
    interleaved[1::2] = state.imag.astype(np.float32)
    shared_arr[:n * 2] = interleaved


def _read_from_shared(shared_arr, size: int) -> np.ndarray:
    """Read complex state from shared float array."""
    raw = np.frombuffer(shared_arr, dtype=np.float32, count=size * 2).copy()
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)


def _execute_gates_cpu(
    state: np.ndarray,
    gate_list: list,
    num_local_qubits: int
) -> np.ndarray:
    """
    Apply a batch of local gates on CPU.
    
    Each gate in gate_list: (gate_name, [local_qubit_indices], [params])
    """
    for gate_name, qubits, params in gate_list:
        if len(qubits) == 1:
            state = _apply_single_qubit_gate_cpu(
                state, gate_name, qubits[0], params, num_local_qubits
            )
        elif len(qubits) == 2:
            state = _apply_two_qubit_gate_cpu(
                state, gate_name, qubits[0], qubits[1], params, num_local_qubits
            )
        elif len(qubits) == 3:
            state = _apply_three_qubit_gate_cpu(
                state, gate_name, qubits, params, num_local_qubits
            )
    return state


def _apply_single_qubit_gate_cpu(
    state: np.ndarray, gate_name: str, qubit: int, 
    params: list, num_qubits: int
) -> np.ndarray:
    """Apply a single-qubit gate to local statevector on CPU."""
    if gate_name in GATE_MATRICES:
        mat = GATE_MATRICES[gate_name]
    else:
        mat = get_parametric_matrix(gate_name, params)
    
    n = len(state)
    stride = 1 << qubit
    
    new_state = state.copy()
    for i in range(0, n, stride * 2):
        for j in range(stride):
            idx0 = i + j
            idx1 = i + j + stride
            a0 = state[idx0]
            a1 = state[idx1]
            new_state[idx0] = mat[0, 0] * a0 + mat[0, 1] * a1
            new_state[idx1] = mat[1, 0] * a0 + mat[1, 1] * a1
    
    return new_state


def _apply_two_qubit_gate_cpu(
    state: np.ndarray, gate_name: str,
    qubit0: int, qubit1: int, params: list,
    num_qubits: int
) -> np.ndarray:
    """Apply a two-qubit gate (CX, CY, CZ, CH, SWAP) on CPU."""
    n = len(state)
    new_state = state.copy()
    
    ctrl, tgt = qubit0, qubit1
    ctrl_mask = 1 << ctrl
    tgt_mask = 1 << tgt
    
    if gate_name in ('cx', 'cnot'):
        for i in range(n):
            if (i & ctrl_mask) and not (i & tgt_mask):
                j = i | tgt_mask
                new_state[i], new_state[j] = state[j], state[i]
    
    elif gate_name == 'cz':
        for i in range(n):
            if (i & ctrl_mask) and (i & tgt_mask):
                new_state[i] = -state[i]
    
    elif gate_name == 'cy':
        for i in range(n):
            if (i & ctrl_mask) and not (i & tgt_mask):
                j = i | tgt_mask
                new_state[i] = 1j * state[j]
                new_state[j] = -1j * state[i]
    
    elif gate_name == 'ch':
        inv_sqrt2 = 1.0 / np.sqrt(2)
        for i in range(n):
            if (i & ctrl_mask):
                if not (i & tgt_mask):
                    j = i | tgt_mask
                    a0, a1 = state[i], state[j]
                    new_state[i] = inv_sqrt2 * (a0 + a1)
                    new_state[j] = inv_sqrt2 * (a0 - a1)
    
    elif gate_name == 'swap':
        for i in range(n):
            b0 = (i >> ctrl) & 1
            b1 = (i >> tgt) & 1
            if b0 != b1:
                j = i ^ ctrl_mask ^ tgt_mask
                if i < j:
                    new_state[i], new_state[j] = state[j], state[i]
    
    elif gate_name == 'cp':
        angle = float(params[0]) if params else 0.0
        phase = np.exp(1j * angle)
        for i in range(n):
            if (i & ctrl_mask) and (i & tgt_mask):
                new_state[i] = phase * state[i]
    
    return new_state


def _apply_three_qubit_gate_cpu(
    state: np.ndarray, gate_name: str,
    qubits: list, params: list, num_qubits: int
) -> np.ndarray:
    """Apply a three-qubit gate (CCX/Toffoli) on CPU."""
    n = len(state)
    new_state = state.copy()
    
    if gate_name in ('ccx', 'toffoli'):
        ctrl0, ctrl1, tgt = qubits[0], qubits[1], qubits[2]
        c0_mask = 1 << ctrl0
        c1_mask = 1 << ctrl1
        tgt_mask = 1 << tgt
        
        for i in range(n):
            if (i & c0_mask) and (i & c1_mask) and not (i & tgt_mask):
                j = i | tgt_mask
                new_state[i], new_state[j] = state[j], state[i]
    
    return new_state


def _apply_global_gate(
    card_id: int,
    num_cards: int,
    num_partition_bits: int,
    gate_name: str,
    gate_qubits: list,
    gate_params: list,
    num_qubits: int,
    num_local_qubits: int,
    partition_qubits: list,
    local_state: np.ndarray,
    shared_arrays: list,
) -> np.ndarray:
    """
    Apply a gate that acts on partition qubits (global gate).
    
    This requires reading other cards' state from shared memory.
    
    Strategy:
    - Single-qubit gate on partition qubit p:
        Cards differ in bit p of their card_id. Find partner card
        (card_id XOR (1 << partition_bit_position)), read its state,
        apply the 2x2 matrix across paired amplitudes.
    
    - Two-qubit gate where one qubit is partition, one is local:
        Similar pairing, but conditional on the local qubit value.
    
    - Two-qubit gate where both qubits are partition:
        Need to read from up to 3 other cards. Apply the 4x4 gate
        across the 4-card amplitude groups.
    """
    local_size = len(local_state)
    
    # Determine which qubits are partition vs local
    partition_set = set(partition_qubits)
    
    is_partition = [q in partition_set for q in gate_qubits]
    num_global = sum(is_partition)
    
    # ---- SINGLE-QUBIT GATE ON PARTITION QUBIT ----
    if len(gate_qubits) == 1 and is_partition[0]:
        qubit = gate_qubits[0]
        # Which partition bit does this qubit correspond to?
        part_bit = qubit - num_local_qubits  # 0-indexed within partition
        
        # Get gate matrix
        if gate_name in GATE_MATRICES:
            mat = GATE_MATRICES[gate_name]
        else:
            mat = get_parametric_matrix(gate_name, gate_params)
        
        # My card_id's bit at part_bit position
        my_bit = (card_id >> part_bit) & 1
        
        # Partner card: flip that bit
        partner_id = card_id ^ (1 << part_bit)
        partner_state = _read_from_shared(shared_arrays[partner_id], local_size)
        
        # Apply 2x2 matrix: mat @ [state_bit0, state_bit1]
        # If my_bit == 0: I'm the "0" row, partner is the "1" row
        # If my_bit == 1: I'm the "1" row, partner is the "0" row
        new_state = np.empty_like(local_state)
        
        if my_bit == 0:
            # new_me   = mat[0,0] * me + mat[0,1] * partner
            new_state = mat[0, 0] * local_state + mat[0, 1] * partner_state
        else:
            # new_me   = mat[1,0] * partner + mat[1,1] * me
            new_state = mat[1, 0] * partner_state + mat[1, 1] * local_state
        
        return new_state.astype(np.complex64)
    
    # ---- TWO-QUBIT GATE: ONE PARTITION, ONE LOCAL ----
    elif len(gate_qubits) == 2 and num_global == 1:
        ctrl_q, tgt_q = gate_qubits[0], gate_qubits[1]
        
        if ctrl_q in partition_set:
            # Control is partition qubit, target is local
            part_bit = ctrl_q - num_local_qubits
            local_qubit = tgt_q
            
            my_ctrl_bit = (card_id >> part_bit) & 1
            
            if gate_name in ('cx', 'cnot'):
                if my_ctrl_bit == 1:
                    # Control is 1 on this card → apply X to target
                    local_state = _apply_single_qubit_gate_cpu(
                        local_state, 'x', local_qubit, [], num_local_qubits
                    )
                # else: control is 0, do nothing
            
            elif gate_name == 'cz':
                if my_ctrl_bit == 1:
                    local_state = _apply_single_qubit_gate_cpu(
                        local_state, 'z', local_qubit, [], num_local_qubits
                    )
            
            elif gate_name == 'cy':
                if my_ctrl_bit == 1:
                    local_state = _apply_single_qubit_gate_cpu(
                        local_state, 'y', local_qubit, [], num_local_qubits
                    )
            
            elif gate_name == 'ch':
                if my_ctrl_bit == 1:
                    local_state = _apply_single_qubit_gate_cpu(
                        local_state, 'h', local_qubit, [], num_local_qubits
                    )
            
            elif gate_name == 'cp':
                if my_ctrl_bit == 1:
                    angle = float(gate_params[0]) if gate_params else 0.0
                    local_state = _apply_single_qubit_gate_cpu(
                        local_state, 'p', local_qubit, [angle], num_local_qubits
                    )
            
            return local_state
        
        else:
            # Target is partition qubit, control is local
            part_bit = tgt_q - num_local_qubits
            local_qubit = ctrl_q
            
            partner_id = card_id ^ (1 << part_bit)
            partner_state = _read_from_shared(shared_arrays[partner_id], local_size)
            
            my_tgt_bit = (card_id >> part_bit) & 1
            
            new_state = local_state.copy()
            ctrl_mask = 1 << local_qubit
            
            if gate_name in ('cx', 'cnot'):
                # For each amplitude where local control qubit = 1,
                # swap amplitudes between this card and partner
                for i in range(local_size):
                    if i & ctrl_mask:
                        if my_tgt_bit == 0:
                            # I hold the |0> target side
                            new_state[i] = partner_state[i]
                        else:
                            # I hold the |1> target side
                            new_state[i] = partner_state[i]
                # More precisely for CX:
                # |c=1, t=0> ↔ |c=1, t=1>
                # Cards with tgt_bit=0 and tgt_bit=1 must exchange
                # amplitudes at indices where ctrl=1
                new_state = local_state.copy()
                for i in range(local_size):
                    if i & ctrl_mask:
                        # Swap with partner for this index
                        new_state[i] = partner_state[i]
                    # else: unchanged
            
            elif gate_name == 'cz':
                # Phase flip when both control=1 and target=1
                new_state = local_state.copy()
                if my_tgt_bit == 1:
                    for i in range(local_size):
                        if i & ctrl_mask:
                            new_state[i] = -local_state[i]
            
            elif gate_name == 'cp':
                angle = float(gate_params[0]) if gate_params else 0.0
                phase = np.exp(1j * np.complex64(angle))
                new_state = local_state.copy()
                if my_tgt_bit == 1:
                    for i in range(local_size):
                        if i & ctrl_mask:
                            new_state[i] = phase * local_state[i]
            
            return new_state.astype(np.complex64)
    
    # ---- TWO-QUBIT GATE: BOTH PARTITION ----
    elif len(gate_qubits) == 2 and num_global == 2:
        q0, q1 = gate_qubits[0], gate_qubits[1]
        part_bit0 = q0 - num_local_qubits
        part_bit1 = q1 - num_local_qubits
        
        # Read all relevant card states
        # For CX(ctrl=q0, tgt=q1): swap cards where ctrl bit=1
        # between tgt_bit=0 and tgt_bit=1
        
        if gate_name in ('cx', 'cnot'):
            ctrl_pbit = part_bit0
            tgt_pbit = part_bit1
            
            my_ctrl = (card_id >> ctrl_pbit) & 1
            my_tgt = (card_id >> tgt_pbit) & 1
            
            if my_ctrl == 1:
                # Need to swap with partner that differs in tgt bit
                partner_id = card_id ^ (1 << tgt_pbit)
                partner_state = _read_from_shared(shared_arrays[partner_id], local_size)
                return partner_state.astype(np.complex64)
            else:
                return local_state  # Unchanged
        
        elif gate_name == 'cz':
            my_bit0 = (card_id >> part_bit0) & 1
            my_bit1 = (card_id >> part_bit1) & 1
            if my_bit0 == 1 and my_bit1 == 1:
                return (-local_state).astype(np.complex64)
            return local_state
        
        elif gate_name == 'swap':
            my_bit0 = (card_id >> part_bit0) & 1
            my_bit1 = (card_id >> part_bit1) & 1
            if my_bit0 != my_bit1:
                partner_id = card_id ^ (1 << part_bit0) ^ (1 << part_bit1)
                partner_state = _read_from_shared(shared_arrays[partner_id], local_size)
                return partner_state.astype(np.complex64)
            return local_state
        
        elif gate_name == 'cp':
            angle = float(gate_params[0]) if gate_params else 0.0
            my_bit0 = (card_id >> part_bit0) & 1
            my_bit1 = (card_id >> part_bit1) & 1
            if my_bit0 == 1 and my_bit1 == 1:
                phase = np.exp(1j * np.complex64(angle))
                return (phase * local_state).astype(np.complex64)
            return local_state
    
    # ---- THREE-QUBIT: CCX with partition qubit(s) ----
    elif len(gate_qubits) == 3 and gate_name in ('ccx', 'toffoli'):
        ctrl0, ctrl1, tgt = gate_qubits
        
        # Identify which are partition vs local
        ctrl0_part = ctrl0 in partition_set
        ctrl1_part = ctrl1 in partition_set
        tgt_part = tgt in partition_set
        
        # Case: both controls are partition, target is local
        if ctrl0_part and ctrl1_part and not tgt_part:
            pb0 = ctrl0 - num_local_qubits
            pb1 = ctrl1 - num_local_qubits
            my_c0 = (card_id >> pb0) & 1
            my_c1 = (card_id >> pb1) & 1
            if my_c0 == 1 and my_c1 == 1:
                local_state = _apply_single_qubit_gate_cpu(
                    local_state, 'x', tgt, [], num_local_qubits
                )
            return local_state
        
        # Case: one control partition, one control local, target local
        elif (ctrl0_part != ctrl1_part) and not tgt_part:
            if ctrl0_part:
                pbit = ctrl0 - num_local_qubits
                local_ctrl = ctrl1
            else:
                pbit = ctrl1 - num_local_qubits
                local_ctrl = ctrl0
            
            my_pctrl = (card_id >> pbit) & 1
            if my_pctrl == 1:
                local_state = _apply_two_qubit_gate_cpu(
                    local_state, 'cx', local_ctrl, tgt, [], num_local_qubits
                )
            return local_state
        
        # Other cases: fall through to generic approach
        # (target is partition qubit — requires inter-card exchange)
        else:
            # Generic: reconstruct full state, apply, redistribute
            # This is slower but handles all edge cases
            return _apply_global_gate_generic(
                card_id, num_cards, num_partition_bits,
                gate_name, gate_qubits, gate_params,
                num_qubits, num_local_qubits,
                local_state, shared_arrays
            )
    
    # ---- FALLBACK: Generic approach ----
    return _apply_global_gate_generic(
        card_id, num_cards, num_partition_bits,
        gate_name, gate_qubits, gate_params,
        num_qubits, num_local_qubits,
        local_state, shared_arrays
    )


def _apply_global_gate_generic(
    card_id, num_cards, num_partition_bits,
    gate_name, gate_qubits, gate_params,
    num_qubits, num_local_qubits,
    local_state, shared_arrays
):
    """
    Generic global gate: reconstruct the full state from all cards,
    apply gate, extract this card's partition.
    
    This is the slow path — used only for complex multi-qubit gates
    spanning partition boundaries that don't have optimized paths.
    """
    local_size = len(local_state)
    full_size = local_size * num_cards
    
    # Reconstruct full statevector
    full_state = np.zeros(full_size, dtype=np.complex64)
    for cid in range(num_cards):
        card_state = _read_from_shared(shared_arrays[cid], local_size)
        offset = cid * local_size
        full_state[offset:offset + local_size] = card_state
    
    # Apply gate on full state
    if len(gate_qubits) == 1:
        full_state = _apply_single_qubit_gate_cpu(
            full_state, gate_name, gate_qubits[0], gate_params, num_qubits
        )
    elif len(gate_qubits) == 2:
        full_state = _apply_two_qubit_gate_cpu(
            full_state, gate_name, gate_qubits[0], gate_qubits[1],
            gate_params, num_qubits
        )
    elif len(gate_qubits) == 3:
        full_state = _apply_three_qubit_gate_cpu(
            full_state, gate_name, gate_qubits, gate_params, num_qubits
        )
    
    # Extract my partition
    offset = card_id * local_size
    return full_state[offset:offset + local_size].astype(np.complex64)


def _write_state_to_hbm(hbm_banks, state, num_local_qubits):
    """Write local state to FPGA HBM banks (interleaved)."""
    state_size = len(state)
    per_bank = (state_size + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
    
    for bank_id, bank in enumerate(hbm_banks):
        buf = np.zeros(per_bank * 2, dtype=np.float32)
        
        indices = np.arange(bank_id, state_size, NUM_HBM_BANKS)
        for local_idx, global_idx in enumerate(indices):
            if global_idx < state_size:
                buf[local_idx * 2] = state[global_idx].real
                buf[local_idx * 2 + 1] = state[global_idx].imag
        
        bank.write(buf.tobytes(), 0)
        bank.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
                   len(buf.tobytes()), 0)


def _execute_gates_fpga(device, kernel, hbm_banks, state, gate_list,
                         num_local_qubits):
    """
    Execute local gates on FPGA.
    
    Encodes gate_list to the FPGA instruction format and runs the kernel.
    Falls back to CPU if encoding fails.
    """
    try:
        encoded = []
        for gate_name, qubits, params in gate_list:
            gate_code = GATE_TYPES.get(gate_name, 255)
            if gate_code == 255:
                continue
            
            gate_data = [0] * 8
            gate_data[0] = gate_code
            gate_data[1] = qubits[0] if len(qubits) > 0 else 0
            gate_data[2] = qubits[1] if len(qubits) > 1 else -1
            gate_data[3] = qubits[2] if len(qubits) > 2 else -1
            
            if params:
                for i, p in enumerate(params[:3]):
                    gate_data[4 + i] = int(np.float32(float(p)).view(np.int32))
            
            encoded.extend(gate_data)
        
        if not encoded:
            return state
        
        gate_seq = np.array(encoded, dtype=np.int32)
        num_gates = len(encoded) // 8
        
        gate_size = len(gate_seq) * 4
        gate_bo = xrt.bo(device, gate_size, xrt.bo.flags.normal,
                          kernel.group_id(16))
        gate_bo.write(gate_seq.tobytes(), 0)
        gate_bo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
                      gate_size, 0)
        
        run = kernel(
            *hbm_banks[:16],
            gate_bo,
            num_gates,
            num_local_qubits
        )
        run.wait()
        
        # Read back
        state_size = 2 ** num_local_qubits
        per_bank = (state_size + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
        new_state = np.zeros(state_size, dtype=np.complex64)
        
        for bank_id, bank in enumerate(hbm_banks):
            bytes_to_read = per_bank * 8
            bank.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE,
                       bytes_to_read, 0)
            buf = bank.map()
            raw = np.frombuffer(buf, dtype=np.float32, count=per_bank * 2)
            cplx = raw[0::2] + 1j * raw[1::2]
            
            indices = np.arange(bank_id, state_size, NUM_HBM_BANKS)
            valid = min(len(cplx), len(indices))
            new_state[indices[:valid]] = cplx[:valid]
        
        return new_state
        
    except Exception as e:
        logger.warning(f"FPGA execution failed, CPU fallback: {e}")
        return _execute_gates_cpu(state, gate_list, num_local_qubits)


# ============================================================================
# Main Distributed Simulator Class
# ============================================================================

class FPGADistributedSimulator:
    """
    Distributed Single-Circuit Multi-FPGA Quantum Simulator.
    
    Partitions one circuit's statevector across K FPGA cards.
    Supports up to (MAX_QUBITS + log2(K)) effective qubits.
    
    Usage:
        sim = FPGADistributedSimulator(num_cards=4)
        result = sim.run(circuit, shots=4096)
        sim.shutdown()
    
    Gate handling:
        - Gates on local qubits (0 to N-k-1): executed independently
          on each card with no inter-card communication
        - Gates on partition qubits (N-k to N-1): require inter-card
          amplitude exchange via shared memory + barrier sync
    """
    
    def __init__(
        self,
        xclbin_path: Optional[str] = None,
        num_cards: int = 4,
    ):
        if num_cards not in (1, 2, 4, 8, 16):
            raise ValueError("num_cards must be a power of 2 (1, 2, 4, 8, 16)")
        
        if xclbin_path is None:
            xclbin_path = "<HOME>/fpga/lib/python3.8/site-packages/qiskit_aer/backends/multi_fpga_statevector/quantum_simulator_kernel.xclbin"
        
        if not os.path.exists(xclbin_path):
            raise FileNotFoundError(f"XCLBIN not found: {xclbin_path}")
        
        self.num_cards = num_cards
        self.num_partition_bits = int(np.log2(num_cards))
        self.xclbin_path = os.path.abspath(xclbin_path)
        self._shutdown_called = False
        
        # Maximum local state size (amplitudes per card)
        self.max_local_size = 2 ** (MAX_QUBITS - self.num_partition_bits)
        
        # Shared memory for inter-card communication
        self.shared_arrays = []
        for _ in range(num_cards):
            arr = mp.Array(ctypes.c_float, self.max_local_size * 2, lock=False)
            self.shared_arrays.append(arr)
        
        self.pre_barrier = mp.Barrier(num_cards)
        self.post_barrier = mp.Barrier(num_cards)
        
        # Worker infrastructure
        self.cmd_queues: List[mp.Queue] = []
        self.result_queue = mp.Queue()
        self.ready_events: List[mp.Event] = []
        self.shutdown_events: List[mp.Event] = []
        self.workers: List[Process] = []
        
        self._spawn_workers()
        self._wait_for_workers()
        
        atexit.register(self.shutdown)
        
        active = sum(1 for w in self.workers if w.is_alive())
        logger.debug(
            f"FPGADistributedSimulator ready: {active}/{num_cards} cards, "
            f"{self.num_partition_bits} partition bits"
        )
    
    def _spawn_workers(self):
        for card_id in range(self.num_cards):
            cmd_q = mp.Queue()
            ready_ev = mp.Event()
            shut_ev = mp.Event()
            
            w = Process(
                target=distributed_worker,
                args=(
                    card_id,
                    self.num_cards,
                    self.num_partition_bits,
                    self.xclbin_path,
                    self.shared_arrays,
                    self.pre_barrier,
                    self.post_barrier,
                    cmd_q,
                    self.result_queue,
                    ready_ev,
                    shut_ev,
                ),
                daemon=True,
            )
            w.start()
            
            self.cmd_queues.append(cmd_q)
            self.ready_events.append(ready_ev)
            self.shutdown_events.append(shut_ev)
            self.workers.append(w)
    
    def _wait_for_workers(self, timeout=60.0):
        start = time.time()
        for i, ev in enumerate(self.ready_events):
            remaining = timeout - (time.time() - start)
            if remaining <= 0 or not ev.wait(timeout=max(remaining, 0.1)):
                logger.warning(f"Card {i}: init timeout")
    
    def run(
        self,
        circuit,
        shots: int = 4096,
        **kwargs,
    ) -> 'DistributedResult':
        """
        Run a single quantum circuit distributed across all FPGA cards.
        
        The circuit's statevector is partitioned:
        - Top k qubits (partition qubits) determine which card holds
          each amplitude
        - Bottom (N-k) qubits are "local" to each card
        
        Returns:
            DistributedResult with counts and optional statevector
        """
        if self._shutdown_called:
            raise RuntimeError("Simulator shut down")
        
        num_qubits = circuit.num_qubits
        num_local = num_qubits - self.num_partition_bits
        
        if num_qubits < self.num_partition_bits + 1:
            raise ValueError(
                f"Circuit has {num_qubits} qubits but distribution across "
                f"{self.num_cards} cards requires at least "
                f"{self.num_partition_bits + 1} qubits"
            )
        
        if num_qubits > MAX_QUBITS:
            raise ValueError(f"Circuit has {num_qubits} qubits, max is {MAX_QUBITS}")
        
        start_time = time.time()
        
        # Partition qubits: the top k qubits
        partition_qubits = set(range(num_local, num_qubits))
        
        # Parse circuit into gate sequence
        gate_sequence = self._parse_circuit(circuit)
        measured_qubits = self._get_measured_qubits(circuit)
        
        # ---- Step 1: Initialize local states ----
        self._broadcast_cmd(('init', num_qubits))
        self._wait_all_responses('init_done')
        
        # ---- Step 2: Execute gates ----
        # Batch consecutive local gates together for efficiency
        local_batch = []
        
        for gate_name, qubits, params in gate_sequence:
            is_global = any(q in partition_qubits for q in qubits)
            
            if not is_global:
                # Accumulate local gate
                local_batch.append((gate_name, qubits, params))
            else:
                # Flush any pending local gates first
                if local_batch:
                    self._execute_local_batch(local_batch, num_local)
                    local_batch = []
                
                # Execute global gate (synchronized across all cards)
                self._execute_global_gate(
                    gate_name, qubits, params, num_qubits
                )
        
        # Flush remaining local gates
        if local_batch:
            self._execute_local_batch(local_batch, num_local)
        
        # ---- Step 3: Collect results ----
        self._broadcast_cmd(('collect',))
        
        local_states = [None] * self.num_cards
        for _ in range(self.num_cards):
            resp = self.result_queue.get(timeout=60)
            if resp[0] == 'collect_done':
                cid = resp[1]
                sv_bytes = resp[2]
                sv_shape = resp[3]
                local_states[cid] = np.frombuffer(
                    sv_bytes, dtype=np.complex64
                ).copy().reshape(sv_shape)
        
        # Assemble full statevector
        local_size = 2 ** num_local
        full_statevector = np.zeros(2 ** num_qubits, dtype=np.complex64)
        for cid in range(self.num_cards):
            if local_states[cid] is not None:
                offset = cid * local_size
                full_statevector[offset:offset + local_size] = local_states[cid]
        
        # Normalize
        norm = np.linalg.norm(full_statevector)
        if norm > 1e-10:
            full_statevector = full_statevector / norm
        
        # ---- Step 4: Sample measurements ----
        counts = self._sample(full_statevector, num_qubits, measured_qubits, shots)
        
        exec_time = time.time() - start_time
        
        return DistributedResult(
            counts=counts,
            statevector=full_statevector,
            execution_time=exec_time,
            num_qubits=num_qubits,
            num_cards=self.num_cards,
            shots=shots,
            circuit_name=getattr(circuit, 'name', 'unnamed'),
        )
    
    def _parse_circuit(self, circuit) -> List[Tuple[str, list, list]]:
        """Parse Qiskit circuit into (gate_name, qubits, params) list."""
        gates = []
        for inst in circuit.data:
            name = inst.operation.name.lower()
            if name in ('measure', 'barrier', 'reset'):
                continue
            
            try:
                if hasattr(circuit, 'find_bit'):
                    qubits = [circuit.find_bit(q).index for q in inst.qubits]
                else:
                    qubits = [circuit.qubits.index(q) for q in inst.qubits]
            except Exception:
                qubits = list(range(len(inst.qubits)))
            
            params = [float(p) for p in getattr(inst.operation, 'params', [])]
            gates.append((name, qubits, params))
        
        return gates
    
    def _get_measured_qubits(self, circuit) -> List[int]:
        """Extract measured qubit indices from circuit."""
        measured = []
        for inst in circuit.data:
            if inst.operation.name.lower() == 'measure':
                try:
                    if hasattr(circuit, 'find_bit'):
                        qs = [circuit.find_bit(q).index for q in inst.qubits]
                    else:
                        qs = [circuit.qubits.index(q) for q in inst.qubits]
                except Exception:
                    qs = list(range(len(inst.qubits)))
                for q in qs:
                    if q not in measured:
                        measured.append(q)
        if not measured:
            measured = list(range(circuit.num_qubits))
        return measured
    
    def _broadcast_cmd(self, cmd):
        """Send command to all worker cards."""
        for q in self.cmd_queues:
            q.put(cmd)
    
    def _wait_all_responses(self, expected_type, timeout=120):
        """Wait for all cards to respond."""
        received = 0
        while received < self.num_cards:
            resp = self.result_queue.get(timeout=timeout)
            if resp[0] == expected_type:
                received += 1
    
    def _execute_local_batch(self, gate_list, num_local_qubits):
        """Send a batch of local gates to all cards for parallel execution."""
        self._broadcast_cmd(('local_gates', gate_list, num_local_qubits))
        self._wait_all_responses('local_done')
    
    def _execute_global_gate(self, gate_name, qubits, params, num_qubits):
        """Execute a global gate requiring inter-card synchronization."""
        cmd = ('global_gate', gate_name, qubits, params, num_qubits)
        self._broadcast_cmd(cmd)
        self._wait_all_responses('global_done')
    
    def _sample(
        self, statevector, num_qubits, measured_qubits, shots
    ) -> Dict[str, int]:
        """Sample measurement outcomes from full statevector."""
        probs = np.abs(statevector) ** 2
        total = np.sum(probs)
        if total > 0:
            probs = probs / total
        else:
            probs = np.ones(len(probs)) / len(probs)
        
        probs = np.maximum(probs, 0)
        probs = probs / np.sum(probs)
        
        meas = sorted(measured_qubits, reverse=True) if measured_qubits \
            else list(range(num_qubits - 1, -1, -1))
        
        rng = np.random.default_rng()
        samples = rng.choice(len(statevector), size=shots, p=probs)
        
        counts = {}
        for idx in samples:
            full_str = format(idx, f'0{num_qubits}b')
            outcome = ''.join(full_str[num_qubits - 1 - q] for q in meas)
            counts[outcome] = counts.get(outcome, 0) + 1
        
        return counts
    
    def get_card_stats(self) -> List[Dict]:
        return [
            {
                'card_id': i,
                'alive': self.workers[i].is_alive(),
                'pid': self.workers[i].pid,
            }
            for i in range(self.num_cards)
        ]
    
    def shutdown(self):
        if self._shutdown_called:
            return
        self._shutdown_called = True
        
        for ev in self.shutdown_events:
            ev.set()
        
        for q in self.cmd_queues:
            try:
                q.put_nowait(None)
            except:
                pass
        
        for w in self.workers:
            w.join(timeout=2)
            if w.is_alive():
                w.terminate()
                w.join(timeout=1)
        
        for q in self.cmd_queues:
            try:
                while not q.empty():
                    q.get_nowait()
            except:
                pass
        try:
            while not self.result_queue.empty():
                self.result_queue.get_nowait()
        except:
            pass
    
    def __del__(self):
        try:
            self.shutdown()
        except:
            pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.shutdown()
        return False


# ============================================================================
# Result Class
# ============================================================================

class DistributedResult:
    """Result container for distributed simulation."""
    
    def __init__(self, counts, statevector, execution_time, num_qubits,
                 num_cards, shots, circuit_name):
        self.counts = counts
        self.statevector = statevector
        self.execution_time = execution_time
        self.num_qubits = num_qubits
        self.num_cards = num_cards
        self.shots = shots
        self.circuit_name = circuit_name
    
    def get_counts(self) -> Dict[str, int]:
        return self.counts
    
    def get_statevector(self) -> np.ndarray:
        return self.statevector
    
    def get_execution_time(self) -> float:
        return self.execution_time
    
    def success(self) -> bool:
        return len(self.counts) > 0


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("FPGA Distributed Statevector Simulator")
    print("=" * 50)
    print(f"XRT Available:    {XRT_AVAILABLE}")
    print(f"Max Qubits:       {MAX_QUBITS}")
    print(f"HBM Banks/Card:   {NUM_HBM_BANKS}")
    print()
    print("Architecture:")
    print("  - Statevector partitioned across K cards")
    print("  - Top log2(K) qubits = partition index")
    print("  - Local gates: no communication")
    print("  - Global gates: inter-card amplitude exchange")
    print()
    print("Usage:")
    print("  from fpga_distributed_statevector import FPGADistributedSimulator")
    print("  sim = FPGADistributedSimulator(num_cards=4)")
    print("  result = sim.run(circuit, shots=4096)")
    print("  print(result.get_counts())")
    print("  sim.shutdown()")