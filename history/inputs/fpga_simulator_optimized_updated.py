# import time
# import numpy as np
# from typing import List, Tuple, Dict
# import os
# import pyxrt as xrt
# from datetime import datetime
# import uuid

# from qiskit.result import Result
# from qiskit.providers.models import QasmBackendConfiguration

# try:
#     from qiskit_aer.version import __version__
# except ImportError:
#     __version__ = "0.1.0"

# # Gate type IDs matching the compiled FPGA kernel
# GATE_H=0; GATE_X=1; GATE_Y=2; GATE_Z=3
# GATE_S=4; GATE_T=5; GATE_SDG=6; GATE_TDG=7
# GATE_RX=8; GATE_RY=9; GATE_RZ=10; GATE_P=11
# GATE_CZ=14; GATE_SX=18; GATE_SXDG=19
# GATE_U1=20; GATE_U2=21; GATE_U3=22; GATE_ID=23
# GATE_ISWAP=28

# # Gates verified working as native kernel operations in the compiled xclbin.
# # Only single-qubit gates + CZ + iSWAP are sent directly to the kernel.
# # All other multi-qubit gates are decomposed into these primitives.
# DIRECT_GATE_TYPES = {
#     'h':GATE_H,'x':GATE_X,'y':GATE_Y,'z':GATE_Z,
#     's':GATE_S,'t':GATE_T,'sdg':GATE_SDG,'tdg':GATE_TDG,
#     'rx':GATE_RX,'ry':GATE_RY,'rz':GATE_RZ,
#     'p':GATE_P,'phase':GATE_P,'u1':GATE_U1,
#     'sx':GATE_SX,'sxdg':GATE_SXDG,
#     'u2':GATE_U2,'u3':GATE_U3,'u':GATE_U3,
#     'id':GATE_ID,'i':GATE_ID,
#     'cz':GATE_CZ,'iswap':GATE_ISWAP,
# }

# NUM_HBM_BANKS = 16
# MAX_QUBITS_FPGA = 30

# def _g(gid, q0, q1=-1, q2=-1, p0=0.0, p1=0.0, p2=0.0):
#     d=[0]*8; d[0]=gid; d[1]=q0; d[2]=q1; d[3]=q2
#     if p0!=0.0: d[4]=int(np.float32(p0).view(np.int32))
#     if p1!=0.0: d[5]=int(np.float32(p1).view(np.int32))
#     if p2!=0.0: d[6]=int(np.float32(p2).view(np.int32))
#     return d

# # ============================================================
# # Gate decompositions into verified primitives (H, CZ, single-qubit)
# # CX is the fundamental 2-qubit building block:
# #   CX(c,t) = H(t) . CZ(c,t) . H(t)
# # ============================================================

# def _cx(c,t):
#     """CNOT decomposed as H . CZ . H on target."""
#     return [_g(GATE_H,t), _g(GATE_CZ,c,t), _g(GATE_H,t)]

# def _cy(c,t):
#     """CY = Sdg(t) . CX(c,t) . S(t)"""
#     o=[_g(GATE_SDG,t)]; o.extend(_cx(c,t)); o.append(_g(GATE_S,t)); return o

# def _ch(c,t):
#     """Controlled-Hadamard decomposition.
    
#     CH = S(t) . H(t) . T(t) . CX(c,t) . Tdg(t) . H(t) . Sdg(t)
    
#     Verified: control=|1> applies H to target; control=|0> is identity.
#     """
#     o = [_g(GATE_S, t), _g(GATE_H, t), _g(GATE_T, t)]
#     o.extend(_cx(c, t))
#     o.extend([_g(GATE_TDG, t), _g(GATE_H, t), _g(GATE_SDG, t)])
#     return o

# def _swap(a,b):
#     """SWAP = CX(a,b) . CX(b,a) . CX(a,b)"""
#     o=[]; o.extend(_cx(a,b)); o.extend(_cx(b,a)); o.extend(_cx(a,b)); return o

# def _cp(c,t,lam):
#     """Controlled-Phase gate."""
#     o=[_g(GATE_P,c,-1,-1,lam/2), _g(GATE_P,t,-1,-1,lam/2)]
#     o.extend(_cx(c,t)); o.append(_g(GATE_P,t,-1,-1,-lam/2)); o.extend(_cx(c,t))
#     return o

# def _crx(c,t,theta):
#     """Controlled-RX gate."""
#     o=[_g(GATE_RZ,t,-1,-1,np.pi/2), _g(GATE_RY,t,-1,-1,theta/2)]
#     o.extend(_cx(c,t)); o.append(_g(GATE_RY,t,-1,-1,-theta/2))
#     o.extend(_cx(c,t)); o.append(_g(GATE_RZ,t,-1,-1,-np.pi/2))
#     return o

# def _cry(c,t,theta):
#     """Controlled-RY gate."""
#     o=[_g(GATE_RY,t,-1,-1,theta/2)]
#     o.extend(_cx(c,t)); o.append(_g(GATE_RY,t,-1,-1,-theta/2)); o.extend(_cx(c,t))
#     return o

# def _crz(c,t,lam):
#     """Controlled-RZ gate."""
#     o=[_g(GATE_RZ,t,-1,-1,lam/2)]
#     o.extend(_cx(c,t)); o.append(_g(GATE_RZ,t,-1,-1,-lam/2)); o.extend(_cx(c,t))
#     return o

# def _csx(c,t):
#     """Controlled-SX gate."""
#     o=[_g(GATE_P,c,-1,-1,np.pi/4)]; o.extend(_crx(c,t,np.pi/2)); return o

# def _ecr(q0,q1):
#     """ECR (Echoed Cross-Resonance) gate."""
#     o=[_g(GATE_H,q0), _g(GATE_X,q1)]
#     o.extend(_cx(q0,q1))
#     o.append(_g(GATE_RZ,q1,-1,-1,-np.pi/2))
#     o.extend(_cx(q0,q1))
#     o.append(_g(GATE_H,q0))
#     return o

# def _rxx(q0,q1,theta):
#     """RXX gate: exp(-i*theta/2 * XX)."""
#     o=[_g(GATE_H,q0),_g(GATE_H,q1)]
#     o.extend(_cx(q0,q1)); o.append(_g(GATE_RZ,q1,-1,-1,theta))
#     o.extend(_cx(q0,q1)); o.extend([_g(GATE_H,q0),_g(GATE_H,q1)]); return o

# def _ryy(q0,q1,theta):
#     """RYY gate: exp(-i*theta/2 * YY)."""
#     pi2=np.pi/2; o=[_g(GATE_RX,q0,-1,-1,pi2),_g(GATE_RX,q1,-1,-1,pi2)]
#     o.extend(_cx(q0,q1)); o.append(_g(GATE_RZ,q1,-1,-1,theta))
#     o.extend(_cx(q0,q1)); o.extend([_g(GATE_RX,q0,-1,-1,-pi2),_g(GATE_RX,q1,-1,-1,-pi2)])
#     return o

# def _rzz(q0,q1,theta):
#     """RZZ gate: exp(-i*theta/2 * ZZ)."""
#     o=[]; o.extend(_cx(q0,q1)); o.append(_g(GATE_RZ,q1,-1,-1,theta))
#     o.extend(_cx(q0,q1)); return o

# def _dcx(q0,q1):
#     """DCX = CX(q0,q1) then CX(q1,q0)."""
#     o=[]; o.extend(_cx(q0,q1)); o.extend(_cx(q1,q0)); return o

# def _ccx(c1,c2,t):
#     """Toffoli (CCX) gate."""
#     o=[_g(GATE_H,t)]
#     o.extend(_cx(c2,t)); o.append(_g(GATE_TDG,t))
#     o.extend(_cx(c1,t)); o.append(_g(GATE_T,t))
#     o.extend(_cx(c2,t)); o.append(_g(GATE_TDG,t))
#     o.extend(_cx(c1,t)); o.extend([_g(GATE_T,c2),_g(GATE_T,t),_g(GATE_H,t)])
#     o.extend(_cx(c1,c2)); o.extend([_g(GATE_T,c1),_g(GATE_TDG,c2)])
#     o.extend(_cx(c1,c2)); return o


# class QuantumFPGACircuit:
#     def __init__(self, xclbin_path: str):
#         self.xclbin_path = xclbin_path
#         if not os.path.exists(xclbin_path):
#             raise RuntimeError(f"XCLBIN not found: {xclbin_path}")
#         self._init_xrt()
#         self._allocate_hbm_banks()
#         self.circuit_operations = []
#         self.measurement_operations = []
    
#     def _init_xrt(self):
#         try:
#             self.device = xrt.device(0)
#             self.uuid = self.device.load_xclbin(self.xclbin_path)
#             self.kernel = xrt.kernel(self.device, self.uuid, "quantum_simulator_kernel")
#         except Exception as e:
#             raise RuntimeError(f"FPGA initialization failed: {e}")
    
#     def _allocate_hbm_banks(self):
#         self.hbm_banks = []
#         max_amp = (2**30 + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
#         buf_size = max_amp * 8
#         for i in range(NUM_HBM_BANKS):
#             gid = self.kernel.group_id(i)
#             self.hbm_banks.append(xrt.bo(self.device, buf_size, xrt.bo.flags.normal, gid))

#     def _distribute_statevector(self, sv):
#         state_size = len(sv)
#         amp_per_bank = (state_size + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
#         sv = sv.astype(np.complex64)
#         for bid in range(NUM_HBM_BANKS):
#             bd = [sv[i] for i in range(bid, state_size, NUM_HBM_BANKS)]
#             while len(bd) < amp_per_bank: bd.append(0.0+0.0j)
#             ba = np.array(bd, dtype=np.complex64)
#             ri = np.empty(len(ba)*2, dtype=np.float32)
#             ri[0::2]=ba.real; ri[1::2]=ba.imag
#             buf = self.hbm_banks[bid].map()
#             np.frombuffer(buf, dtype=np.float32, count=len(ri))[:] = ri
#             self.hbm_banks[bid].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(ri)*4, 0)

#     def _collect_statevector(self, nq):
#         ss = 2**nq; sv = np.zeros(ss, dtype=np.complex64)
#         apb = (ss + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
#         for bid in range(NUM_HBM_BANKS):
#             tsz = apb * 2 * 4
#             self.hbm_banks[bid].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, tsz, 0)
#             buf = self.hbm_banks[bid].map()
#             ri = np.frombuffer(buf, dtype=np.float32, count=apb*2).copy()
#             bd = ri[0::2] + 1j*ri[1::2]
#             for idx, amp in enumerate(bd):
#                 gi = bid + idx*NUM_HBM_BANKS
#                 if gi < ss: sv[gi] = amp
#         return sv
        
#     def _encode_gate_sequence(self, gates):
#         encoded = []
#         for gate_name, qubits, params in gates:
#             if gate_name.lower() == 'measure': continue
#             gl = gate_name.lower()
#             decomposed = None

#             # ---- Multi-qubit gates: decompose into verified primitives ----
#             if gl in ('cx','cnot'):
#                 decomposed = _cx(qubits[0],qubits[1])
#             elif gl=='cy':
#                 decomposed = _cy(qubits[0],qubits[1])
#             elif gl=='ch':
#                 decomposed = _ch(qubits[0],qubits[1])
#             elif gl=='swap':
#                 decomposed = _swap(qubits[0],qubits[1])
#             elif gl in ('cp','cphase'):
#                 decomposed = _cp(qubits[0],qubits[1],float(params[0]) if params else 0.0)
#             elif gl=='crx':
#                 decomposed = _crx(qubits[0],qubits[1],float(params[0]) if params else 0.0)
#             elif gl=='cry':
#                 decomposed = _cry(qubits[0],qubits[1],float(params[0]) if params else 0.0)
#             elif gl=='crz':
#                 decomposed = _crz(qubits[0],qubits[1],float(params[0]) if params else 0.0)
#             elif gl=='csx':
#                 decomposed = _csx(qubits[0],qubits[1])
#             elif gl=='ecr':
#                 decomposed = _ecr(qubits[0],qubits[1])
#             elif gl=='rxx':
#                 decomposed = _rxx(qubits[0],qubits[1],float(params[0]) if params else 0.0)
#             elif gl=='ryy':
#                 decomposed = _ryy(qubits[0],qubits[1],float(params[0]) if params else 0.0)
#             elif gl=='rzz':
#                 decomposed = _rzz(qubits[0],qubits[1],float(params[0]) if params else 0.0)
#             elif gl=='dcx':
#                 decomposed = _dcx(qubits[0],qubits[1])
#             elif gl in ('ccx','toffoli','ccnot'):
#                 decomposed = _ccx(qubits[0],qubits[1],qubits[2])
            
#             if decomposed is not None:
#                 for g in decomposed:
#                     encoded.extend(g)
#                 continue
            
#             # ---- Direct gates (single-qubit + CZ + iSWAP) ----
#             gt = DIRECT_GATE_TYPES.get(gl, 255)
#             if gt == 255:
#                 print(f"WARNING: Unknown gate '{gate_name}', skipping")
#                 continue
#             gd=[0]*8; gd[0]=gt
#             gd[1]=qubits[0] if len(qubits)>0 else 0
#             gd[2]=qubits[1] if len(qubits)>1 else -1
#             gd[3]=qubits[2] if len(qubits)>2 else -1
#             if params:
#                 for i,p in enumerate(params[:3]): gd[4+i]=int(np.float32(p).view(np.int32))
#             encoded.extend(gd)
#         if len(encoded)==0: encoded.extend(_g(GATE_ID,0))
#         return np.array(encoded, dtype=np.int32)
    
#     def measure_qubit(self, state, qubit):
#         nq=int(np.log2(len(state))); p0=p1=0.0
#         for i in range(len(state)):
#             p=abs(state[i])**2
#             if ((i>>qubit)&1)==0: p0+=p
#             else: p1+=p
#         t=p0+p1
#         if t>0: p0/=t; p1/=t
#         self.measurement_operations.append((qubit,(p0,p1)))
#         return {"0":p0,"1":p1}
    
#     def run_circuit(self, num_qubits, gates, shots=1024):
#         t0=time.time(); self.circuit_operations=[]; self.measurement_operations=[]
#         ss=2**num_qubits; init=np.zeros(ss,dtype=np.complex64); init[0]=1.0
#         self._distribute_statevector(init)
#         gs=self._encode_gate_sequence(gates); ng=len(gs)//8
#         for gn,qb,pm in gates:
#             if gn.lower()!='measure': self.circuit_operations.append((gn,qb,pm))
#         gbs=len(gs)*4
#         gbo=xrt.bo(self.device,gbs,xrt.bo.flags.normal,self.kernel.group_id(16))
#         buf=gbo.map(); np.frombuffer(buf,dtype=np.int32,count=len(gs))[:]=gs
#         gbo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,gbs,0)
#         run=self.kernel(
#             self.hbm_banks[0],self.hbm_banks[1],self.hbm_banks[2],self.hbm_banks[3],
#             self.hbm_banks[4],self.hbm_banks[5],self.hbm_banks[6],self.hbm_banks[7],
#             self.hbm_banks[8],self.hbm_banks[9],self.hbm_banks[10],self.hbm_banks[11],
#             self.hbm_banks[12],self.hbm_banks[13],self.hbm_banks[14],self.hbm_banks[15],
#             gbo,ng,num_qubits)
#         run.wait()
#         fs=self._collect_statevector(num_qubits)
#         n=np.linalg.norm(fs)
#         if n>1e-10: fs=fs/n
#         mq=[]
#         for gn,qb,pm in gates:
#             if gn.lower()=="measure":
#                 for q in qb:
#                     if q not in mq: mq.append(q); self.measure_qubit(fs,q)
#         if not mq: mq=list(range(num_qubits))
#         probs=np.abs(fs)**2; ms=sorted(mq,reverse=True)
#         counts={}; memory=[]
#         for _ in range(shots):
#             idx=np.random.choice(ss,p=probs)
#             outcome=''.join(str((idx>>q)&1) for q in ms)
#             counts[outcome]=counts.get(outcome,0)+1; memory.append(outcome)
#         return {"statevector":fs,"counts":counts,"memory":memory,
#                 "measured_qubits":mq,"success":True,"execution_time":time.time()-t0}


# class FPGASimulator:
#     def __init__(self, xclbin_path=None, **kw):
#         if xclbin_path is None:
#             xclbin_path = os.path.join(os.path.dirname(__file__),
#                 '<HOME>/fpga/lib/python3.8/site-packages/qiskit_aer/backends/fpga_statevector_simulator/quantum_simulator_kernel.xclbin')
#         self._fpga = QuantumFPGACircuit(xclbin_path)
#         self.name = "fpga_simulator_optimized"
#         self.use_fpga = True
#         self._configuration = self._default_configuration()
    
#     @classmethod
#     def _default_configuration(cls):
#         return QasmBackendConfiguration(
#             backend_name="fpga_simulator_optimized", backend_version=__version__,
#             n_qubits=MAX_QUBITS_FPGA,
#             basis_gates=["id","h","x","y","z","s","sdg","t","tdg","sx","sxdg",
#                 "rx","ry","rz","p","phase","u1","u2","u3","u",
#                 "cx","cy","cz","ch","swap","iswap","cp","crx","cry","crz",
#                 "ecr","csx","dcx","rxx","ryy","rzz","ccx","measure","reset"],
#             gates=[], local=True, simulator=True, conditional=False,
#             open_pulse=False, memory=True, max_shots=None, coupling_map=None,
#             description="FPGA accelerated quantum circuit simulator - Hardware Only")
    
#     def configuration(self): return self._configuration
    
#     def run(self, circuits, shots=1024, seed_simulator=None, **kwargs):
#         t0=time.time()
#         if not isinstance(circuits,list): circuits=[circuits]
#         if seed_simulator is not None: np.random.seed(seed_simulator)
#         results=[]
#         for circ in circuits:
#             gates=[]; has_m=False
#             for inst in circ.data:
#                 op=inst.operation.name
#                 if op.lower()=="measure": has_m=True
#                 try:
#                     if hasattr(circ,'find_bit'): qb=[circ.find_bit(q).index for q in inst.qubits]
#                     else: qb=[circ.qubits.index(q) for q in inst.qubits]
#                 except: qb=list(range(len(inst.qubits)))
#                 gates.append((op,qb,getattr(inst.operation,'params',None)))
#             if not has_m and shots>0:
#                 gates.append(("measure",list(range(circ.num_qubits)),None))
#             cr=self._fpga.run_circuit(circ.num_qubits,gates,shots=shots)
#             sv=cr.get('statevector',None)
#             svl=[[float(x.real),float(x.imag)] for x in sv] if isinstance(sv,np.ndarray) else None
#             results.append({
#                 'success':True,'shots':shots,
#                 'data':{'counts':cr.get('counts',{}),'statevector':svl,
#                         'execution_time':cr.get('execution_time')},
#                 'header':{'name':getattr(circ,'name','unnamed'),
#                     'metadata':{'fpga_enabled':True,'hbm_banks':NUM_HBM_BANKS,
#                         'execution_mode':'xrt-hbm-hardware-only'},
#                     'qreg_sizes':[['q',circ.num_qubits]],
#                     'clreg_sizes':[['c',circ.num_clbits]] if hasattr(circ,'num_clbits') else [],
#                     'qubit_labels':[['q',i] for i in range(circ.num_qubits)],
#                     'clbit_labels':[['c',i] for i in range(circ.num_clbits)] if hasattr(circ,'num_clbits') else []}
#             })
#         rd={'backend_name':self.name,'backend_version':self._configuration.backend_version,
#             'qobj_id':None,'job_id':kwargs.get('job_id',str(uuid.uuid4())),
#             'success':all(r['success'] for r in results),'results':results,
#             'date':datetime.now().isoformat(),
#             'status':'COMPLETED' if all(r['success'] for r in results) else 'ERROR',
#             'header':{},'metadata':{'shots':shots,'seed_simulator':seed_simulator,
#                 'fpga_enabled':True,'hbm_banks':NUM_HBM_BANKS,
#                 'execution_mode':'xrt-hbm-hardware-only','hardware_acceleration':'full',
#                 'total_run_time':time.time()-t0}}
#         try: return Result.from_dict(rd)
#         except:
#             class SR:
#                 def __init__(s,d): s._data=d
#                 def get_counts(s,*a): return s._data['results'][0]['data']['counts']
#                 def result(s): return s
#             return SR(rd)




import time
import numpy as np
from typing import List, Tuple, Dict
import os
import pyxrt as xrt
from datetime import datetime
import uuid

from qiskit.result import Result
from qiskit.providers.models import QasmBackendConfiguration

try:
    from qiskit_aer.version import __version__
except ImportError:
    __version__ = "0.1.0"

# Gate type IDs matching the compiled FPGA kernel
GATE_H=0; GATE_X=1; GATE_Y=2; GATE_Z=3
GATE_S=4; GATE_T=5; GATE_SDG=6; GATE_TDG=7
GATE_RX=8; GATE_RY=9; GATE_RZ=10; GATE_P=11
GATE_CZ=14; GATE_SX=18; GATE_SXDG=19
GATE_U1=20; GATE_U2=21; GATE_U3=22; GATE_ID=23
GATE_ISWAP=28

# Gates verified working as native kernel operations in the compiled xclbin.
# Only single-qubit gates + CZ + iSWAP are sent directly to the kernel.
# All other multi-qubit gates are decomposed into these primitives.
DIRECT_GATE_TYPES = {
    'h':GATE_H,'x':GATE_X,'y':GATE_Y,'z':GATE_Z,
    's':GATE_S,'t':GATE_T,'sdg':GATE_SDG,'tdg':GATE_TDG,
    'rx':GATE_RX,'ry':GATE_RY,'rz':GATE_RZ,
    'p':GATE_P,'phase':GATE_P,'u1':GATE_U1,
    'sx':GATE_SX,'sxdg':GATE_SXDG,
    'u2':GATE_U2,'u3':GATE_U3,'u':GATE_U3,
    'id':GATE_ID,'i':GATE_ID,
    'cz':GATE_CZ,'iswap':GATE_ISWAP,
}

NUM_HBM_BANKS = 16
MAX_QUBITS_FPGA = 30

def _g(gid, q0, q1=-1, q2=-1, p0=0.0, p1=0.0, p2=0.0):
    d=[0]*8; d[0]=gid; d[1]=q0; d[2]=q1; d[3]=q2
    if p0!=0.0: d[4]=int(np.float32(p0).view(np.int32))
    if p1!=0.0: d[5]=int(np.float32(p1).view(np.int32))
    if p2!=0.0: d[6]=int(np.float32(p2).view(np.int32))
    return d

# ============================================================
# Gate decompositions into verified primitives (H, CZ, single-qubit)
# CX is the fundamental 2-qubit building block:
#   CX(c,t) = H(t) . CZ(c,t) . H(t)
# ============================================================

def _cx(c,t):
    """CNOT decomposed as H . CZ . H on target."""
    return [_g(GATE_H,t), _g(GATE_CZ,c,t), _g(GATE_H,t)]

def _cy(c,t):
    """CY = Sdg(t) . CX(c,t) . S(t)"""
    o=[_g(GATE_SDG,t)]; o.extend(_cx(c,t)); o.append(_g(GATE_S,t)); return o

def _ch(c,t):
    """Controlled-Hadamard decomposition.
    
    CH = S(t) . H(t) . T(t) . CX(c,t) . Tdg(t) . H(t) . Sdg(t)
    
    Verified: control=|1> applies H to target; control=|0> is identity.
    """
    o = [_g(GATE_S, t), _g(GATE_H, t), _g(GATE_T, t)]
    o.extend(_cx(c, t))
    o.extend([_g(GATE_TDG, t), _g(GATE_H, t), _g(GATE_SDG, t)])
    return o

def _swap(a,b):
    """SWAP = CX(a,b) . CX(b,a) . CX(a,b)"""
    o=[]; o.extend(_cx(a,b)); o.extend(_cx(b,a)); o.extend(_cx(a,b)); return o

def _cp(c,t,lam):
    """Controlled-Phase gate."""
    o=[_g(GATE_P,c,-1,-1,lam/2), _g(GATE_P,t,-1,-1,lam/2)]
    o.extend(_cx(c,t)); o.append(_g(GATE_P,t,-1,-1,-lam/2)); o.extend(_cx(c,t))
    return o

def _crx(c,t,theta):
    """Controlled-RX gate."""
    o=[_g(GATE_RZ,t,-1,-1,np.pi/2), _g(GATE_RY,t,-1,-1,theta/2)]
    o.extend(_cx(c,t)); o.append(_g(GATE_RY,t,-1,-1,-theta/2))
    o.extend(_cx(c,t)); o.append(_g(GATE_RZ,t,-1,-1,-np.pi/2))
    return o

def _cry(c,t,theta):
    """Controlled-RY gate."""
    o=[_g(GATE_RY,t,-1,-1,theta/2)]
    o.extend(_cx(c,t)); o.append(_g(GATE_RY,t,-1,-1,-theta/2)); o.extend(_cx(c,t))
    return o

def _crz(c,t,lam):
    """Controlled-RZ gate."""
    o=[_g(GATE_RZ,t,-1,-1,lam/2)]
    o.extend(_cx(c,t)); o.append(_g(GATE_RZ,t,-1,-1,-lam/2)); o.extend(_cx(c,t))
    return o

def _csx(c,t):
    """Controlled-SX gate."""
    o=[_g(GATE_P,c,-1,-1,np.pi/4)]; o.extend(_crx(c,t,np.pi/2)); return o

def _ecr(q0,q1):
    """ECR (Echoed Cross-Resonance) gate."""
    o=[_g(GATE_H,q0), _g(GATE_X,q1)]
    o.extend(_cx(q0,q1))
    o.append(_g(GATE_RZ,q1,-1,-1,-np.pi/2))
    o.extend(_cx(q0,q1))
    o.append(_g(GATE_H,q0))
    return o

def _rxx(q0,q1,theta):
    """RXX gate: exp(-i*theta/2 * XX)."""
    o=[_g(GATE_H,q0),_g(GATE_H,q1)]
    o.extend(_cx(q0,q1)); o.append(_g(GATE_RZ,q1,-1,-1,theta))
    o.extend(_cx(q0,q1)); o.extend([_g(GATE_H,q0),_g(GATE_H,q1)]); return o

def _ryy(q0,q1,theta):
    """RYY gate: exp(-i*theta/2 * YY)."""
    pi2=np.pi/2; o=[_g(GATE_RX,q0,-1,-1,pi2),_g(GATE_RX,q1,-1,-1,pi2)]
    o.extend(_cx(q0,q1)); o.append(_g(GATE_RZ,q1,-1,-1,theta))
    o.extend(_cx(q0,q1)); o.extend([_g(GATE_RX,q0,-1,-1,-pi2),_g(GATE_RX,q1,-1,-1,-pi2)])
    return o

def _rzz(q0,q1,theta):
    """RZZ gate: exp(-i*theta/2 * ZZ)."""
    o=[]; o.extend(_cx(q0,q1)); o.append(_g(GATE_RZ,q1,-1,-1,theta))
    o.extend(_cx(q0,q1)); return o

def _dcx(q0,q1):
    """DCX = CX(q0,q1) then CX(q1,q0)."""
    o=[]; o.extend(_cx(q0,q1)); o.extend(_cx(q1,q0)); return o

def _cswap(c, t1, t2):
    """Fredkin (CSWAP) gate: controlled-SWAP.
    CSWAP = CX(t2,t1) . CCX(c,t1,t2) . CX(t2,t1)
    """
    o = []
    o.extend(_cx(t2, t1))
    o.extend(_ccx(c, t1, t2))
    o.extend(_cx(t2, t1))
    return o

def _ccx(c1,c2,t):
    """Toffoli (CCX) gate."""
    o=[_g(GATE_H,t)]
    o.extend(_cx(c2,t)); o.append(_g(GATE_TDG,t))
    o.extend(_cx(c1,t)); o.append(_g(GATE_T,t))
    o.extend(_cx(c2,t)); o.append(_g(GATE_TDG,t))
    o.extend(_cx(c1,t)); o.extend([_g(GATE_T,c2),_g(GATE_T,t),_g(GATE_H,t)])
    o.extend(_cx(c1,c2)); o.extend([_g(GATE_T,c1),_g(GATE_TDG,c2)])
    o.extend(_cx(c1,c2)); return o


class QuantumFPGACircuit:
    def __init__(self, xclbin_path: str):
        self.xclbin_path = xclbin_path
        if not os.path.exists(xclbin_path):
            raise RuntimeError(f"XCLBIN not found: {xclbin_path}")
        self._init_xrt()
        self._allocate_hbm_banks()
        self.circuit_operations = []
        self.measurement_operations = []
    
    def _init_xrt(self):
        try:
            self.device = xrt.device(0)
            self.uuid = self.device.load_xclbin(self.xclbin_path)
            self.kernel = xrt.kernel(self.device, self.uuid, "quantum_simulator_kernel")
        except Exception as e:
            raise RuntimeError(f"FPGA initialization failed: {e}")
    
    def _allocate_hbm_banks(self):
        self.hbm_banks = []
        max_amp = (2**30 + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
        buf_size = max_amp * 8
        for i in range(NUM_HBM_BANKS):
            gid = self.kernel.group_id(i)
            self.hbm_banks.append(xrt.bo(self.device, buf_size, xrt.bo.flags.normal, gid))

    def _distribute_statevector(self, sv):
        state_size = len(sv)
        amp_per_bank = (state_size + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
        sv = sv.astype(np.complex64)
        for bid in range(NUM_HBM_BANKS):
            bd = [sv[i] for i in range(bid, state_size, NUM_HBM_BANKS)]
            while len(bd) < amp_per_bank: bd.append(0.0+0.0j)
            ba = np.array(bd, dtype=np.complex64)
            ri = np.empty(len(ba)*2, dtype=np.float32)
            ri[0::2]=ba.real; ri[1::2]=ba.imag
            buf = self.hbm_banks[bid].map()
            np.frombuffer(buf, dtype=np.float32, count=len(ri))[:] = ri
            self.hbm_banks[bid].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, len(ri)*4, 0)

    def _collect_statevector(self, nq):
        ss = 2**nq; sv = np.zeros(ss, dtype=np.complex64)
        apb = (ss + NUM_HBM_BANKS - 1) // NUM_HBM_BANKS
        for bid in range(NUM_HBM_BANKS):
            tsz = apb * 2 * 4
            self.hbm_banks[bid].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, tsz, 0)
            buf = self.hbm_banks[bid].map()
            ri = np.frombuffer(buf, dtype=np.float32, count=apb*2).copy()
            bd = ri[0::2] + 1j*ri[1::2]
            for idx, amp in enumerate(bd):
                gi = bid + idx*NUM_HBM_BANKS
                if gi < ss: sv[gi] = amp
        return sv
        
    def _encode_gate_sequence(self, gates):
        encoded = []
        for gate_name, qubits, params in gates:
            if gate_name.lower() == 'measure': continue
            gl = gate_name.lower()
            decomposed = None

            # ---- Multi-qubit gates: decompose into verified primitives ----
            if gl in ('cx','cnot'):
                decomposed = _cx(qubits[0],qubits[1])
            elif gl=='cy':
                decomposed = _cy(qubits[0],qubits[1])
            elif gl=='ch':
                decomposed = _ch(qubits[0],qubits[1])
            elif gl=='swap':
                decomposed = _swap(qubits[0],qubits[1])
            elif gl in ('cp','cphase'):
                decomposed = _cp(qubits[0],qubits[1],float(params[0]) if params else 0.0)
            elif gl=='crx':
                decomposed = _crx(qubits[0],qubits[1],float(params[0]) if params else 0.0)
            elif gl=='cry':
                decomposed = _cry(qubits[0],qubits[1],float(params[0]) if params else 0.0)
            elif gl=='crz':
                decomposed = _crz(qubits[0],qubits[1],float(params[0]) if params else 0.0)
            elif gl=='csx':
                decomposed = _csx(qubits[0],qubits[1])
            elif gl=='ecr':
                decomposed = _ecr(qubits[0],qubits[1])
            elif gl=='rxx':
                decomposed = _rxx(qubits[0],qubits[1],float(params[0]) if params else 0.0)
            elif gl=='ryy':
                decomposed = _ryy(qubits[0],qubits[1],float(params[0]) if params else 0.0)
            elif gl=='rzz':
                decomposed = _rzz(qubits[0],qubits[1],float(params[0]) if params else 0.0)
            elif gl=='dcx':
                decomposed = _dcx(qubits[0],qubits[1])
            elif gl in ('ccx','toffoli','ccnot'):
                decomposed = _ccx(qubits[0],qubits[1],qubits[2])
            elif gl in ('cswap','fredkin'):
                decomposed = _cswap(qubits[0],qubits[1],qubits[2])
            
            if decomposed is not None:
                for g in decomposed:
                    encoded.extend(g)
                continue
            
            # ---- Direct gates (single-qubit + CZ + iSWAP) ----
            gt = DIRECT_GATE_TYPES.get(gl, 255)
            if gt == 255:
                print(f"WARNING: Unknown gate '{gate_name}', skipping")
                continue
            gd=[0]*8; gd[0]=gt
            gd[1]=qubits[0] if len(qubits)>0 else 0
            gd[2]=qubits[1] if len(qubits)>1 else -1
            gd[3]=qubits[2] if len(qubits)>2 else -1
            if params:
                for i,p in enumerate(params[:3]): gd[4+i]=int(np.float32(p).view(np.int32))
            encoded.extend(gd)
        if len(encoded)==0: encoded.extend(_g(GATE_ID,0))
        return np.array(encoded, dtype=np.int32)
    
    def measure_qubit(self, state, qubit):
        nq=int(np.log2(len(state))); p0=p1=0.0
        for i in range(len(state)):
            p=abs(state[i])**2
            if ((i>>qubit)&1)==0: p0+=p
            else: p1+=p
        t=p0+p1
        if t>0: p0/=t; p1/=t
        self.measurement_operations.append((qubit,(p0,p1)))
        return {"0":p0,"1":p1}
    
    def run_circuit(self, num_qubits, gates, shots=1024):
        t0=time.time(); self.circuit_operations=[]; self.measurement_operations=[]
        ss=2**num_qubits; init=np.zeros(ss,dtype=np.complex64); init[0]=1.0
        self._distribute_statevector(init)
        gs=self._encode_gate_sequence(gates); ng=len(gs)//8
        for gn,qb,pm in gates:
            if gn.lower()!='measure': self.circuit_operations.append((gn,qb,pm))
        gbs=len(gs)*4
        gbo=xrt.bo(self.device,gbs,xrt.bo.flags.normal,self.kernel.group_id(16))
        buf=gbo.map(); np.frombuffer(buf,dtype=np.int32,count=len(gs))[:]=gs
        gbo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,gbs,0)
        run=self.kernel(
            self.hbm_banks[0],self.hbm_banks[1],self.hbm_banks[2],self.hbm_banks[3],
            self.hbm_banks[4],self.hbm_banks[5],self.hbm_banks[6],self.hbm_banks[7],
            self.hbm_banks[8],self.hbm_banks[9],self.hbm_banks[10],self.hbm_banks[11],
            self.hbm_banks[12],self.hbm_banks[13],self.hbm_banks[14],self.hbm_banks[15],
            gbo,ng,num_qubits)
        run.wait()
        fs=self._collect_statevector(num_qubits)
        n=np.linalg.norm(fs)
        if n>1e-10: fs=fs/n
        mq=[]
        for gn,qb,pm in gates:
            if gn.lower()=="measure":
                for q in qb:
                    if q not in mq: mq.append(q); self.measure_qubit(fs,q)
        if not mq: mq=list(range(num_qubits))
        probs=np.abs(fs)**2; ms=sorted(mq,reverse=True)
        counts={}; memory=[]
        for _ in range(shots):
            idx=np.random.choice(ss,p=probs)
            outcome=''.join(str((idx>>q)&1) for q in ms)
            counts[outcome]=counts.get(outcome,0)+1; memory.append(outcome)
        return {"statevector":fs,"counts":counts,"memory":memory,
                "measured_qubits":mq,"success":True,"execution_time":time.time()-t0}


class FPGASimulator:
    def __init__(self, xclbin_path=None, **kw):
        if xclbin_path is None:
            xclbin_path = os.path.join(os.path.dirname(__file__),
                '<HOME>/fpga/lib/python3.8/site-packages/qiskit_aer/backends/fpga_statevector_simulator/quantum_simulator_kernel.xclbin')
        self._fpga = QuantumFPGACircuit(xclbin_path)
        self.name = "fpga_simulator_optimized"
        self.use_fpga = True
        self._configuration = self._default_configuration()
    
    @classmethod
    def _default_configuration(cls):
        return QasmBackendConfiguration(
            backend_name="fpga_simulator_optimized", backend_version=__version__,
            n_qubits=MAX_QUBITS_FPGA,
            basis_gates=["id","h","x","y","z","s","sdg","t","tdg","sx","sxdg",
                "rx","ry","rz","p","phase","u1","u2","u3","u",
                "cx","cy","cz","ch","swap","iswap","cp","crx","cry","crz",
                "ecr","csx","dcx","rxx","ryy","rzz","ccx","cswap","measure","reset"],
            gates=[], local=True, simulator=True, conditional=False,
            open_pulse=False, memory=True, max_shots=None, coupling_map=None,
            description="FPGA accelerated quantum circuit simulator - Hardware Only")
    
    def configuration(self): return self._configuration
    
    def run(self, circuits, shots=1024, seed_simulator=None, **kwargs):
        t0=time.time()
        if not isinstance(circuits,list): circuits=[circuits]
        if seed_simulator is not None: np.random.seed(seed_simulator)
        results=[]
        for circ in circuits:
            gates=[]; has_m=False
            for inst in circ.data:
                op=inst.operation.name
                if op.lower()=="measure": has_m=True
                try:
                    if hasattr(circ,'find_bit'): qb=[circ.find_bit(q).index for q in inst.qubits]
                    else: qb=[circ.qubits.index(q) for q in inst.qubits]
                except: qb=list(range(len(inst.qubits)))
                gates.append((op,qb,getattr(inst.operation,'params',None)))
            if not has_m and shots>0:
                gates.append(("measure",list(range(circ.num_qubits)),None))
            cr=self._fpga.run_circuit(circ.num_qubits,gates,shots=shots)
            sv=cr.get('statevector',None)
            svl=[[float(x.real),float(x.imag)] for x in sv] if isinstance(sv,np.ndarray) else None
            results.append({
                'success':True,'shots':shots,
                'data':{'counts':cr.get('counts',{}),'statevector':svl,
                        'execution_time':cr.get('execution_time')},
                'header':{'name':getattr(circ,'name','unnamed'),
                    'metadata':{'fpga_enabled':True,'hbm_banks':NUM_HBM_BANKS,
                        'execution_mode':'xrt-hbm-hardware-only'},
                    'qreg_sizes':[['q',circ.num_qubits]],
                    'clreg_sizes':[['c',circ.num_clbits]] if hasattr(circ,'num_clbits') else [],
                    'qubit_labels':[['q',i] for i in range(circ.num_qubits)],
                    'clbit_labels':[['c',i] for i in range(circ.num_clbits)] if hasattr(circ,'num_clbits') else []}
            })
        rd={'backend_name':self.name,'backend_version':self._configuration.backend_version,
            'qobj_id':None,'job_id':kwargs.get('job_id',str(uuid.uuid4())),
            'success':all(r['success'] for r in results),'results':results,
            'date':datetime.now().isoformat(),
            'status':'COMPLETED' if all(r['success'] for r in results) else 'ERROR',
            'header':{},'metadata':{'shots':shots,'seed_simulator':seed_simulator,
                'fpga_enabled':True,'hbm_banks':NUM_HBM_BANKS,
                'execution_mode':'xrt-hbm-hardware-only','hardware_acceleration':'full',
                'total_run_time':time.time()-t0}}
        try: return Result.from_dict(rd)
        except:
            class SR:
                def __init__(s,d): s._data=d
                def get_counts(s,*a): return s._data['results'][0]['data']['counts']
                def result(s): return s
            return SR(rd)