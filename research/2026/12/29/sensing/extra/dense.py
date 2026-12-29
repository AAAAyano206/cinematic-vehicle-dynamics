"""Lossless, bounded-memory replay of the four-second Cushion roof kinematics."""

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np


HERE = Path(__file__).resolve().parent
SPARSE = HERE.parent / "results/roof-sample.npz"
BLOCK_STEPS = 4096
FIELD_NAMES = ("point_x_m", "point_y_m", "point_z_m",
               "velocity_x_m_s", "velocity_y_m_s", "velocity_z_m_s")
CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int64, ctypes.c_int)

NATIVE = r"""
namespace roof_trace {
using Emit=int (*)(int64_t,int);
struct Trace {
 double* buffer;
 int32_t* refinements;
 int64_t first,last;
 int capacity,vehicle,node;
 Emit emit;
 int64_t index=-1;
 int car=0,used=0;

 bool selected() const { return first<=index && index<last; }
 void flush() {
  if(used && emit(index+1-used,used))throw 3;
  used=0;
 }
};
static thread_local Trace* current=nullptr;

void node(int i,V,V point,V velocity,double,double,double,double,double) {
 auto& t=*current;
 if(t.vehicle>=0 && t.vehicle!=t.car)return;
 if(t.node>=0 && t.node!=i)return;
 const int ncar=t.vehicle<0 ? 2 : 1, nnode=t.node<0 ? 16 : 1;
 const int car=t.vehicle<0 ? t.car : 0, node=t.node<0 ? i : 0;
 double* out=t.buffer+((t.used*ncar+car)*nnode+node)*6;
 const double values[]={point.x,point.y,point.z,velocity.x,velocity.y,velocity.z};
 std::copy(values,values+6,out);
}
void finish(bool) {
 auto& t=*current;
 if(t.car==1 && (++t.used==t.capacity || t.index+1==t.last))t.flush();
}
}
"""

WRAPPER = r"""
extern "C" int dense_roof(const double* init,const double* cmd,const double* par,const V* ring,
 const V* hub,const V* normal,const double* bounds,const V* nodes,int faces,int sub,
 double* out,double* duty,double* roof_out,int32_t* refinements,int64_t first,int64_t last,
 int capacity,int vehicle,int node,double* buffer,roof_trace::Emit emit) {
 using namespace roof_trace;
 if(current)return 4;
 Trace t{buffer,refinements,first,last,capacity,vehicle,node,emit};
 current=&t;
 int status=0;
 try { pairrun_impl(init,cmd,par,ring,hub,normal,bounds,nodes,faces,sub,out,duty,roof_out); }
 catch(int error) { status=error==3 ? 3 : 2; }
 catch(...) { status=2; }
 current=nullptr;
 if(!status && (t.index+1<last || t.used))status=5;
 return status;
}
"""


def load_roof():
    # Avoid writing Python bytecode beside the sealed observer or oracle.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("sealed_cushion_roof", HERE.parent / "code/roof.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, module.load_oracle()
    finally:
        sys.dont_write_bytecode = previous


def instrument(roof, source):
    source = roof.instrument(source)
    edits = (
        (roof.TRACE, NATIVE),
        (roof.WRAPPER, WRAPPER),
        ("""  const bool active=contact_k>0 && engaged;
  const bool trace=roof_trace::stream &&
      (roof_trace::coarse_sample || active || roof_trace::previous_engaged[roof_trace::car]);
  if(roof_trace::stream)roof_trace::previous_engaged[roof_trace::car]=active;""",
         "  const bool trace=roof_trace::current && roof_trace::current->selected();"),
        ("  if(roof_trace::stream)roof_trace::refinements[step]=refine;",
         "  if(roof_trace::current)roof_trace::current->refinements[step]=refine;"),
        ("""   if(roof_trace::stream){
    roof_trace::step=step;roof_trace::micro=micro;roof_trace::car=n;
    roof_trace::coarse_sample=!micro && (refine==1 || step%(10*sub)==0);
   }""",
         """   if(roof_trace::current){
    roof_trace::current->car=n;
    if(!n)++roof_trace::current->index;
   }"""),
    )
    for marker, replacement in edits:
        source = roof.replace_once(source, marker, replacement)
    return source


def native_array_args(arguments, session, roof, outputs):
    return (*(a.ctypes.data for a in arguments), len(session.normals), roof.SUBSTEPS,
            *(a.ctypes.data for a in outputs))


class Replay:
    def __init__(self, folder, roof, oracle, session):
        if sys.byteorder != "little":
            raise RuntimeError("Dense stream requires a little-endian host")
        self.roof = roof
        self.session = session
        self.arguments = session._args(1., 1., session.params["yield_n"] / 1000)
        with np.load(SPARSE, allow_pickle=False) as sealed:
            self.refinement = sealed["refinement"]
            metadata = json.loads(sealed["report_json"].item())
        if session.hashes != metadata["source_sha256"]:
            raise ValueError("Source differs from the sealed public Cushion solve")
        self.offsets = np.r_[0, np.cumsum(self.refinement, dtype=np.int64)]
        self.steps = int(self.offsets[-1])

        source = folder / "dense.cpp"
        library = source.with_suffix(".so")
        source.write_text(instrument(roof, session.kernel_source))
        subprocess.run([session.compiler, *oracle._FLAGS, str(source), "-o", str(library)],
                       check=True, env={**os.environ, "TMPDIR": str(folder)})
        self.plugin = ctypes.CDLL(str(library))
        self.native = self.plugin.dense_roof
        self.native.argtypes = [*oracle._ABI, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, CALLBACK]
        self.native.restype = ctypes.c_int

    def original(self):
        output = self.roof.outputs()
        self.session._kernel(True).pairrun_roof(
            *native_array_args(self.arguments, self.session, self.roof, output))
        return output

    def time(self, indices):
        """Return force-evaluation timestamps in seconds for global step indices."""
        indices = np.asarray(indices)
        if indices.dtype.kind not in "iu" or np.any((indices < 0) | (indices >= self.steps)):
            raise ValueError("Expected zero-based integration step indices in range")
        outer = np.searchsorted(self.offsets, indices, side="right") - 1
        return (outer + (indices - self.offsets[outer]) / self.refinement[outer]) / self.roof.HZ

    def replay(self, consume, *, start=0, stop=None, car=None, node=None):
        """Call consume(global_start, block) in order. Copy any block kept after return.

        car and node may select one vehicle and/or one node. Selected axes retain length one.
        The solver returns its usual full state, contact duty and roof summary arrays.
        """
        stop = self.steps if stop is None else stop
        if not all(isinstance(i, (int, np.integer)) for i in (start, stop)) or not 0 <= start < stop <= self.steps:
            raise ValueError(f"Expected 0 <= start < stop <= {self.steps} (integer indices)")
        if car is not None and (not isinstance(car, (int, np.integer)) or car not in (0, 1)):
            raise ValueError("Vehicle must be 0 or 1")
        if node is not None and (not isinstance(node, (int, np.integer)) or not 0 <= node < 16):
            raise ValueError("Node must be between 0 and 15")
        ncar, nnode = (2 if car is None else 1), (16 if node is None else 1)
        capacity = min(BLOCK_STEPS, stop - start)
        buffer = np.empty((capacity, ncar, nnode, len(FIELD_NAMES)), dtype="<f8")
        buffer.setflags(write=False)
        next_index = start
        error = None

        @CALLBACK
        def receive(first, count):
            nonlocal next_index, error
            try:
                if first != next_index or not 0 < count <= capacity or first + count > stop:
                    raise ValueError("Dropped, repeated or out-of-order integration steps")
                consume(first, buffer[:count])
                next_index += count
            except BaseException as exc:
                error = exc
                return 1
            return 0

        output = self.roof.outputs()
        refinement = np.zeros_like(self.refinement)
        status = self.native(*native_array_args(self.arguments, self.session, self.roof, output),
                             refinement.ctypes.data, start, stop, capacity,
                             -1 if car is None else car, -1 if node is None else node,
                             buffer.ctypes.data, receive)
        if error is not None:
            raise error
        if status or next_index != stop or not np.array_equal(refinement, self.refinement):
            raise RuntimeError(f"Incomplete replay or changed solver clock (status {status})")
        return output


@contextmanager
def open_replay():
    roof, oracle = load_roof()
    roof.SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="roof-dense-", dir=roof.SCRATCH) as temporary:
        folder = Path(temporary)
        previous = tempfile.tempdir
        try:
            tempfile.tempdir = temporary
            sources = oracle._read_sources()
            session = oracle._Session(sources, oracle._hashes(sources))
        finally:
            tempfile.tempdir = previous
        yield Replay(folder, roof, oracle, session)


def verify(replay):
    with np.load(SPARSE, allow_pickle=False) as archive:
        outer, micro, car, _ = archive["keys"].T
        fields = archive["fields"].tolist()
        sparse = np.ascontiguousarray(archive["samples"][:, :, [fields.index(f) for f in FIELD_NAMES]])
    sparse_index = replay.offsets[outer] + micro
    first_coarse = int(replay.offsets[np.flatnonzero(replay.refinement == 1)[0]])
    span = (first_coarse - 2, first_coarse + 3)
    # A non-window step, a refinement boundary, and the end of the observation.
    selections = ((12345, 12348), span, (replay.steps - 1, replay.steps))
    samples = {rng: [] for rng in selections}
    projection = hashlib.sha256()
    chunks = []
    full_digest = hashlib.sha256()
    matched = 0

    def consume(first, block):
        nonlocal matched
        stop = first + len(block)
        if not np.isfinite(block).all():
            raise ValueError("Non-finite node kinematics")
        lo, hi = np.searchsorted(sparse_index, (first, stop))
        actual = block[sparse_index[lo:hi] - first, car[lo:hi]]
        if actual.tobytes() != sparse[lo:hi].tobytes():
            raise ValueError(f"Kinematics disagree with the sealed observer in block {first}")
        matched += int(hi - lo)
        encoded = memoryview(block).cast("B")
        chunks.append({"start": first, "stop": stop, "sha256": hashlib.sha256(encoded).hexdigest()})
        full_digest.update(encoded)
        projection.update(block[:, 1, 11].tobytes())
        for (a, b), parts in samples.items():
            if first < b and a < stop:
                parts.append(block[max(0, a - first):min(stop, b) - first].copy())

    original = replay.original()

    def same_solver(outputs):
        if any(a.tobytes() != b.tobytes() for a, b in zip(original, outputs, strict=True)):
            raise ValueError("Observer changed the complete solver outputs")

    same_solver(replay.replay(consume))
    if matched != len(sparse_index):
        raise ValueError("Incomplete sealed sample comparison")

    replayed_chunks = []

    def check_chunk(first, block):
        expected = chunks[len(replayed_chunks)]
        result = hashlib.sha256(memoryview(block).cast("B")).hexdigest()
        if (first, first + len(block), result) != (expected["start"], expected["stop"], expected["sha256"]):
            raise ValueError(f"Full replay did not reproduce block {first}")
        replayed_chunks.append(result)

    same_solver(replay.replay(check_chunk))
    if len(replayed_chunks) != len(chunks):
        raise ValueError("Incomplete block replay")

    projected = hashlib.sha256()

    def consume_node(_, block):
        projected.update(memoryview(block).cast("B"))

    same_solver(replay.replay(consume_node, car=1, node=11))
    if projected.digest() != projection.digest():
        raise ValueError("Whole-node replay disagrees with projection of the dense stream")

    ranges = []
    for (start, stop), parts in samples.items():
        expected = np.concatenate(parts, axis=0).tobytes()
        returned = bytearray()
        same_solver(replay.replay(lambda _, block: returned.extend(memoryview(block).cast("B")),
                                  start=start, stop=stop))
        if returned != expected:
            raise ValueError(f"Requested range disagrees with the dense stream at {start}")
        ranges.append({"start": start, "stop": stop, "sha256": hashlib.sha256(returned).hexdigest(),
                       "first_time_s": float(replay.time(start)), "last_time_s": float(replay.time(stop - 1))})

    return {
        "case": "public Cushion nominal four-second roof solve",
        "outer_hz": replay.roof.HZ, "steps": replay.steps,
        "refined_microsteps": int(np.sum(replay.refinement[replay.refinement > 1])),
        "vehicles": 2, "nodes_per_vehicle": 16, "field_names": FIELD_NAMES,
        "encoding": "little-endian float64, C order (step, vehicle, node, field)",
        "stream_bytes": replay.steps * 2 * 16 * len(FIELD_NAMES) * 8,
        "max_buffer_bytes": BLOCK_STEPS * 2 * 16 * len(FIELD_NAMES) * 8,
        "stream_sha256": full_digest.hexdigest(), "chunks": chunks,
        "chunks_reproduced": len(replayed_chunks),
        "refinement_sha256_le_i4": hashlib.sha256(replay.refinement.astype("<i4").tobytes()).hexdigest(),
        "sealed_sparse_samples_matched_bitwise": matched,
        "solver_outputs_match_uninstrumented_bitwise": True,
        "tested_ranges": ranges,
        "node_replayed": {"car": 1, "node": 11, "steps": replay.steps, "sha256": projected.hexdigest()},
        "source_sha256": replay.session.hashes,
        "toolchain": {
            "compiler": subprocess.check_output([replay.session.compiler, "--version"],
                                                text=True).splitlines()[0],
            "python": sys.version.split()[0], "numpy": np.__version__,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="emit the small verification receipt as JSON")
    stream = commands.add_parser("replay", help="emit raw little-endian float64 to stdout")
    stream.add_argument("--start", type=int, default=0)
    stream.add_argument("--stop", type=int)
    stream.add_argument("--car", type=int, choices=(0, 1))
    stream.add_argument("--node", type=int, choices=range(16))
    args = parser.parse_args()
    started = time.perf_counter()
    with open_replay() as replay:
        if args.command == "verify":
            result = verify(replay)
        else:
            if sys.stdout.isatty():
                parser.error("direct the binary output to a pipe or file")
            replay.replay(lambda _, block: sys.stdout.buffer.write(memoryview(block).cast("B")),
                          start=args.start, stop=args.stop, car=args.car, node=args.node)
            return
    result["verify_wall_s"] = round(time.perf_counter() - started, 3)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["python_peak_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
