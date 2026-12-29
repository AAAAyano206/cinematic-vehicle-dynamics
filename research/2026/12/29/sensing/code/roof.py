"""Export Cushion roof node traces for the published development case only."""

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / ".runtime/sensing"
ORACLE = ROOT / "research/2026-12-29-method/code/oracle.py"
ARCHIVE = ROOT / "research/2026-12-29-coupled/cushion/motion.npz"
HZ = 4800
SUBSTEPS = HZ // 1200
RECORDS_PER_FRAME = 10 * SUBSTEPS
FIELDS = (
    "force_x_n", "force_y_n", "force_z_n",
    "point_x_m", "point_y_m", "point_z_m",
    "velocity_x_m_s", "velocity_y_m_s", "velocity_z_m_s",
    "permanent_m", "elastic_m", "plastic_work_j", "damper_work_j", "friction_work_j",
)

TRACE = r"""
namespace roof_trace {
static thread_local std::FILE* stream = nullptr;
static thread_local int32_t* refinements = nullptr;
static thread_local int32_t step, micro, car;
static thread_local bool coarse_sample, previous_engaged[2];
static thread_local double values[16][14];

void node(int i, V force, V point, V velocity, double permanent, double elastic,
          double plastic_work, double damper_work, double friction_work) {
 double row[]={force.x,force.y,force.z,point.x,point.y,point.z,
               velocity.x,velocity.y,velocity.z,permanent,elastic,
               plastic_work,damper_work,friction_work};
 std::copy(row,row+14,values[i]);
}
void finish(bool engaged) {
 const int32_t key[]={step,micro,car,int32_t(engaged)};
 std::fwrite(key,sizeof(int32_t),4,stream);
 std::fwrite(values,sizeof(double),16*14,stream);
}
}
"""

WRAPPER = r"""
extern "C" int trace_roof(const double* init,const double* cmd,const double* par,const V* ring,
 const V* hub,const V* normal,const double* bounds,const V* nodes,int faces,int sub,
 double* out,double* duty,double* roof_out,int32_t* refinements,const char* path) {
 using namespace roof_trace;
 stream=std::fopen(path,"wb");
 if(!stream)return 1;
 roof_trace::refinements=refinements;
 previous_engaged[0]=previous_engaged[1]=false;
 int status=0;
 try { pairrun_impl(init,cmd,par,ring,hub,normal,bounds,nodes,faces,sub,out,duty,roof_out); }
 catch(...) { status=2; }
 if(std::ferror(stream))status=3;
 if(std::fclose(stream)!=0)status=3;
 stream=nullptr;
 return status;
}
"""


def replace_once(source, marker, addition):
    if source.count(marker) != 1:
        raise ValueError(f"Unexpected kernel layout: {marker!r}")
    return source.replace(marker, addition, 1)


def instrument(source):
    edits = [
        ("struct RoofContact {", TRACE + "\nstruct RoofContact {"),
        ("  if(contact_k<=0 || !engaged){", """  const bool active=contact_k>0 && engaged;
  const bool trace=roof_trace::stream &&
      (roof_trace::coarse_sample || active || roof_trace::previous_engaged[roof_trace::car]);
  if(roof_trace::stream)roof_trace::previous_engaged[roof_trace::car]=active;
  if(contact_k<=0 || !engaged){"""),
        ("    q[i]=elastic[i]=0.;previous_total[i]=permanent[i];",
         """    if(trace){
     V arm=pose(nodes[i]-Z*permanent[i]);
     V v=velocity+omega.cross(arm)-pose.z*((permanent[i]-previous_total[i])/dt);
     roof_trace::node(i,{},position+arm,v,permanent[i],0.,0.,0.,0.);
    }
    q[i]=elastic[i]=0.;previous_total[i]=permanent[i];"""),
        ("   return 0;\n  }\n\n  // Solve the massless roof", """   if(trace)roof_trace::finish(false);
   return 0;
  }

  // Solve the massless roof"""),
        ("   record(i,force,column,beam,damper,residual,penetration,plastic_work);",
         """   record(i,force,column,beam,damper,residual,penetration,plastic_work);
   if(trace)roof_trace::node(i,force,position+arm,material_velocity,permanent[i],q[i],
        plastic_work,damper*(q[i]-old_q[i]),
        -dt*(force.x*material_velocity.x+force.y*material_velocity.y));"""),
        ("  return top;\n }\n};", "  if(trace)roof_trace::finish(true);\n  return top;\n }\n};"),
        ("  in_refinement=refine>1;double dt=outer/refine;",
         """  in_refinement=refine>1;double dt=outer/refine;
  if(roof_trace::stream)roof_trace::refinements[step]=refine;"""),
        ("   c.forces(par,ring,hub,normal,bounds,faces,nodes,dt,delta,drive,n,duty+frame*6+n*3);",
         """   if(roof_trace::stream){
    roof_trace::step=step;roof_trace::micro=micro;roof_trace::car=n;
    roof_trace::coarse_sample=!micro && (refine==1 || step%(10*sub)==0);
   }
   c.forces(par,ring,hub,normal,bounds,faces,nodes,dt,delta,drive,n,duty+frame*6+n*3);"""),
    ]
    for marker, replacement in edits:
        source = replace_once(source, marker, replacement)
    return "#include <cstdint>\n#include <cstdio>\n" + source + WRAPPER


def load_oracle():
    spec = importlib.util.spec_from_file_location("public_cushion_oracle", ORACLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outputs():
    return (np.zeros((480, 104)), np.zeros((480, 6)), np.zeros((480, 2, 16, 16)))


def run_pair(folder, oracle, session, arguments):
    pure = session._kernel(True)
    original = outputs()
    pure.pairrun_roof(*(a.ctypes.data for a in arguments), len(session.normals), SUBSTEPS,
                      *(a.ctypes.data for a in original))

    cpp, lib, raw = (folder / name for name in ("trace.cpp", "trace.so", "trace.bin"))
    cpp.write_text(instrument(session.kernel_source))
    subprocess.run(
        [session.compiler, *oracle._FLAGS, str(cpp), "-o", str(lib)],
        check=True, env={**os.environ, "TMPDIR": str(folder)},
    )
    plugin = ctypes.CDLL(str(lib))
    trace = plugin.trace_roof
    trace.argtypes = [*oracle._ABI, ctypes.c_void_p, ctypes.c_char_p]
    trace.restype = ctypes.c_int
    observed = outputs()
    refinements = np.zeros(4800 * SUBSTEPS, dtype=np.int32)
    if status := trace(*(a.ctypes.data for a in arguments), len(session.normals), SUBSTEPS,
                       *(a.ctypes.data for a in observed), refinements.ctypes.data, os.fsencode(raw)):
        raise RuntimeError(f"Native trace failed ({status})")
    equal = [bool(np.array_equal(a, b)) for a, b in zip(original, observed, strict=True)]
    if not all(equal):
        raise ValueError(f"Trace changed reference states, duty or roof samples: {equal}")

    dtype = np.dtype([("key", "<i4", (4,)), ("data", "<f8", (16, len(FIELDS)))])
    if raw.stat().st_size % dtype.itemsize:
        raise ValueError("Truncated native trace")
    records = np.fromfile(raw, dtype=dtype)
    return observed, records["key"].copy(), records["data"].copy(), refinements


def reconstruct(keys, data, refinements, original):
    states, duty, roof = original
    outer, micro, car, engaged = keys.T
    if not np.isin(refinements, (1, 128)).all() or not np.isfinite(data).all():
        raise ValueError("Invalid clock or trace values")
    if not (np.all(micro < refinements[outer]) and np.isin(car, (0, 1)).all()
            and np.isin(engaged, (0, 1)).all()):
        raise ValueError("Unexpected native trace key")
    offsets = np.r_[0, np.cumsum(refinements, dtype=np.int64)]
    global_index = offsets[outer] + micro
    if not np.all(np.diff(2 * global_index + car) > 0):
        raise ValueError("Trace keys repeated or out of order")
    single_steps = np.flatnonzero(refinements == 1)
    for vehicle in (0, 1):
        sampled = outer[(car == vehicle) & (refinements[outer] == 1)]
        if not np.array_equal(sampled, single_steps):
            raise ValueError(f"Missing unrefined roof samples for vehicle {vehicle}")
    dt = 1.0 / (HZ * refinements[outer])
    frame = outer // RECORDS_PER_FRAME
    force = data[:, :, 2]
    force_vectors = data[:, :, :3]
    loaded = force > 0
    if np.any(loaded & (refinements[outer, None] != 1)):
        raise ValueError("Original kernel forbids roof loads on refined microsteps")
    if np.any(force_vectors[engaged == 0]) or np.any(data[engaged == 0, :, 10:]):
        raise ValueError("Inactive trace contains force or elastic deformation/work")

    per_node = (480, 2, 16)
    impulse, peak, duration, plastic = [np.zeros(per_node) for _ in range(4)]
    np.add.at(impulse, (frame, car), force * dt[:, None])
    np.maximum.at(peak, (frame, car), force)
    np.add.at(duration, (frame, car), loaded * dt[:, None])
    np.add.at(plastic, (frame, car), data[:, :, 11])
    occupancy = np.zeros((480, 2))
    np.add.at(occupancy, (frame, car), loaded.any(1))
    checks = {
        "node_normal_impulse_max_abs_ns": np.max(np.abs(impulse - roof[:, :, :, 1])),
        "node_peak_force_max_abs_n": np.max(np.abs(peak - roof[:, :, :, 0])),
        "node_contact_duration_max_abs_s": np.max(np.abs(duration - roof[:, :, :, 14])),
        "node_plastic_work_max_abs_j": np.max(np.abs(plastic - roof[:, :, :, 15])),
        "vehicle_window_impulse_max_abs_ns": np.max(np.abs(impulse.sum(2) - duty[:, (1, 4)])),
        "vehicle_window_occupancy_max_abs_steps": np.max(np.abs(occupancy - duty[:, (0, 3)])),
    }
    if max(checks.values()) > 1e-9:
        raise ValueError(f"Trace failed to reconstruct archived reductions: {checks}")

    rebound = []
    for vehicle in (0, 1):
        selected = np.flatnonzero(car == vehicle)
        for node in range(16):
            sequence = loaded[selected, node]
            ended = np.flatnonzero(sequence[:-1] & ~sequence[1:])
            for end in ended:
                prior, following = selected[end:end + 2]
                if global_index[following] != global_index[prior] + 1:
                    raise ValueError("Unobserved first unloaded microstep")
                rebound.append([vehicle, node, global_index[following], data[following, node, 8]])
    rebound = np.array(rebound, dtype=float).reshape(-1, 4)
    archived = {}
    with np.load(ARCHIVE, allow_pickle=False) as old:
        for key, values in {
            "teacher": states[:, :28].astype(np.float32), "roof": roof,
            "duty": duty[:, :3], "duty_b": duty[:, 3:], "loads": states[:, 84:],
            "cap": states[:, 52:84].reshape(480, 2, 16),
        }.items():
            archived[key] = {"exact": bool(np.array_equal(old[key], values)),
                             "max_abs": float(np.max(np.abs(old[key] - values)))}
    return {
        "checks": {key: float(value) for key, value in checks.items()},
        "archived_comparison": archived,
        "vehicles_impulse_xyz_ns": [np.sum(force_vectors[car == i] * dt[car == i, None, None], axis=(0, 1)).tolist()
                                    for i in (0, 1)],
        "vehicles_contact_duration_s": [float(dt[(car == i) & loaded.any(1)].sum()) for i in (0, 1)],
        "vehicles_plastic_damper_friction_work_j": [data[car == i, :, 11:14].sum((0, 1)).tolist() for i in (0, 1)],
        "vehicles_first_contact_s": [float(np.min((outer + micro / refinements[outer])[(car == i) & loaded.any(1)]) / HZ)
                                      if np.any((car == i) & loaded.any(1)) else None for i in (0, 1)],
        "vehicles_peak_node_force_n": [float(force[car == i].max()) for i in (0, 1)],
        "vehicle_a_max_permanent_mm": float(states[:, 52:68].max() * 1000),
        "total_integration_microsteps": int(offsets[-1]),
    }, rebound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "results/roof-sample.npz")
    options = parser.parse_args()
    oracle = load_oracle()
    sources = oracle._read_sources()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    previous_tempdir = tempfile.tempdir
    try:
        with tempfile.TemporaryDirectory(prefix="roof-observer-", dir=SCRATCH) as temporary:
            tempfile.tempdir = temporary
            folder = Path(temporary)
            source_hashes = oracle._hashes(sources)
            session = oracle._Session(sources, source_hashes)
            nominal_kn = session.params["yield_n"] / 1000
            arguments = session._args(1., 1., nominal_kn)
            observed, keys, data, refinements = run_pair(folder, oracle, session, arguments)
            verification, rebound = reconstruct(keys, data, refinements, observed)
            meta = {
                "case": "public Cushion nominal roof settings", "outer_hz": HZ,
                "command_hz": 1200, "output_hz": 120, "nominal_yield_kn": nominal_kn,
                "source_sha256": source_hashes, "node_rows": int(len(keys)),
                "native_observer_matches_uninstrumented_full_solve": True,
                **verification,
            }
            with options.output.open("xb") as stream:
                np.savez_compressed(
                    stream, keys=keys, fields=np.array(FIELDS), samples=data, refinement=refinements,
                    node_local_m=session.nodes, report_json=np.array(json.dumps(meta, allow_nan=False)),
                    rebounds=rebound,
                )
            print(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False))
    finally:
        tempfile.tempdir = previous_tempdir


if __name__ == "__main__":
    main()
