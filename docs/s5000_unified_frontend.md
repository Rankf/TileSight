# Unified S5000 TileSight frontend

TileSight models an MP31 kernel from its TileLang `PrimFunc`, MUSA lowering and launch metadata, the S5000 hardware profile, and optional offline MCC facts. Translation produces a `tilesight.Program`. TileSight schedules its work against finite L2, shared memory, occupancy, and compute resources. The seven-constant chip model prices the resulting per-launch service and CTA dispatch. Every kernel uses the same equation and chip constants. Operator names, family labels, benchmark IDs, and measured latency are absent from production feature extraction and prediction.

With MCC, the frontend uses compiled Temp registers and shared allocation for residency. It matches late-MIR loop components to repeated TIR loops when their structure agrees, including explicit producer/consumer roles with known widths. Scalar and SFU excess enters the matched loop or the once-per-CTA schedule. The compiler's address-space-5 transactions separate acyclic spills from recurrent private stack traffic. The base private traffic enters L2 service, with a separate multiplier for recurrent traffic. For a declared tensor-bearing async pipeline, async bookkeeping is excluded from extra blocking-sync cost and stage depth reduces occupancy exposure. Blocking sync remains priced.

## Quick start

Save this as `kernel.py` in the checkout.

```python
from tilelang import language as T

@T.prim_func
def add_one(A: T.Tensor((4096,), "float32"), B: T.Tensor((4096,), "float32")):
    with T.Kernel(32, threads=128) as bx:
        for i in T.Parallel(128):
            B[bx * 128 + i] = A[bx * 128 + i] + 1
```

Run the source profiler with offline MCC by default. Append `--no-mcc` for TIR-only analysis.

```bash
python -m tilesight.tilelang kernel.py:add_one --target mp_31 --arch S5000 \
  --arch-profile set_to_microbench --output s5000.json
```

Run the same command in the verified CPU-only image. The output directory is created in the checkout.

```bash
mkdir -p out
docker run --rm --network none --runtime runc --user "$(id -u):$(id -g)" \
  -e USER=tilesight -e HOME=/tmp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/repo" -w /repo --entrypoint bash \
  tilelang-debugger:s5000-0.1.12-musa.5-tileops-e7eba93 \
  -c '/opt/tileops-ci-v012/bin/python3 -m tilesight.tilelang kernel.py:add_one --target mp_31 --arch S5000 --output out/s5000.json'
```

```python
from kernel import add_one
from tilesight.arch import S5000
from tilesight.tilelang import profile_primfunc, profile_source_file

arch = S5000().set_to_microbench()
options = dict(arch="S5000", target_arch="mp_31", arch_profile="set_to_microbench")
compiled = profile_primfunc(add_one, **options)
tir_only = profile_source_file("kernel.py", "add_one", use_mcc=False, **options)
for profile in (compiled, tir_only):
    if profile.status == "complete":
        print(profile.predicted_s, profile.payload()["estimate"]["kernel_body_s"])
        print(profile.compiler_refusal)
    else:
        print(profile.refusal)
```

`predicted_s` includes the chip model. The estimate's `kernel_body_s` is the scheduled TileSight body, before chip calibration and extra L2 service inferred from private MIR traffic. An MCC failure keeps a valid TIR-only estimate when one can be made and gives a `compiler_refusal`. The CLI exits 0 on completion, 3 on a modeling refusal, and 2 on a bad request or unexpected failure. For historical research replay, `s5000_static_precision=False` selects the prior promoted S5000 pricing path in Python.

## Hardware and compiler provenance

| Quantity | Specification or CPU-model rate | Provenance |
|---|---|---|
| MPs and issue width | 60 MPs, 4 warp schedulers/MP, 32 lanes/warp | S5000/MP31 architecture and MUSA occupancy data |
| Core clock | 1.50 GHz nominal, 1.75 GHz active | S5000 profile and measured MCU active clock |
| Memory and cache | 80 GiB DDR, 60 MiB L2, up to 192 KiB configurable shared memory per MP | Vendor S5000 specifications and MP31 configuration |
| Register file | 131,072 physical 32-bit registers/MP, 122,880 effective Temp registers for occupancy | Physical hardware profile and driver occupancy audit |
| FP32 vector | 23.04 TFLOP/s nominal, 26.88 TFLOP/s at active clock | 128 lanes/MP × FMA × chip clock |
| FP64 vector | Native scalar instructions verified. Throughput unqualified | MCC MP31 disassembly and vendor documentation |
| SFU | 0.720 / 0.840 trillion modeled SFU operations/s at nominal / active clocks | Eight units per MP in the S5000 architecture profile |
| FP16 MMA | 184.32 / 215.04 TFLOP/s nominal / active peak and 153.4 TFLOP/s sustained | MP31 MMA geometry and archived P8 probe |
| INT8 and FP8 MMA | 368.64 / 430.08 TOP/s or TFLOP/s nominal / active peak | Profile assumes twice the FP16 issue rate for these modes |
| DDR | 1,600 GB/s peak and 1,401.6 GB/s modeled sustained | S5000 profile and archived bandwidth efficiency of 87.6% |
| L2 | 7,168 GB/s peak and 2,451.456 GB/s modeled sustained | Archived L2 efficiency of 34.2% |
| Shared memory | 11.52 TB/s peak and 10.944 TB/s modeled sustained | 128 B per MP cycle at nominal clock and 95% efficiency |

For a CTA with `T` threads and `R` Temp registers per thread, set `W = ceil(T/32)` and `A = round_up(32R, 128)`. Let `B` be total static plus dynamic shared bytes rounded up to a 256-byte allocation. The hardware cap is `min(16, floor(64/W), floor(4 × floor(30720/A)/W), floor(196608/B))`. A zero-sized allocation contributes no register or shared cap. TileSight applies its additional program-storage constraints. The hardware rule exactly matched **190/192 valid driver queries (98.96%)** among 200 MCC captures. Eight captures lacked a successful query.

### FP64 probe disposition

On 2026-12-11, read-only checks of physical cards **6** (`0000:ca:00.0`) and **7** (`0000:da:00.0`) on the host with driver `3.3.5-server` showed 0% compute load, 0 MiB used and no compute processes. Both cards were assigned to an active container with both device mappings. Card 7 also had a dedicated active CI container, and the host agent held both render nodes open. Neither card qualified for exclusive use. No GPU container or benchmark was launched, so there is no throughput receipt. The qualified profile omits `fp64_cuda_core_flops`. The archived Task 8 research runner has an opt-in FP32/2 sensitivity profile with 189 fixed cases and 132 shapes. That assumption is not a measurement.

See the [Moore Threads S5000 specifications](https://en.mthreads.com/product/S5000).

## Verification and progression

Task 9 promotes Step 8.4 by explicit approval. The prior audit showed important trade-offs on the common 187 cases. Pool GM APE rose from 9.64% to 9.94% and reduction GM APE from 11.06% to 13.58%, even as the overall LOFO and both unseen-shape fits improved.

| Milestone | Fixed N | Fixed unfitted MAPE | Fixed strict LOFO MAPE | Fixed global MAPE | Shapes N | Shape unfitted MAPE | Held-out family MAPE | Shape global MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Old S5000 unified baseline, supplied reference | — | 46.69% | — | — | — | — | — | — |
| Task 1 TIR + MCC | 113 | 34.86% | — | — | — | — | — | — |
| Task 3 | 180 | 42.16% | 36.53% | 31.57% | 124 | 50.92% | 32.61% | 26.62% |
| Task 6 A+B+C | 180 | 38.68% | 24.25% | 22.98% | 124 | 46.37% | 25.19% | 24.55% |
| Task 7 full-cohort audit | 187 | 39.53% | 25.81% | 23.67% | 129 | 47.09% | 27.35% | 25.12% |
| Task 9 Step 8.4 | 187 | 39.29% | 23.74% | 21.91% | 129 | 46.16% | 25.56% | 23.79% |

Earlier milestones cover different cohorts. Task 7 and Task 9 share the same fixed and shape IDs. The supplied official NVIDIA H200 reference is 155/206 within ±30% (75.24%) and 37.72% MARE on its own suite.

| Task 9 scope | N | GM APE | Equal-family GM | Median APE | MAPE | <20% | <30% | Max APE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed unfitted | 187 | 31.90% | 39.49% | 29.65% | 39.29% | 20.86% | 50.80% | 117.35% |
| Fixed strict LOFO | 187 | 9.98% | 17.14% | 8.93% | 23.74% | 67.38% | 77.01% | 349.53% |
| Fixed production global (in sample) | 187 | 9.34% | 16.09% | 8.49% | 21.91% | 69.52% | 78.61% | 277.83% |
| New shape unfitted | 129 | 39.13% | 43.03% | 37.07% | 46.16% | 6.20% | 34.11% | 96.23% |
| New shape family held out | 129 | 12.78% | 17.58% | 13.72% | 25.56% | 67.44% | 74.42% | 336.70% |
| New shape production global | 129 | 11.78% | 17.14% | 10.95% | 23.79% | 69.77% | 78.29% | 267.08% |

The CPU-only replay visited all 205 fixed cases and 171 shape receipts with an empty MCC cache. The 16 LOFO fits excluded the test family from training. Global deployment was fitted on fixed timings only. No shape timings entered any fit. Geometry matching gates inclusion in the primary shape scores.

| Replay diagnostic | Fixed | Shapes |
|---|---:|---:|
| `GEOMETRY_MISMATCH_OR_UNAVAILABLE` | 0 | 13 |
| `INCOMPATIBLE_BUILD` | 0 | 6 |
| `MULTI_KERNEL_OP` | 4 | 4 |
| `PRIMFUNC_EXTRACT_UNSUPPORTED` | 1 | 0 |
| `TILESIGHT_UNSUPPORTEDERROR` | 2 | 3 |
| `TRANSLATE_REFUSAL:INDEX_UNSUPPORTED` | 0 | 2 |
| `TRANSLATE_REFUSAL:OPERATION_UNSUPPORTED` | 1 | 1 |
| `TRANSLATE_REFUSAL:STATEMENT_UNSUPPORTED` | 2 | 2 |
| `TRANSLATE_REFUSAL:UNBOUND_SYMBOL` | 8 | 11 |
| `ok` | 187 | 129 |

### Strict LOFO by family

| Family | N | GM APE |
|---|---:|---:|
| attention | 8 | 45.71% |
| convolution | 8 | 26.64% |
| elementwise | 82 | 4.80% |
| gemm | 9 | 25.40% |
| linear_attention | 6 | 34.49% |
| mamba | 7 | 22.66% |
| moe | 4 | 29.01% |
| norm | 15 | 6.36% |
| pool | 13 | 9.94% |
| quantization | 9 | 31.39% |
| reduction | 13 | 13.58% |
| rope | 3 | 43.61% |
| sampling | 4 | 43.70% |
| sequence_modeling | 2 | 10.87% |
| transform | 1 | 11.64% |
| unknown | 3 | 2.54% |

### Frozen chip constants and 16-fold stability

| Constant | Production value | Fold mean ± SD | Bounds | Fold hits, lower / upper |
|---|---:|---:|---|---:|
| `kernel_launch_us` | 9.20082 | 8.95910 ± 0.75828 | [0.0, 10.0] | 0 / 2 |
| `ddr_rw_util_scale` | 0.89747 | 0.89703 ± 0.01059 | [0.15, 1.0] | 0 / 0 |
| `compute_util_scale` | 0.68376 | 0.68165 ± 0.01638 | [0.15, 1.0] | 0 / 0 |
| `barrier_sync_us_per_wave_site` | 0.15000 | 0.15000 ± 0.00000 | [0.0, 0.15] | 0 / 16 |
| `local_spill_l2_multiplier` | 2.09173 | 2.18337 ± 0.34820 | [0.0, 4.0] | 0 / 0 |
| `low_occupancy_latency_factor` | 2.33216 | 2.34970 ± 0.20060 | [0.0, 3.0] | 0 / 1 |
| `cta_dispatch_ns` | 30.66179 | 30.69578 ± 2.27406 | [0.0, 250.0] | 0 / 0 |

A bound hit is within 0.1% of the allowed interval. Spill pricing came off its upper bound. Additional barrier cost still hits its upper bound in all 16 folds.

### Limits and test results

Static analysis can refuse unresolved data-dependent loop bounds, source incompatibilities, and incomplete multi-stage reconstructions. Finite L2 and private-traffic modeling use static working sets and compiler CFG estimates. Runtime sparsity, MoE load imbalance, transaction coalescing, and bank conflicts need S5000 MCU/MUPTI Joint measurements for a direct diagnosis. The runtime observation spine in the CLI is currently NCU-oriented.

Run the S5000 frontend tests with TileLang-MUSA in CPU-only Docker. The CUDA frontend examples require the upstream CUDA TileLang build. See the [TileLang frontend guide](../tilesight/tilelang/README.md) for the common API.
