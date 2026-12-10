# Sampling phase calibration

TileSight can model resolved TopK, TopP, and fused TopKTopP mask kernels.
`analyze_sampling()` passes logical traffic and launch geometry through the
native Program analyzer. The S5000 predictor adds a kernel-specific residual
to the matching analytical kernel-body time.

## Inputs and native scheduling

| Input | Source |
| --- | --- |
| Operator, batch `B`, vocabulary `V`, dtype | Call metadata |
| Threads, CTAs per row, clusters, passes, streamed elements | Selected kernel dispatch and source |
| SM count and residency | Architecture profile and matching driver or compiler evidence |
| Uniform `k` and `p` | Call metadata or a labeled scenario |
| Padded visits, active rounds, weighted updates, hottest-bucket counts | Replay of representative inputs or case-specific source analysis |
| Private access instruction widths | Compiled control flow for the same kernel and dtype |

For an ordinary launch, a grid with `q` CTAs per row has `B*q` work units
and `SM_count*residency` slots. The native analyzer reports wave count,
tail work units, and kernel body latency. With the default sampling options,
it prices a partial final wave with the tail's active SMs. For an offline
launch bound to a fixed residency, `work.geometry(sm_count)` gives capacity
and wave counts without a full architecture model. That calculation counts
a CTA cluster as one work unit and partitions SMs by cluster size.

When `k >= V`, TopK skips integer threshold search and fused TopKTopP still
runs the weighted search. With unknown `k`, the native result labels the
branch conditional. Evaluate separate scenarios if the input can take
either branch. The fixtures use representative Normal logits, `k=50` for
regular TopK and fused search, and `p=0.9` for weighted paths.

This CPU example models logical I/O for the pinned H200 TopP fixture.
The fixture has 64 rows, four CTAs per row, and four passes. The example
assumes two resident CTAs per SM.

```python
import tilesight as ts
from tilesight.arch import H200_SXM

work = ts.SamplingWorkload(
    "topp", batch=64, vocab=262_144, dtype="float16", threads=256,
    parts=4, residency=2, passes=4, streamed_elements=196_608, grid_barriers=9,
)
result = ts.analyze_sampling(work, H200_SXM().set_to_microbench())
launch = result.io.launches["mask"]
print(launch.physical_ctas, launch.waves, launch.tail_work_units)
print(result.logical_read_bytes_per_cta, result.logical_write_bytes_per_cta)
```

The result prices I/O. Full kernel estimates also need the device's search
and synchronization costs. Cluster I/O requires a rank-aware adapter to
bind traffic and coordination. The pinned FP16 fused fixture uses four
256-thread CTAs per row on H200. Its MUSA counterpart uses one 1024-thread
CTA per row. To calibrate NVIDIA, bind the actual CUDA launch, compiler
resources, and profiler observations to the same binary before fitting
NVIDIA coefficients. [Pinned H200 cases](https://github.com/tile-ai/TileSight/blob/36ac86d0d16ea4e964d2fce249499e543e5f6843/tools/tileops_cases/suites/tileops-v0.1.0/cases.yaml)

## S5000 kernel-body prediction

The explicit S5000 predictor uses the versioned MP31 profile for
TileOPs-MUSA `eefa3d4` and TileLang-MUSA `0.1.12+musa.5`.
It checks the architecture, kernel revision, residency, and supported
route. Pass the matching analytical baseline in microseconds. The test
fixtures include baselines from the external S5000 architecture profile.

```python
from tilesight.modeling.program.sampling_s5000 import predict_s5000_sampling

work = ts.SamplingWorkload("topk", 1, 57_344, "float16", threads=1024)
activity = ts.SamplingScenario(
    radix_rounds=2, padded_visits=114_688, radix_hot=958,
    search_private_site_bytes=80,
)
estimate = predict_s5000_sampling(
    work, activity, architecture="mtt_s5000_mp31",
    kernel_source_commit="eefa3d4840eb8386168b2f3f64544433701f0ed5",
    analytical_us=0.298671875, k=50,
)
print(estimate.branch, estimate.predicted_us)
```

The predictor adds a **per-launch** residual once. Its fitted wave factors
are already included. The native scheduler prices analytical I/O by wave.
The fitted residual applies the same per-wave factor to full and partial
waves where the formula uses waves.

### TopK

For the single-row, 1024-thread S5000 route, let `d` be bytes per element.

```text
base_extra   = a0 + a1 * (2 * V * d / 262144) + private_rate[dtype] * P_base
search_extra = c0 * active_radix_rounds
             + c1 * padded_element_visits / 100000
             + c2 * sum_peak_bucket_updates / 1000
             + c3 * P_search / 1024
```

`P_base` and `P_search` sum private load/store instruction widths in bytes
per lane over the bypass and search-exclusive sites. They are static
proxies whose relation to timing depends on predication and loop execution.
The fit uses spill-free bypass runs for the base terms, then fits private
access overhead by dtype. The paired search-minus-bypass measurements,
after accounting for analytical synchronization, fit the search terms.
The bypass path adds only `base_extra`.

| S5000 parameter | Fitted value in model units |
| --- | --- |
| `a0`, `a1` | 6.869995, 2.018667 µs |
| `private_rate`, FP16 / BF16 / FP32 | 0.290859 / 0.286752 / 0.059467 µs per static byte per lane |
| `c0, c1, c2, c3` | 10.464347, 12.014422, 0.697678, 39.101326 µs |

### TopP

Let `q` be CTAs per row, `W` waves, `r` passes, `M` histogram bins, and
`S` streamed elements in one row. The average logical bytes per CTA
include rereads and split-row scratch exchange.

```text
read  = (V*d + 4)/q + S*d*(r+1)/q
write = V*d/q
if q > 1:
    read  += 4*q*(1 + M*r)
    write += 4*(1 + M*r)
```

The FP32 residual multiplies
`[1, W*r, W*weighted_updates/(q*100000), grid_barriers, r*q if q > 1 else 0]`
by `[0, 13.305929, 108.385645, 3.882100, 0]` in microseconds.
Weighted updates account for probability weighting and histogram
accumulation together. The timing data resolves their aggregate cost.
If the split launch uses a grid barrier, its entire grid must fit in one
resident wave.

### Fused TopKTopP

The regular FP32 shape prior for Normal logits, `k=50`, and `p=0.9`
uses `W * interpolate(V, per_wave_rates)`. The width anchors
`32768`, `65536`, and `128256` are 86.46872, 172.13260, and 449.21644
µs per modeled wave. Interpolation is bounded by those widths.

With `k >= V`, the weighted search can process the full row. The feature
vector is `[W*V*weighted_rounds/128256, W*weighted_updates/32768, W*weighted_hot/32768]`.
Its coefficients are `[15.264000, 0, 3494.349798]` in microseconds.
The hottest-bucket count acts as a contention proxy.

## Regression and refitting

Run the native dispatch tests, frozen holdout cases, and FP32 TopP refit
with the development dependencies installed.

```bash
python -m pytest tests/test_sampling.py
```

The TopP refit uses 15 training observations and nonnegative least
squares on `measured_us - analytical_us`. It weights each residual by
`1/max(measured_us, 50)` before minimizing squared error.
The 14 holdout cases use separate timings.

| Held-out S5000 cohort | Prior MAPE | Calibrated MAPE | Below 20% |
| --- | ---: | ---: | ---: |
| TopK FP16 / BF16 / FP32, single CTA | 48.16% | 11.07% | 6/6 |
| TopP FP32 | 7.24% | 3.62% | 3/3 |
| Fused FP32, regular | 40.90% | 2.78% | 3/3 |
| Fused FP32, integer-search bypass | 8.80% | 3.75% | 2/2 |

One FP32 fused bypass case at `[72, 98304]` failed mask validation and
is excluded from the latency table. These results cover the recorded
S5000 routes and inputs. The H200 fixture exercises native I/O on CPU.
