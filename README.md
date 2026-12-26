# Triton Softmax and LogSoftmax

Row-wise FP32 Softmax and LogSoftmax kernels written in Triton, checked against double-precision PyTorch results. The Softmax kernel is benchmarked against `torch.softmax` on an NVIDIA Tesla T4.

On a 4096 × 4096 input, the two implementations have similar GPU kernel times under Nsight Compute (0.554 ms for PyTorch, 0.580 ms for the fastest Triton setting). The Triton kernel is memory-bound: its run time barely changes when the SM clock doubles. PyTorch's run time depends on the SM clock, and in one sustained run Triton took about 7% less time. Fusing a scale and bias step into the Softmax kernel gave a speedup of about 2× to 3× over eager PyTorch by removing intermediate memory traffic. Against `torch.compile`, it was 1.2× faster in one session and level in another. On a 32 × 4096 input, most of the Triton call time is spent outside the GPU kernel.

## Implementation

Each Triton program handles one row, so the launch grid is `(n_rows,)`. The block size is the row length rounded up to a power of two, with a minimum of 64.

```python
row = tl.program_id(0)
cols = tl.arange(0, BLOCK_SIZE)
idx = row * n_cols + cols
mask = cols < n_cols

x = tl.load(X_ptr + idx, mask=mask, other=-float('inf'))
x = x - tl.max(x, axis=0)
e = tl.exp(x)
y = e / tl.sum(e, axis=0)              # Softmax
# y = x - tl.log(tl.sum(e, axis=0))    # LogSoftmax
tl.store(Y_ptr + idx, y, mask=mask)
```

- **Numerical stability:** subtracting the row maximum keeps every exponent at or below zero, which prevents overflow for large inputs.
- **Padding value:** out-of-range positions are loaded as negative infinity. They contribute `exp(-inf) = 0` to the sum. Loading them as 0 would enlarge the denominator and give wrong probabilities.
- **LogSoftmax:** computed directly as `x - log(sum(exp(x)))`, which avoids taking the log of a probability that has underflowed to zero.

## Run

Open `triton_softmax_Colab.ipynb` in Google Colab, select a T4 GPU runtime and run the cells in order.

## Correctness

The reference is `torch.softmax` or `torch.log_softmax` evaluated in FP64. All 14 recorded cases passed.

| Kernel | Inputs (8 rows each) | Largest absolute error | Tolerance |
|---|---|---:|---:|
| Softmax | 1, 3, 31, 32, 33, 127, 1000, 1024 and 4096 columns; 1000 columns with values near 1000 | 8.94e-08 | 1e-6 |
| LogSoftmax | 3, 33, 1000 and 4096 columns | 9.64e-07 | 1e-5 |

## Recorded Tesla T4 results

Environment: Google Colab, PyTorch 2.14.1+cu130, Triton 3.8.0. Each value is the mean of 100 launches after 10 warm-up launches, with GPU synchronization before and after the timed loop. Both implementations write to a preallocated output.

These are the initial measurements, with PyTorch always timed first. The 4096 × 4096 PyTorch value is inflated; see the alternating-order check below.

| Softmax implementation | 32 × 4096 (ms) | 4096 × 4096 (ms) |
|---|---:|---:|
| `torch.softmax` | **0.0122** | 0.9066 |
| Triton, `num_warps=1` | 0.0269 | 0.5858 |
| Triton, `num_warps=2` | 0.0236 | 0.5807 |
| Triton, `num_warps=4` | 0.0221 | 0.5741 |
| Triton, `num_warps=8` | 0.0243 | 0.5718 |

### Nsight Compute profile

One profiled launch per configuration, collected with `profile_softmax.py`:

```sh
ncu --target-processes all --clock-control none --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed python profile_softmax.py
```

| Input | Implementation | GPU time (ms) | DRAM read (MB) | DRAM write (MB) | DRAM throughput | SM throughput |
|---|---|---:|---:|---:|---:|---:|
| 32 × 4096 | `torch.softmax` | 0.0085 | 0.60 | 0.05 | 26.18% | 21.36% |
| 32 × 4096 | Triton, `num_warps=1` | 0.0173 | 0.61 | 0.04 | 19.23% | 3.58% |
| 32 × 4096 | Triton, `num_warps=2` | 0.0065 | 0.60 | 0.04 | 30.57% | 4.06% |
| 32 × 4096 | Triton, `num_warps=4` | 0.0059 | 0.59 | 0.05 | 35.17% | 4.80% |
| 32 × 4096 | Triton, `num_warps=8` | 0.0053 | 0.59 | 0.04 | 39.27% | 5.79% |
| 4096 × 4096 | `torch.softmax` | 0.5540 | 73.60 | 74.09 | 84.03% | 27.60% |
| 4096 × 4096 | Triton, `num_warps=1` | 0.5892 | 77.04 | 74.92 | 81.55% | 5.73% |
| 4096 × 4096 | Triton, `num_warps=2` | 0.5906 | 78.12 | 74.99 | 81.92% | 5.78% |
| 4096 × 4096 | Triton, `num_warps=4` | 0.5862 | 78.15 | 74.99 | 82.14% | 5.96% |
| 4096 × 4096 | Triton, `num_warps=8` | 0.5803 | 76.65 | 74.97 | 82.66% | 6.42% |

### Interpretation

- **Large input, memory-bound:** DRAM throughput is above 81% of its sustained peak while SM throughput is about 6% for Triton. Changing `num_warps` from 1 to 8 changes GPU time by about 2%.
- **Small input, overhead-bound:** with `num_warps=4`, the GPU kernel takes 0.0059 ms of a 0.0221 ms average call. Roughly 0.016 ms is spent outside the kernel.
- **The initial 1.6× gap at 4096 × 4096 is not a real speedup:** the first benchmark suggested that Triton was 1.6× faster (0.5718 ms versus 0.9066 ms), but the profiled PyTorch kernel took only 0.5540 ms. The follow-up experiments below show that the gap came from timing PyTorch while the GPU was still at a low SM clock.

### Alternating-order check (4096 × 4096)

Each value is the mean of 100 launches after 10 warm-up launches. Triton uses `num_warps=4`.

| Round | Measured first | `torch.softmax` (ms) | Triton (ms) |
|---:|---|---:|---:|
| 1 | PyTorch | 0.9074 | 0.5741 |
| 2 | Triton | 0.7199 | 0.5740 |
| 3 | PyTorch | 0.6035 | 0.5770 |
| 4 | Triton | 0.5679 | 0.5812 |
| 5 | PyTorch | 0.6137 | 0.5766 |
| 6 | Triton | 0.5652 | 0.5815 |

Over rounds 3 to 6, PyTorch averaged 0.588 ms and Triton 0.579 ms. The difference is smaller than PyTorch's round-to-round variation, and each implementation was faster in two of the four rounds. Ten warm-up launches were not enough for the PyTorch measurement to settle.

### SM clock experiment (4096 × 4096)

After 20 seconds idle, each implementation ran 15 consecutive batches of 100 launches. The SM clock was read through NVML once per batch while work was queued. The memory clock stayed at 5000 MHz throughout.

| Phase | `torch.softmax` | Triton, `num_warps=4` |
|---|---:|---:|
| First batch | 0.9082 ms at 585 MHz | 0.5754 ms at 585 MHz |
| Settled SM clock | 885–900 MHz | 1200–1215 MHz |
| Settled mean time | 0.626 ms (batches 4–15) | 0.582 ms (batches 8–15) |

- **Triton is insensitive to the SM clock.** The clock roughly doubled while the time changed by about 1%, which is strong evidence that the kernel is memory-bound.
- **PyTorch is sensitive to the SM clock.** It slows down markedly at 585 MHz, which explains the inflated first benchmark. The instruction counts below suggest why.
- **Under sustained load, Triton took about 7% less time in this run.** The PyTorch kernel settled at a lower clock. A power limit is a possible reason, but power was not recorded.
- **Clock state also fits the alternating-order results.** PyTorch was faster when it ran right after Triton (about 0.57 ms) than when it ran after itself (about 0.61 ms), consistent with inheriting a higher clock.

### Full Nsight Compute comparison (4096 × 4096)

A separate `ncu --set full` collection, with both kernels profiled at an SM frequency of 1.58 GHz:

| Metric | `torch.softmax` | Triton, `num_warps=4` |
|---|---:|---:|
| Duration | 553.28 µs | 572.96 µs |
| DRAM throughput | 83.83% (266.91 GB/s) | 84.27% (266.30 GB/s) |
| Compute (SM) throughput | 27.63% | 6.11% |
| Executed instructions (warp level) | 38,645,760 | 7,782,400 |
| Threads per block | 1,024 | 128 |
| Registers per thread | 29 | 57 |
| Achieved occupancy | 98.51% | 96.47% |

Both kernels saturate DRAM to a similar degree, so their durations are close at a high SM clock. The PyTorch kernel executes about five times as many instructions for the same work, which is consistent with its greater sensitivity to the SM clock.

## Operator fusion

Because Softmax alone is memory-bound, the next experiment reduces memory traffic instead of tuning the kernel. It computes `softmax(x * scale + bias)`, where `scale` is an inverse temperature and `bias` holds one value per column, similar to temperature and logit bias in LLM sampling. The fused Triton kernel keeps the intermediate result in registers.

Input: 4096 × 4096 FP32 on a Tesla T4. Times are means of three rounds, each averaging 100 launches after 500 warm-up launches, with the order rotated every round.

| Implementation | Full-matrix passes (reads + writes) | Round 1 (ms) | Round 2 (ms) | Round 3 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| PyTorch eager, 3 steps | 6 | 1.6966 | 1.6969 | 1.7019 | 1.698 |
| PyTorch eager, 2 steps (`torch.add` with `alpha`) | 4 | 1.1809 | 1.1830 | 1.2010 | 1.188 |
| Triton, fused | 2 | 0.5690 | 0.5666 | 0.5663 | **0.567** |

The fused kernel is about 3.0× faster than the three-step version and 2.1× faster than the two-step version. This closely matches the 3× and 2× reductions in full-matrix passes. The pass counts are derived from the code, not measured with a profiler. All three versions matched the FP64 reference, with a maximum absolute error of 8.04e-08.

### Comparison with `torch.compile`

`torch.compile` was applied to the three-step version with default settings and measured against the fused kernel in a separate run, using the same warm-up and alternating order. The compiled version also matched the FP64 reference (maximum absolute error 8.04e-08).

| Implementation | Round 1 (ms) | Round 2 (ms) | Round 3 (ms) | Mean (ms) | SM clock |
|---|---:|---:|---:|---:|---:|
| `torch.compile` | 0.6725 | 0.6794 | 0.6906 | 0.681 | 510–525 MHz |
| Triton, fused | 0.5658 | 0.5659 | 0.5658 | **0.566** | 1020–1035 MHz |

- `torch.compile` was about 2.5× faster than the eager three-step version, which is consistent with it fusing the operations. The generated code was not inspected.
- In this session the hand-written kernel was about 1.2× faster than `torch.compile`, but the two ran at very different SM clocks. The gap did not reproduce in the later session below.

### Reproduction with the packaged script

The measurements above came from Colab cells. `fused_softmax.py` was then cloned from GitHub and run in a separate Colab T4 session, with all four versions measured in rotating order. All four passed the correctness check.

| Implementation | Round 1 (ms) | Round 2 (ms) | Round 3 (ms) | Mean (ms) | SM clock |
|---|---:|---:|---:|---:|---:|
| PyTorch eager, 3 steps | 1.6690 | 1.6692 | 1.6680 | 1.669 | 1200–1245 MHz |
| PyTorch eager, 2 steps | 1.1027 | 1.1028 | 1.1027 | 1.103 | 1080–1110 MHz |
| `torch.compile` | 0.5536 | 0.5710 | 0.5738 | 0.566 | 630–675 MHz |
| Triton, fused | 0.5734 | 0.5735 | 0.5735 | 0.574 | 1320 MHz |

- **The fusion speedup reproduced:** about 2.9× over the three-step version and 1.9× over the two-step version.
- **The advantage over `torch.compile` did not:** the two were within about 2%. In this session `torch.compile` ran at 630–675 MHz instead of 510–525 MHz, which is consistent with its run time being limited by the SM clock in the earlier session.
- The cause of the lower clock under `torch.compile` was not determined; power and temperature were not recorded.

To reproduce:

```sh
pip install nvidia-ml-py
python fused_softmax.py
```

## Limitations

- Timings come from Colab T4 runtimes. The 32 × 4096 benchmark was not repeated in alternating order. Small differences between `num_warps` settings may be noise. Each profiled configuration was launched only once.
- Results cover one GPU and two input shapes. They do not show that Triton is faster than PyTorch in general.
- LogSoftmax was checked for correctness but not benchmarked.
- The kernels support contiguous, non-empty 2D FP32 tensors and normalize over the last dimension. An entire row must fit in one program, so very long rows would need a different design.
- The notebook also contains a vector-addition warm-up, an equal-values test and a padding-error demonstration. Their outputs are not part of the recorded results above.
