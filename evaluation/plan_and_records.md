Goal: prove the benefit of KV quantization and resident KV with MSpecKV.

- **(A) Evaluation: prove benefit of KV quantization + resident KV**
- **(B) Ablation: isolate sensitivity to key system knobs**

Throughout, run **3 independent trials** with `--seed 1,2,3`, then report **mean ± std** over seeds (and also report **delta** between methods).

---

## A) Evaluation: prove benefits of quantization and resident KV

### A1. Context scaling (the strongest “serving” evidence)
**What to test**: throughput vs prefill length at fixed decode length.  
**Why**: shows gains grow when KV movement becomes the bottleneck.  
**Settings (final)**:
- `--on_chip 16 --resident_layers 16 --gamma 8 --gen_len 256`
- `--prefill_lengths 8192,32768` (2 points is enough and saves time)

**Expected result**:
- Baseline tok/s drops a lot at 32K; quant tok/s stays much more stable → **speedup increases sharply** at long context.

**Run (final)**:

```bash
cd /opt/dlami/nvme/mira/.www/TriForce
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=48 torchrun --nproc_per_node=1 evaluation/cxt_len_ablation.py \
    --dataset demo --target llama-7B-128K \
    --budget 4096 --on_chip 16 --gamma 8 --resident_layers 16 \
    --prefill_lengths "8192,16384,24576,32768" --gen_len 256 \
    --seed $s --output_json auto --output_csv /dev/null
done
```

**Quick-check (cheap sanity)**: replace with `--budget 1024 --prefill_lengths 2048,4096 --gen_len 128`.

**Result**:
#### Throughput

| prefill_length | baseline | quant | delta (quant-baseline) | speedup (quant/baseline) |
|---:|---:|---:|---:|---:|
| 8192 | 14.83 ± 0.71 | 22.94 ± 0.70 | 8.10 ± 1.41 | 1.55 ± 0.12 |
| 16384 | 9.79 ± 0.12 | 20.50 ± 0.20 | 10.71 ± 0.32 | 2.09 ± 0.05 |
| 24576 | 6.86 ± 1.34 | 22.78 ± 0.50 | 15.93 ± 1.84 | 3.39 ± 0.74 |
| 32768 | 4.93 ± 0.29 | 19.35 ± 0.62 | 14.42 ± 0.90 | 3.94 ± 0.35 |


#### Latency

| prefill_length | baseline | quant | delta (quant-baseline) | speedup (baseline/quant) |
|---:|---:|---:|---:|---:|
| 8192 | 17.28 ± 0.83 | 11.17 ± 0.34 | -6.11 ± 1.17 | 1.55 ± 0.12 |
| 16384 | 26.16 ± 0.33 | 12.49 ± 0.12 | -13.67 ± 0.45 | 2.09 ± 0.05 |
| 24576 | 38.05 ± 7.43 | 11.24 ± 0.25 | -26.81 ± 7.68 | 3.39 ± 0.74 |
| 32768 | 52.03 ± 3.01 | 13.23 ± 0.42 | -38.80 ± 3.44 | 3.94 ± 0.35 |


#### Accepted

| prefill_length | baseline | quant | delta (quant-baseline) |
|---:|---:|---:|---:|
| 8192 | 6.95 ± 0.28 | 6.45 ± 0.50 | -0.50 ± 0.78 |
| 16384 | 6.38 ± 0.22 | 5.32 ± 0.10 | -1.06 ± 0.32 |
| 24576 | 5.53 ± 1.46 | 5.68 ± 0.09 | 0.15 ± 1.37 |
| 32768 | 4.65 ± 0.68 | 5.15 ± 0.09 | 0.50 ± 0.59 |

**Result analysis**:
Across the context-length sweep, our KV-cache quantization method delivers a clear and growing throughput advantage as prefill increases. The baseline throughput drops sharply from 14.83 ± 0.71 tok/s at 8K to 4.93 ± 0.29 tok/s at 32K, while the quantized variant remains much more stable (about 19–23 tok/s across the same range). As a result, the speedup increases monotonically with context length, from 1.55 ± 0.12× (8K) to 3.94 ± 0.35× (32K). Latency shows the same pattern, with the quantized method reducing end-to-end latency by 6.11 ± 1.17 s at 8K and by 38.80 ± 3.44 s at 32K, corresponding to the same speedup factors when measured as baseline/quant latency.


### A2. Separate “quantization-only” vs “quant + resident KV”
**Key idea**: in your implementation, setting `resident_layers=0` disables the resident KV cache (but still uses KV quantization).  
So a resident-layer sweep that includes **0** gives you:
- **Quantization benefit**: compare baseline vs quant at `resident_layers=0`
- **Resident KV benefit**: compare quant at `resident_layers=0` vs quant at larger values

**What to test**: `resident_layers_values 0,8,16` at a fixed long-ish context.  
**Settings (final)**:
- `--prefill 16384` (strong signal but cheaper than 32768)
- `--on_chip 16 --gamma 8 --gen_len 256`
- `--resident_layers_values 0,8,16`

**Expected result**:
- At `0`: quant beats baseline (transfer/compression benefit).
- Increasing resident layers improves quant further and then starts to saturate.

**Run (final)**:

```bash
cd /opt/dlami/nvme/mira/.www/TriForce
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=48 torchrun --nproc_per_node=1 evaluation/resident_layer_ablation.py \
    --dataset demo --target llama-7B-128K \
    --budget 4096 --on_chip 16 --gamma 8 \
    --prefill 16384 --gen_len 256 \
    --resident_layers_values "0,8,16" \
    --seed $s --output_json auto --output_csv /dev/null
done
```

**Quick-check (cheap sanity)**: use `--budget 1024 --prefill 2048 --gen_len 128 --resident_layers_values "0,4,8"`.

**Result**:
#### Throughput

| resident_layers | baseline | quant | delta (quant-baseline) | speedup (quant/baseline) |
|---:|---:|---:|---:|---:|
| 0 | 12.42 ± 4.40 | 13.21 ± 3.58 | 0.78 ± 1.17 | 1.09 ± 0.10 |
| 8 | 12.18 ± 4.59 | 14.89 ± 4.31 | 2.71 ± 1.17 | 1.26 ± 0.17 |
| 16 | 8.50 ± 1.31 | 24.12 ± 1.94 | 15.62 ± 2.53 | 2.89 ± 0.56 |


#### Latency

| resident_layers | baseline | quant | delta (quant-baseline) | speedup (baseline/quant) |
|---:|---:|---:|---:|---:|
| 0 | 22.62 ± 7.12 | 20.51 ± 5.20 | -2.12 ± 2.26 | 1.09 ± 0.10 |
| 8 | 23.35 ± 7.77 | 18.34 ± 5.02 | -5.01 ± 3.66 | 1.26 ± 0.17 |
| 16 | 30.64 ± 5.18 | 10.66 ± 0.87 | -19.98 ± 5.42 | 2.89 ± 0.56 |


#### Accepted

| resident_layers | baseline | quant | delta (quant-baseline) |
|---:|---:|---:|---:|
| 0 | 6.03 ± 0.46 | 5.81 ± 0.54 | -0.22 ± 0.66 |
| 8 | 5.79 ± 0.38 | 5.65 ± 0.86 | -0.15 ± 0.64 |
| 16 | 5.20 ± 1.03 | 6.04 ± 0.39 | 0.84 ± 1.30 |

**Result analysis**:
TODO

## B) Ablation study: necessary knobs only (keep it small)

### B1. Offload pressure via on-chip layers (2 points)
**What to test**: change how much is offloaded by varying `on_chip_layers`.  
**Why**: shows the method helps more when offload traffic is heavier.  
**Settings (final)**:
- `--prefill 16384 --gen_len 256 --resident_layers 16`
- `--on_chip_layers 8,16` (only two points)

**Expected result**:
- With fewer on-chip layers (more offload), quantization speedup is larger.

**Run (final)**:

```bash
cd /opt/dlami/nvme/mira/.www/TriForce
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=48 torchrun --nproc_per_node=1 evaluation/on_chip_ablation.py \
    --dataset demo --target llama-7B-128K \
    --budget 4096 --gamma 8 \
    --prefill 16384 --gen_len 256 \
    --resident_layers 16 --on_chip_layers "4,8,12,16,18" \
    --seed $s --output_json auto --output_csv /dev/null
done
```

**Quick-check**: `--budget 1024 --prefill 2048 --gen_len 128 --on_chip_layers "4,8,16"`.

**Result**:
#### Throughput

| on_chip_layers | baseline | quant | delta (quant-baseline) | speedup (quant/baseline) |
|---:|---:|---:|---:|---:|
| 4 | 6.72 ± 0.52 | 9.74 ± 0.85 | 3.02 ± 1.36 | 1.46 ± 0.25 |
| 8 | 7.52 ± 1.58 | 9.69 ± 1.55 | 2.18 ± 2.13 | 1.32 ± 0.35 |
| 12 | 8.19 ± 0.68 | 10.89 ± 0.61 | 2.70 ± 0.74 | 1.33 ± 0.11 |
| 16 | 9.23 ± 1.05 | 20.01 ± 2.47 | 10.78 ± 1.96 | 2.17 ± 0.20 |
| 18 | 9.53 ± 0.73 | 22.08 ± 1.92 | 12.55 ± 1.84 | 2.32 ± 0.23 |


#### Latency

| on_chip_layers | baseline | quant | delta (quant-baseline) | speedup (baseline/quant) |
|---:|---:|---:|---:|---:|
| 4 | 38.23 ± 3.05 | 26.40 ± 2.20 | -11.83 ± 5.22 | 1.46 ± 0.25 |
| 8 | 35.00 ± 6.68 | 26.90 ± 4.59 | -8.10 ± 7.79 | 1.32 ± 0.35 |
| 12 | 31.40 ± 2.56 | 23.55 ± 1.31 | -7.85 ± 2.36 | 1.33 ± 0.11 |
| 16 | 27.99 ± 3.38 | 12.92 ± 1.54 | -15.07 ± 2.54 | 2.17 ± 0.20 |
| 18 | 26.98 ± 2.15 | 11.65 ± 0.99 | -15.33 ± 2.14 | 2.32 ± 0.23 |


#### Accepted

| on_chip_layers | baseline | quant | delta (quant-baseline) |
|---:|---:|---:|---:|
| 4 | 5.80 ± 0.37 | 6.07 ± 0.44 | 0.27 ± 0.81 |
| 8 | 5.83 ± 1.37 | 5.31 ± 0.90 | -0.52 ± 1.88 |
| 12 | 5.67 ± 0.62 | 5.43 ± 0.31 | -0.24 ± 0.77 |
| 16 | 5.60 ± 0.58 | 5.14 ± 0.69 | -0.46 ± 0.41 |
| 18 | 5.57 ± 0.39 | 5.57 ± 0.39 | -0.00 ± 0.55 |

**Result analysis**:
TODO

### B2. Output length sensitivity (2 points only)
**What to test**: short vs longer generation at fixed prefill.  
**Why**: confirms the benefit persists during decoding and isn’t a one-off.  
**Settings (final)**:
- `--prefill 8192 --on_chip 16 --resident_layers 16 --gamma 8`
- `--gen_lens 256,1024`

**Expected result**:
- Quant stays faster at both lengths; speedup may vary but should remain positive.

**Run (final)**:

```bash
cd /opt/dlami/nvme/mira/.www/TriForce
for s in 1 2 3; do
  CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=48 torchrun --nproc_per_node=1 evaluation/output_len_ablation.py \
    --dataset demo --target llama-7B-128K \
    --budget 4096 --on_chip 16 --gamma 8 --resident_layers 16 \
    --prefill 8192 --gen_lens "256,512,768,1024,1536,2048" \
    --seed $s --output_json auto --output_csv /dev/null
done
```

**Quick-check**: `--budget 1024 --prefill 2048 --gen_lens "128,256"`.

**Result**:
#### Throughput

| x | baseline | quant | delta (quant-baseline) | speedup (quant/baseline) |
|---:|---:|---:|---:|---:|
| 256 | 18.14 ± 1.07 | 24.74 ± 1.73 | 6.61 ± 2.69 | 1.37 ± 0.17 |
| 512 | 18.34 ± 1.54 | 28.81 ± 4.91 | 10.47 ± 3.73 | 1.57 ± 0.17 |
| 768 | 19.94 ± 1.72 | 25.71 ± 1.87 | 5.77 ± 3.07 | 1.30 ± 0.17 |
| 1024 | 19.86 ± 0.24 | 27.75 ± 1.61 | 7.89 ± 1.40 | 1.40 ± 0.07 |
| 1536 | 19.87 ± 0.31 | 28.03 ± 3.86 | 8.16 ± 3.79 | 1.41 ± 0.19 |
| 2048 | 19.42 ± 1.26 | 31.12 ± 2.08 | 11.70 ± 2.96 | 1.61 ± 0.19 |


#### Latency

| x | baseline | quant | delta (quant-baseline) | speedup (baseline/quant) |
|---:|---:|---:|---:|---:|
| 256 | 14.15 ± 0.86 | 10.38 ± 0.73 | -3.77 ± 1.52 | 1.37 ± 0.17 |
| 512 | 28.06 ± 2.46 | 18.10 ± 2.94 | -9.96 ± 1.48 | 1.57 ± 0.17 |
| 768 | 38.70 ± 3.19 | 29.97 ± 2.09 | -8.73 ± 4.55 | 1.30 ± 0.17 |
| 1024 | 51.56 ± 0.62 | 36.98 ± 2.14 | -14.58 ± 1.62 | 1.40 ± 0.07 |
| 1536 | 77.32 ± 1.22 | 55.47 ± 7.40 | -21.85 ± 7.26 | 1.41 ± 0.19 |
| 2048 | 105.74 ± 7.10 | 66.01 ± 4.59 | -39.73 ± 10.35 | 1.61 ± 0.19 |


#### Accepted

| x | baseline | quant | delta (quant-baseline) |
|---:|---:|---:|---:|
| 256 | 6.97 ± 0.20 | 6.61 ± 0.45 | -0.36 ± 0.60 |
| 512 | 7.14 ± 0.27 | 7.16 ± 0.52 | 0.03 ± 0.33 |
| 768 | 7.55 ± 0.39 | 6.60 ± 0.30 | -0.95 ± 0.46 |
| 1024 | 7.45 ± 0.09 | 7.02 ± 0.30 | -0.43 ± 0.23 |
| 1536 | 7.53 ± 0.15 | 7.04 ± 0.63 | -0.49 ± 0.78 |
| 2048 | 7.61 ± 0.35 | 7.67 ± 0.25 | 0.06 ± 0.55 |

**Result analysis**:
TODO


## What you will be able to claim (cleanly) with this design
- **Quantization helps** (A2 at `resident_layers=0`, and A1 especially at long context).
- **Resident KV helps beyond quantization** (A2: quant improves as resident layers increase).
- **Benefit scales with offload pressure** (B1).
- **Benefit persists across decoding lengths** (B2).
- All results are backed by **3-seed mean ± std** and **delta/speedup**.

If you tell me your time budget (e.g., “I can only afford ~6 total runs”), I can further cut this to the absolute minimum while still separating **quant-only** vs **quant+resident**.