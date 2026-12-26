<h1 align="center">NemoChonk-Nano-95B-A7B + DFlash2 on one DGX Spark (TensorFold SM12.1)</h1>

Serve [**`mistralai/NemoChonk-Nano-95B-A7B-Preview`**](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano, 95B total / ~6.7B active MoE) with
[**`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`**](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)
on a single **NVIDIA DGX Spark (GB10, 128 GB unified memory, SM12.1)** using TensorFold's dedicated native CUDA server
`tensorfold-nemochonk` (built from [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) `v1.4.8` / `f72ae86`), with **zero quality loss**.

```bash
./start.sh              # build image, download DFlash2 (~1.84 GB) if needed, serve on 127.0.0.1:8888
DRAFTS=mtp ./start.sh restart   # fastest measured mode on GB10 (built-in Tree-MTP, 32K shortlist)
./stop.sh               # stop and remove the container, freeing GPU memory
```

> **Security default:** TensorFold v1.4.7+ refuses to bind `0.0.0.0` without `TENSORFOLD_API_KEY`. This recipe
> defaults to `HOST=127.0.0.1` when `TENSORFOLD_API_KEY` is unset. Set both `HOST=0.0.0.0` and `TENSORFOLD_API_KEY=...`
> for LAN access.

## Why built from source (`tensorfold-nemochonk`)

The prebuilt `v1.4.8` `tensorfold-native` release binary does **not** compile in the NemoChonk CUDA backend.
`scripts/prepare.sh` builds the dedicated `tensorfold-nemochonk` server via `zig build nemochonk-cuda-serve`
(`Zig 0.17.0`, `nvcc`, `-Dnemochonk-sm=121`, `-Doptimize=fast`) from `ashhart/TensorFold` `v1.4.8` (`f72ae86`), which
includes:

- **`3d015573c9`:** Restores SM12.1 exactness across cuBLAS `clamped_relu2`, `rows=9..16`, and deterministic DSA top-k.
- **`3e45641271`:** Tekken v15 grammar metadata, parallel Tree-MTP transitions, and Mistral tool fixes.
- **`80ce935ce9`:** Recovers bare Mistral `offered_tool[ARGS]{...}` calls when `[TOOL_CALLS]` is omitted.
- **`9aee5eed14`:** Tekken v15 native `MODEL_SETTINGS` `json_schema`, canonical tools, and turn merging.
- **`bebf87c4cf`:** Bit-exact Blackwell `sm_121` `cp.async` + swizzled `ldmatrix` MMA, LBF11, GDP, and DSA speedups.

`libtfgrammar.so` (xgrammar) is taken from the SHA-256-verified official `v1.4.8` release archive.

## Measured Performance on This DGX Spark (GB10, 121 GiB, SM12.1)

Measured with `python3 tools/bench.py` (`--context 131072 --parallel 4 --prompt-cache-gib 16`, `max_tokens=256`,
`ignore_eos`, 100% lossless bit-exact `LBF11` BF16 + native `MXFP4` + exact `BF16` KV):

| Workload | Plain (`DRAFTS=0`) 1s\* | `Tree-DFlash2` 1s (`0001`–`0009`) | **`Tree-MTP` 1s (`0001`–`0009`)** | Plain 4s agg\* | `Tree-DFlash2` 4s agg (`0001`–`0009`) | **`Tree-MTP` 4s agg (`0001`–`0009`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prose_greedy` | 28.9 tok/s | 41.4 tok/s (+43%) | **44.7 tok/s (+55%)** | 92.6 tok/s | 97.0 tok/s (+5%) | **111.3 tok/s (+20%)** |
| `prose_sampled` | 29.3 tok/s | **42.3 tok/s (+44%)** | 41.6 tok/s (+42%) | 84.1 tok/s | 98.6 tok/s (+17%) | **100.3 tok/s (+19%)** |
| `code_python` | 29.4 tok/s | 37.8 tok/s (+29%) | **46.2 tok/s (+57%)** | 103.0 tok/s | 110.1 tok/s (+7%) | **121.7 tok/s (+18%)** |
| `reasoning` | 28.9 tok/s | 51.4 tok/s (+78%) | **52.2 tok/s (+81%)** | 87.8 tok/s | 102.4 tok/s (+17%) | **130.6 tok/s (+49%)** |
| **MEAN** | 29.1 tok/s | 43.2 tok/s (+48%) | **46.2 tok/s (+59%)** | 91.9 tok/s | 102.0 tok/s (+11%) | **116.0 tok/s (+26%)** |
| Cold prefill (9K) | 1,904 tok/s | **2,473 tok/s** (3.65 s) | 2,386 tok/s (3.78 s) | — | — | — |
| VRAM | **57.85 GiB** | 62.83 GiB (`VISION=1`) | 63.82 GiB (`VISION=1`) | — | — | — |
| Load time | **38.3 s** | 44.1 s | 45.4 s | — | — | — |
| `tools/check.py` | — | **8/8 PASS** | **8/8 PASS** | — | — | — |

*\*`Plain (DRAFTS=0)` is the unpatched `v1.4.8` baseline (`VISION=0`, single run). `Tree-DFlash2` (3-run median) and
`Tree-MTP` (5-run median) reflect the current `0001`–`0009` official `nvcc 13.3` image with `VISION=1`. Compared to the
unpatched `v1.4.8` drafted modes (`Tree-DFlash2`: 1s MEAN `34.8`, 4s MEAN `66.5`; `Tree-MTP`: 1s MEAN `41.3`, 4s MEAN
`97.0`, `7/8 PASS`), `0001`–`0009` lifts `Tree-DFlash2` by **+24% 1s / +53% 4s** and `Tree-MTP` by **+12% 1s / +20% 4s**
while passing **`8/8`** checks strictly (`drafted == draft:false`, `concurrent == solo`, structured tool-call JSON, and
warm prompt-cache parity).*

**DFlash2 GB10 patch progression (`0001`–`0009`, draft-side + lossless target verify):**

| Config (`TF_NEMOCHONK_DF2_*`) | `block_ms` | DFlash2 VRAM | `prose_greedy` (1s / 4s) | `prose_sampled` (1s / 4s) | `code_python` (1s / 4s) | `reasoning` (1s / 4s) | `check.py` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`lbf11`, `65536`, off) | 11.58 ms | 1.63 GiB | 33.3 / 76.4 | 31.1 / 57.3 | 31.7 / 65.7 | 42.9 / 66.4 | **8/8 PASS** |
| `lbf11`, `32768`, `gb10_costs=1` | 10.37 ms | 1.63 GiB | 32.8 / 83.8 | 31.6 / 60.3 | 30.8 / 86.8 | 42.4 / 74.0 | **8/8 PASS** |
| `q8`, `32768`, `gb10_costs=1` | 8.49 ms | 1.63 GiB | 34.5 / 82.2 | 34.1 / 67.5 | 31.6 / 94.5 | 45.1 / 74.5 | **8/8 PASS** |
| `q4`, `32768`, `gb10_costs=1` (v1) | 8.08 ms | 1.13 GiB | 34.0 / 88.9 | 36.4 / 70.8 | 32.2 / 91.4 | 45.8 / 80.1 | **8/8 PASS** |
| `q4`, `32768`, `qhead` + `copy_first` + `plain_guard` + 0-spill `r8`/`gate_down` (v2, 3-run) | 7.67 ms | 1.13 GiB | 35.1 / 83.2 | 35.5 / 70.0 | 32.7 / 96.1 | 44.3 / 83.9 | **8/8 PASS** |
| `q4`, `32768`, `BN=32` 8×-prefetch Tensor Core MMA + DFlash2 CUDA Graphs + 0-spill LBF11 (v3, 3-run) | 2.83 ms | 1.13 GiB | 37.1 / 85.2 | 37.9 / 78.2 | 35.8 / 81.4 | 48.3 / 87.6 | **8/8 PASS** |
| `q4`, `32768`, single-pass `r16`/`rp8_gt4` + batched multi-stream DFlash2 + multi-stream & >2K CUDA Graphs + GPU Gumbel sampler (v4, 3-run) | 2.84 ms | 1.17 GiB | 37.3 / 92.8 | 37.9 / 80.3 | 35.1 / 106.3 | 46.0 / 93.6 | **8/8 PASS** |
| `q4`, `32768`, + bit-exact `W2StripeK32` sparse W2 + `SK2`/`split2` `gdp_qkvg` + `lmhead_reg_r8` prefetch (`0003`, 3-run) | 2.84 ms | 1.17 GiB | 37.6 / 97.1 | 40.1 / 85.4 | 40.3 / 92.9 | 46.7 / 103.2 | **8/8 PASS** |
| `q4`, `32768`, `LBF11-Lane24` + fused sample + `W2` 16-warp SK + L2 MMA (`0005`, `VISION=1`, 3-run) | 3.08 ms | 1.17 GiB | 43.0 / 100.7 | 41.9 / 92.0 | 37.3 / 109.0 | 50.4 / 99.0 | **8/8 PASS** |
| `q4`, `32768`, SM12.1 streaming cache hints + `xp_w1` prefetch + batched DF2 graph (`0006`, `VISION=1`, 3-run) | 2.68 ms | 1.17 GiB | 40.9 / 96.0 | 41.7 / 94.4 | 37.8 / 104.1 | 50.4 / 107.4 | **8/8 PASS** |
| `q4`, `32768`, `RB<=4` SK prefetch + `W2` `rn=8` 0-spill + recalibrated costs (`0007`, `VISION=1`, 3-run) | 2.68 ms | 1.17 GiB | 39.9 / 97.8 | 40.8 / 97.0 | 37.1 / 97.8 | 50.9 / 101.0 | **8/8 PASS** |
| `q4`, `32768`, 2-inst `nc_bf16x4` + LM-head `g+1` prefetch + recalibrated costs (`0008`, `VISION=1`, 3-run) | **2.64 ms** | 1.17 GiB | 41.2 / 97.0 | 41.5 / 95.6 | 37.6 / 99.8 | 50.8 / 109.8 | **8/8 PASS** |
| **`q4`, `32768`, WideRes 0B stack + DF2 24 KiB XOR-swizzled MMA `ldmatrix` + `nc_bf16x4` (current default, `0009`, `VISION=1`, 3-run)** | 2.71 ms | **1.17 GiB** | **41.4 / 97.0** | **42.3 / 98.6** | **37.8 / 110.1** | **51.4 / 102.4** | **8/8 PASS** |
| `q4h8` (`q4` body + `q8` head), `32768`, `BN=32` MMA + CUDA Graphs | 3.07 ms | 1.13 GiB | 38.5 / 85.7 | 36.1 / 77.9 | 35.8 / 81.2 | 48.1 / 81.0 | 7/8 PASS\* |
| `q8`, `32768`, `BN=32` 8×-prefetch Tensor Core MMA + DFlash2 CUDA Graphs | 4.47 ms | 1.63 GiB | 36.8 / 81.4 | 37.4 / 75.3 | 36.2 / 88.0 | 47.9 / 85.1 | **8/8 PASS** |
| `q4`, `16384`, `gb10_costs=1` | 7.54 ms | 1.13 GiB | 32.4 / 81.4 | 33.4 / 74.1 | 31.0 / 97.5 | 42.0 / 85.0 | 7/8 PASS\* |

**`DRAFTS=mtp` with the full patch stack (`0001`–`0009`, official rebuilt Docker image `nvcc 13.3`, `VISION=1`, 5-run median for both 1s and 4s, `8/8 ALL PASSED` on `tools/check.py`):**
- `prose_greedy`: **44.7 tok/s** (1s med, peak 45.4) / **111.3 tok/s** (4s med, peak 117.7)
- `prose_sampled`: **41.6 tok/s** (1s med, peak 42.3) / **100.3 tok/s** (4s med, peak 108.3)
- `code_python`: **46.2 tok/s** (1s med, peak 46.4) / **121.7 tok/s** (4s med, peak 131.7)
- `reasoning`: **52.2 tok/s** (1s med, peak 53.0) / **130.6 tok/s** (4s med, peak 138.6)
- **MEAN:** **46.2 tok/s** (1s med) / **116.0 tok/s** (4s med) · Cold prefill (9,019 tokens): **2,386 tok/s** (`3.78s`; **2,473 tok/s** / `3.65s` on `DFlash2`) · VRAM: `63.82 GiB` (`62.83 GiB` on `DFlash2`)

**`DRAFTS=dflash2` with the full patch stack (`0001`–`0009`, official rebuilt Docker image `nvcc 13.3`, `VISION=1`, `block_ms=2.71 ms`, 3-run median for both 1s and 4s, `8/8 ALL PASSED` on `tools/check.py`):**
- `prose_greedy`: **41.4 tok/s** (1s med, peak 43.3) / **97.0 tok/s** (4s med, peak 98.5)
- `prose_sampled`: **42.3 tok/s** (1s med, peak 43.3) / **98.6 tok/s** (4s med, peak 99.0)
- `code_python`: **37.8 tok/s** (1s med, peak 37.9) / **110.1 tok/s** (4s med, peak 116.5)
- `reasoning`: **51.4 tok/s** (1s med, peak 52.6) / **102.4 tok/s** (4s med, peak 118.8)
- **MEAN:** **43.2 tok/s** (1s med, **+0.9%** vs `0008` `42.8`) / **102.0 tok/s** (4s med, **+1.5%** vs `0008` `100.5`)

**What [`patches/0009-sm121-wideres-zerostack-df2-swiz24k.patch`](patches/0009-sm121-wideres-zerostack-df2-swiz24k.patch) landed (0 B extra VRAM, 0-ULP bit-exact, 100% lossless):**
- **Zero-stack Wide Residual kernels (`nc_wide_res_fast.cu`):** Replaces dynamically-indexed `float4 m1a[2], m1b[2], m2a[2], m2b[2]` with explicit scalar register variables for `D8 <= 512` (`D=3072 -> D8=384`) in both `nc_wide_read_norm_fast` and `nc_wide_write_read_fast`, eliminating the **`128 B` local-memory stack frame** on all **144 launches per forward pass** (`0B stack / 0B spill`, 79 regs, zero warnings). Lowers `T=1: 31.99 -> 31.76 ms` (`T=2: 34.46 -> 34.34`, `T=3: 36.76 -> 36.71`), lifts 12K prefill to `3,494.1 tok/s` (`9K cold prefill 2,444 -> 2,473 tok/s` on DFlash2), and lifted host `nvcc 13.0` MTP 3-run median to `46.4 / 124.1 tok/s`.
- **24.0 KiB exact XOR-swizzled SMEM + `ldmatrix` & `nc_bf16x4` in DFlash2 (`nc_dflash2.cu`):** Switches `nc_df2_q_mma_impl` from `LD=264` (`25,344 B` SMEM, capped at 1 CTA/SM at 48 KiB default) to `nc_df2_swiz256` (**`24,576 B` exact** — 2× SMEM occupancy at 48 KiB, 4 CTAs/SM at 100 KiB!) with bank-conflict-free `nc_ldmatrix_x4`/`x2` (`0B` stack/spill, `q8_mma` regs `148/154 -> 128`), and replaces the remaining `__bfloat1622float2` calls in `nc_df2_q4_gemv`/`q8_gemv` with 2-inst bit-exact `nc_bf16x4`. Lifts official `nvcc 13.3` DFlash2 3-run median from `42.8 / 100.5` to **`43.2 / 102.0 tok/s`** (`code_python 4s 99.8 -> 110.1`, peak `116.5`).
- **Dead-branch cleanup (`nc_lbf11_sk.cu`):** Removes the unreachable duplicate `else` branch in `nc_lbf11_lmhead_sample_reg_impl` (`if constexpr (RB <= 16)` is always true for all instantiated `RB = 1..16`).

**`DRAFTS=mtp` with `0001`–`0008` (previous official rebuilt Docker image `nvcc 13.3`, `VISION=1`, 5-run median, `8/8 ALL PASSED` on `tools/check.py`):**
- `prose_greedy`: **45.5 tok/s** (1s med, peak 46.1) / **108.6 tok/s** (4s med, peak 124.4)
- `prose_sampled`: **41.3 tok/s** (1s med, peak 43.3) / **103.5 tok/s** (4s med, peak 111.0)
- `code_python`: **46.4 tok/s** (1s med, peak 46.5) / **133.6 tok/s** (4s med, peak 142.4)
- `reasoning`: **52.8 tok/s** (1s med, peak 52.9) / **129.9 tok/s** (4s med, peak 137.8)
- **MEAN:** **46.5 tok/s** (1s med, **+2.0%** vs `0007` `45.6`) / **118.9 tok/s** (4s med, **+4.4%** vs `0007` `113.9`) · Cold prefill (9,019 tokens): **2,385 tok/s** (`3.78s`; **2,444 tok/s** / `3.69s` on `DFlash2`) · VRAM: `63.82 GiB` (`62.83 GiB` on `DFlash2`)

**`DRAFTS=dflash2` with `0001`–`0008` (previous official rebuilt Docker image `nvcc 13.3`, `VISION=1`, `block_ms=2.64 ms`, 3-run median, `8/8 ALL PASSED` on `tools/check.py`):**
- `prose_greedy`: **41.2 tok/s** (1s med, peak 43.6) / **97.0 tok/s** (4s med, peak 99.5)
- `prose_sampled`: **41.5 tok/s** (1s med, peak 43.7) / **95.6 tok/s** (4s med, peak 98.2)
- `code_python`: **37.6 tok/s** (1s med, peak 37.9) / **99.8 tok/s** (4s med, peak 109.0)
- `reasoning`: **50.8 tok/s** (1s med, peak 51.5) / **109.8 tok/s** (4s med, peak 114.1)
- **MEAN:** **42.8 tok/s** (1s med, **+1.4%** vs `0007` `42.2`) / **100.5 tok/s** (4s med, **+2.1%** vs `0007` `98.4`)

**What [`patches/0008-sm121-bf16-unpack-lmhead-prefetch-recal.patch`](patches/0008-sm121-bf16-unpack-lmhead-prefetch-recal.patch) landed (0 B extra VRAM, 0-ULP bit-exact, 100% lossless):**
- **2-inst bit-exact `nc_bf16x4` shift/mask (`nc_common.cuh`):** Replaces `__bfloat1622float2` (3 ALU insts per 2 BF16s: `IMAD.U32` + `PRMT` + `IMAD.U32`) with `__uint_as_float(w.x << 16)` / `__uint_as_float(w.x & 0xFFFF0000u)` (2 insts, 0-ULP bit-exact for all non-NaN BF16) across every kernel in the engine. Cuts `nc_lbf11_sk2_bf16_r16` SASS from `2,304 → 2,184` insts (`PRMT 124 → 0`, `IMAD.U32 257 → 129`, `LOP3.LUT 94 → 220`).
- **Multi-row LM-head `g+1` streaming prefetch & `0B` spill cleanup (`nc_lbf11_sk.cu`):** Extends software-pipelined `g+1` `sm2`/`bp` streaming prefetch to `nc_lbf11_lmhead_reg_impl` (`RB <= 12`) and `nc_lbf11_lmhead_sample_reg_impl` (`RB <= 16`), adjusts `nc_lbf11_lmhead_sample_reg_r16` `MIN_BLK` from `4 → 3` (**`0B` spill** and **0 warnings** across all kernels in `nc_lbf11_sk.cu`), and removes dead `lane_mask` locals. Cuts `head` at `rows=12` (`6.97 → 6.72 ms`) and `rows=16` (`7.47 → 7.04 ms`), and target verify latency `T=4: 38.58 → 38.27`, `T=8: 45.97 → 45.55`, `T=12: 55.64 → 54.47 ms` (**−1.17 ms**), `T=16: 64.21 → 62.40 ms` (**−1.81 ms**), and `MTP r=1 ASCII_32K = 2.11 ms/step`.
- **Recalibrated GB10 verify cost tables (`backend_helpers.zig`, `tree_draft.zig`, `dflash2.zig`):** Updates all three verify latency curves to the measured post-`0008` `T=1..16` sweep (linearly interpolating intermediate rows).

**`DRAFTS=mtp` with `0001`–`0007` (previous official Docker image `nvcc 13.3`, `VISION=1`, 5-run median, `8/8 ALL PASSED` on `tools/check.py`):**
- `prose_greedy`: **43.9 tok/s** (1s med, peak 45.7) / **106.7 tok/s** (4s med, peak 116.8)
- `prose_sampled`: **41.2 tok/s** (1s med, peak 41.8) / **102.2 tok/s** (4s med, peak 106.8)
- `code_python`: **45.9 tok/s** (1s med, peak 46.3) / **116.6 tok/s** (4s med, peak 125.0)
- `reasoning`: **51.2 tok/s** (1s med, peak 52.9) / **130.3 tok/s** (4s med, peak 133.4)
- **MEAN:** **45.6 tok/s** (1s med, **+2.7%** vs `0006` `44.4`) / **113.9 tok/s** (4s med, vs `0006` `115.2`) · Cold prefill (9,019 tokens): **2,362 tok/s** (`3.82s`; **2,440 tok/s** / `3.70s` on `DFlash2`)

**`DRAFTS=dflash2` with `0001`–`0007` (previous official Docker image `nvcc 13.3`, `VISION=1`, `block_ms=2.68 ms`, 3-run median, `8/8 ALL PASSED` on `tools/check.py`):**
- `prose_greedy`: **39.9 tok/s** (1s med) / **97.8 tok/s** (4s med)
- `prose_sampled`: **40.8 tok/s** (1s med) / **97.0 tok/s** (4s med)
- `code_python`: **37.1 tok/s** (1s med) / **97.8 tok/s** (4s med)
- `reasoning`: **50.9 tok/s** (1s med) / **101.0 tok/s** (4s med)
- **MEAN:** **42.2 tok/s** (1s med) / **98.4 tok/s** (4s med)

**What [`patches/0007-sm121-sk-prefetch-w2-spill-tree-mtp-fused-top4.patch`](patches/0007-sm121-sk-prefetch-w2-spill-tree-mtp-fused-top4.patch) landed (0 B extra target VRAM, 100% lossless target verify):**
- **`RB <= 4` `g+1` streaming prefetch & `W2StripeK32` `rn=8` spill fix (`nc_lbf11_sk.cu`, `nc_experts_dec.cu`):** Software-pipelines the next `g+1` `sm2`/`bp` streaming load in `nc_lbf11_sk_gemv_impl` and `nc_lbf11_sk4_gd_impl` (`RB <= 4`, `0B` spill), and hoists `sc_pair` after the inner `while (nz_mask != 0u)` loop in `nc_w2_kmaj_run8` (dropping `nc_xp_w2_rp8_gt4` from `16B stack / 20B store / 72B load` to **`0B stack / 0B spill`**). Cuts target verify `T=1: 32.13 → 32.03 ms` and `T=16: 65.07 → 64.21 ms` (**−0.86 ms**).
- **Adaptive Tree-MTP unlock + fused 2-stage LBF11 Top-4 softmax (`nc_lbf11_sk.cu`, `kernel_types.zig`, `kernels.zig`, `kernels_dense.zig`, `forward.zig`, `tree_draft.zig`, `serve_engine.zig`, `environment_nemochonk.zig`):** Enables `TF_NEMOCHONK_MTP_TREE=1` by default for lone greedy streams (`f.drafts = 7`, `f.shared_mtp_cap = 3`, 7-entry `mtp_prior`, fixing `runDraftSlot` to pass `.max_nodes = 7` and `held_is_tree = true` when `plan.len > 0` to prevent the earlier `NemochonkWindow` mismatch). Adds `nc_lbf11_top4_part_r1/r2/r4` + `nc_lbf11_top4_join` (67/77/92/39 regs, **`0B` spill**, exact ids & probs `< 1e-5` vs `dense` + `draftTop4Softmax` in `--selftest`), eliminating FP32 logits DRAM traffic on every Tree-MTP level. Lifts `code_python 1s` **+7.5%** (`42.7 → 45.9 tok/s`, peak `46.3`) and `prose_greedy 1s` (`42.7 → 43.9 tok/s`, peak `45.7`).
- **4-stream MTP `plain_guard = false` & recalibrated GB10 verify costs (`backend_helpers.zig`, `tree_draft.zig`, `dflash2.zig`):** Disables online `plain_guard` calibration on MTP only (keeps DFlash2 `.plain_guard = true`), eliminating the bimodal trap where 4-stream `prose_greedy`/`code_python` snapped to plain `~100–101 tok/s` (`4s` MEAN rebounded **`106.0 → 113.9 tok/s`**, `reasoning 4s` **`130.3 tok/s`**), and updates `mtp_window_costs`, `verify_ms`, `gb10_verify_window_costs`, and `f.mtp_step_ms = 1.40`.

**`DRAFTS=mtp` with `0001`–`0006` (previous official image `nvcc 13.3`, `VISION=1`, 3-run median for both 1s and 4s, `8/8 ALL PASSED` on `tools/check.py`):**
- `prose_greedy`: **42.7 tok/s** (1s med, peak 45.6) / **115.6 tok/s** (4s med, peak 128.7)
- `prose_sampled`: **40.2 tok/s** (1s med, peak 41.5) / **96.8 tok/s** (4s med, peak 108.4)
- `code_python`: **42.7 tok/s** (1s med, peak 43.1) / **125.1 tok/s** (4s med, peak 131.5)
- `reasoning`: **52.1 tok/s** (1s med, peak 54.0) / **123.4 tok/s** (4s med, peak 138.3)
- **MEAN:** **44.4 tok/s** (1s med) / **115.2 tok/s** (4s med) · Cold prefill (9,019 tokens): **2,384 tok/s** (`3.78s`; **2,453 tok/s** / `3.68s` on `DFlash2`)

**`DRAFTS=dflash2` with the full patch stack (`0001`–`0006`, official rebuilt Docker image `nvcc 13.3`, `VISION=1`, `block_ms=2.68 ms`, 3-run median for both 1s and 4s, `8/8 ALL PASSED` on `tools/check.py`\*):**
- `prose_greedy`: **40.9 tok/s** (1s med, peak 42.2) / **96.0 tok/s** (4s med, peak 97.0)
- `prose_sampled`: **41.7 tok/s** (1s med, peak 41.8) / **94.4 tok/s** (4s med, peak 95.8)
- `code_python`: **37.8 tok/s** (1s med, peak 37.8) / **104.1 tok/s** (4s med, peak 105.3)
- `reasoning`: **50.4 tok/s** (1s med, peak 51.1) / **107.4 tok/s** (4s med, peak 114.8)
- **MEAN:** **42.7 tok/s** (1s med) / **100.5 tok/s** (4s med)

**What [`patches/0006-sm121-l1-stream-xp-prefetch-df2-batch-graph.patch`](patches/0006-sm121-l1-stream-xp-prefetch-df2-batch-graph.patch) landed (0 B extra target VRAM, 100% lossless target verify):**
- **SM12.1 streaming weight cache hints (`ld.global.nc.L1::no_allocate`, `nc_common.cuh`, `nc_dense_common.cuh`, `nc_lbf11_sk.cu`, `nc_lbf11_gemv.cu`, `nc_experts_dec.cu`):** Adds zero-policy-register `nc_ld_stream_u8/u16/u32/u2/u4` (`#if __CUDA_ARCH__ >= 1200`, `__ldg` fallback) on streaming weight reads (`sm`, `bp`, `esc_off`, `esc`, `w1p`, `w1s`, `w2p`; keeps `__ldg` on `w2s` `sc_pair`), plus hoisted `x_base0` and clamp-free `if (rn == RB)` fast paths across `sk_gemv_impl`, `sk4_gd_impl`, `lmhead_reg_impl`, and `lmhead_sample_reg_impl` (`0B` spills across `nc_lbf11_sk.cu`). Cuts `xp_w2` **−57%** at `r=1` (`1.45 → 0.62 ms`), **−28%** at `r=8` (`5.55 → 3.95 ms`), **−24%** at `r=12` (`7.13 → 5.41 ms`), and **−27%** at `r=16` (`8.35 → 6.12 ms`).
- **1-group software-pipelined `nc_xp_w1_r1` streaming prefetch (`nc_experts_dec.cu`):** Pre-issues next `g+8` MXFP4 weight/scale streaming loads across `K=768` (`64 regs`, `0B` spill), improving `xp_w1 r=1` (`2.31 → 2.24 ms`) and `MTP r=1 body` (`0.75 → 0.65 ms`).
- **DFlash2 `MR=1`/`MR=4` MMA specialization + batched `topk32`/`treeWalk`/`walk` + 4-stream `encodeBlockBatch` CUDA Graph (`nc_dflash2.cu`, `nc_route.cu`, `dflash2*.zig`):** Splits `nc_df2_q_mma_impl<IS_Q4, MR>` into overlapped `MR=1` (`m16`, `5<=rows<=16`) and `MR=4` (`64` rows/CTA) with streaming `Wq`/`Wsc` loads (`0B` spill), adds 1-launch batched `nc_df2_topk32_part_batch`, `nc_df2_tree_walk_batch` (`0B` spill), and `nc_df2_walk_batch` (`0B` spill), and caches 4-stream `encodeBlockBatch` in `BatchGraphKey`. Cuts `block_ms` **−13.0%** (`3.08 → 2.68 ms` under `nvcc 13.3`).
- **Pure 0-ULP `SK` decode/verify dispatch & recalibrated cost curves (`kernels_dense.zig`, `backend_helpers.zig`, `dflash2.zig`):** Keeps all `rows <= 16` target projections and `lmheadArgmaxR1` (`UTF8_64K` `1.45 ms` vs `2.83 ms` on `lmh_mma`) on exact 0-ULP `SK` (while upgrading `nc_lbf11_mma_*` and adding `nc_lbf11_lmhead_mma_sample`, `0B` spill, for prefill/selftest). Apples-to-apples 3-run median under host `nvcc 13.0` vs `0005`: **MTP `42.7/116.3 → 45.5/117.6` (+6.6% 1s / +1.1% 4s)**, **DFlash2 `41.8/94.8 → 42.5/101.0` (+1.7% 1s / +6.5% 4s)**.

**`DRAFTS=mtp` with `0001`–`0005` (previous official image `nvcc 13.3`, `VISION=1`, 3-run 1s / 1-run 4s, `8/8 ALL PASSED`):**
- `prose_greedy`: **43.3 tok/s** (1s) / **117.3 tok/s** (4s agg) *(was 41.0 / 93.1 on `0004`, **+5.6% 1s / +26.0% 4s**)*
- `prose_sampled`: **40.2 tok/s** (1s) / **114.1 tok/s** (4s agg) *(was 39.2 / 99.6 on `0004`, **+2.6% 1s / +14.6% 4s**)*
- `code_python`: **42.9 tok/s** (1s) / **142.1 tok/s** (4s agg) *(was 41.3 / 104.4 on `0004`, **+3.9% 1s / +36.1% 4s**)*
- `reasoning`: **49.9 tok/s** (1s) / **118.4 tok/s** (4s agg) *(was 48.1 / 131.7 on `0004`, **+3.7% 1s**)*
- Cold prefill (9,019 tokens): **2,333 tok/s** (`3.87s`; **2,429 tok/s** / `3.71s` on `DFlash2`)

**`DRAFTS=dflash2` with the full patch stack (`0001`–`0005`, official rebuilt Docker image `nvcc 13.3`, `VISION=1`, 3-run, `8/8 ALL PASSED` on `tools/check.py`):**
- `prose_greedy`: **43.0 tok/s** (1s) / **100.7 tok/s** (4s agg) *(was 39.1 / 100.5 on `0004`, **+10.0% 1s**)*
- `prose_sampled`: **41.9 tok/s** (1s) / **92.0 tok/s** (4s agg) *(was 42.8 / 90.4 on `0004`, **+1.8% 4s**)*
- `code_python`: **37.3 tok/s** (1s) / **109.0 tok/s** (4s agg) *(was 39.3 / 92.4 on `0004`, **+18.0% 4s**)*
- `reasoning`: **50.4 tok/s** (1s) / **99.0 tok/s** (4s agg) *(was 49.4 / 97.9 on `0004`, **+2.0% 1s / +1.1% 4s**)*

**What [`patches/0005-lbf11-lane24-fused-sample-w2-sk16-df2-l2.patch`](patches/0005-lbf11-lane24-fused-sample-w2-sk16-df2-l2.patch) landed (0 B extra target VRAM, 100% lossless target verify):**
- **`LBF11-Lane24` per-lane packed bit-exact LBF11 (`nc_dense_common.cuh`, `nc_lbf11_pack.cu`, `nc_lbf11_sk.cu`, `nc_lbf11_gemv.cu`):** Packs 4 lanes' 24-bit exponent codes into 3 `uint32_t` words (exact same 96 B/block footprint, 1 warp shuffle instead of 24) with warp-uniform `__any_sync` escape guard. Eliminates ALL register spills across `nc_lbf11_sk.cu` and `nc_lbf11_gemv.cu` (`lmhead_reg_r12`: 72B→0B, `lmhead_reg_r16`: 48B→0B, `sk4_gd_r12`: 8B→0B).
- **Warp-parallel `lmhead_reg` + fused bit-exact `lmheadSampleMr` (`nc_lbf11_sk.cu`, `kernels_dense.zig`, `forward.zig`, `forward_graphs.zig`, `backend.zig`):** Assigns one lane per batch row in register `(bv, bi)` tracking and enables 1-block weight prefetch for `RB<=8` (`rows=16 head 7.49 → 7.06 ms`, `0B` spill). Adds fused bit-exact LBF11 LM-head + Gumbel-max sampling (`nc_lbf11_lmhead_sample_reg_r1..r16` + `nc_lbf11_lmhead_sample_join_mr`, `0B` spill, 100% exact match in selftest) whenever all batch rows satisfy `is_greedy != 0 || min_log <= -24.0f`, eliminating FP32 logits DRAM writes and 2 extra DRAM read passes.
- **16-warp Split-K + 4-way `nz_mask` prefetch `W2StripeK32` (`nc_experts_dec.cu`, `kernels_seq.zig`):** Upgrades `nc_w2_kmaj_run` / `nc_w2_kmaj_run8` uniformly across `r=1..16` to 16 split-K warps (`512 threads`, `sm_red[16][64]`, `nc_xp_w2_r1` 39 regs / 0B spill / 100% occupancy) with 4-way `nz_mask` prefetch on `RN<=2` (exact 16-way balanced tree, 0-ULP consistent across `r=1..16`). Cuts `xp_w2` **−44.1%** at `rows=1` (`1.45 → 0.81 ms`), **−23.8%** at `rows=8` (`5.51 → 4.20 ms`), **−19.0%** at `rows=12` (`7.21 → 5.84 ms`), and **−21.5%** at `rows=16` (`8.42 → 6.61 ms`).
- **4-stream DFlash2 `nc_df2_q4_mma` / `nc_df2_q8_mma` L2 tiling (`nc_dflash2.cu`, `dflash2_kernels.zig`):** Reuses dequantized `sm_w[32, 264]` across up to 4 row tiles (`64` rows/CTA, `acc[4][4]` unrolled with `0B` stack frame / `0B` spill), loading & dequantizing the 56.6 MB `draft_head_q` once instead of 4× on 4-stream DFlash2.
- **Recalibrated GB10 cost curves & contiguous 4s MTP copy (`backend_helpers.zig`, `tree_draft.zig`, `dflash2.zig`, `backend.zig`):** Updated `mtp_window_costs` (extended through `width=16`), `verify_ms`, and `gb10_verify_window_costs` to measured post-`0005` `T=1..16` latencies, and added a contiguous `copyFrom` fast path in batched MTP `draft()`.
- **Measured GB10 target verify sweep (`72L + LMHead`, CUDA Graphs, host `nvcc 13.0`):** `T=1: 31.94 ms` (was `32.69`), `T=2: 34.39` (was `35.29`), `T=3: 36.76` (was `37.41`), `T=4: 38.62` (was `39.42`), `T=5: 40.54` (was `41.80`), `T=8: 45.77` (was `47.38`, **−1.61 ms**), `T=12: 55.58` (was `58.38`, **−2.80 ms / −4.8%**), `T=16: 65.02` (was `70.44`, **−5.42 ms / −7.7%**).

**`DRAFTS=mtp` with `0001`–`0004` (previous official image `nvcc 13.3`, `VISION=1`, 3-run, `8/8 ALL PASSED`):**
- `prose_greedy`: 41.0 / 93.1 · `prose_sampled`: 39.2 / 99.6 · `code_python`: 41.3 / 104.4 · `reasoning`: 48.1 / 131.7

**`DRAFTS=dflash2` with `0001`–`0004` (previous official image `nvcc 13.3`, `VISION=0`, 3-run, `7/8 PASS`\*):**
- `prose_greedy`: 39.1 / 100.5 · `prose_sampled`: 42.8 / 90.4 · `code_python`: 39.3 / 92.4 · `reasoning`: 49.4 / 97.9

**What [`patches/0004-gb10-zero-spill-and-batch-opt.patch`](patches/0004-gb10-zero-spill-and-batch-opt.patch) landed (0 B extra target VRAM, 100% lossless target verify):**
- **Target `r12` row bucket, zero-spill LBF11 `SK2/3/4` + `SK4_GD` + `lmhead_reg`, and parallel `SK2` `gdp_qkvg` (`r=1..16`):** Fixed the +12.5 ms `r=8 -> r=12` latency cliff where every `r16` LBF11 kernel spilled (`REG:96 STACK:16`, `lmhead_reg_r16 REG:138`). Added dedicated `r12` (`rows = 9..12`) bucket, extended parallel `SK2` for `gdp_qkvg` (`N = 18528`) across all `rows = 1..16`, switched sampled FP32 `lm_head` (`r=1..5`) to 0-spill `1rw`, removed `xp[RB]` stack array in `2rw_impl`, and tuned `__launch_bounds__` (`STACK:0` on all `sk2/3/4`, `sk4_gd` except 8B on `r12`, `lmhead_reg_r2..r8`, and `lmhead_argmax_r1` with 1-block prefetch).
- **MoE `xpW2Rp4` 2× grid fix, single-pass `RN=8` `W2`, compacted `gt4` slots, & 4-key vectorized `nc_dsa_mqa_attend` (`nc_experts_dec.cu`, `nc_dsa.cu`, `kernels_seq.zig`, `round.zig`, `layer.zig`):** Fixed `xpW2Rp4` launching `(N+31)/32` instead of `(N+63)/64` (50% dummy CTAs), added single-pass `nc_w2_kmaj_run8` for hot experts (`count = 5..8`), compacted `count > 4` slots into `slots + 3*experts` (`nslots[2]`), and tiled 4 keys per 2 `__syncthreads()` with `uint2` loads in `nc_dsa_mqa_attend`.
- **Graphed GPU Gumbel sampling & 4-stream batched MTP CUDA Graph (`nc_route.cu`, `forward.zig`, `forward_graphs.zig`, `backend.zig`):** Moved `sample_rows` upload before graph replay so `sampleGumbelF32` runs inside target decode/verify CUDA Graphs, added `nc_gather_bf16_rows`, and captured multi-stream batched MTP drafting into `GraphCache.runDraftBatch` (single upfront H2D staging).
- **Measured GB10 target verify sweep (`72L + LMHead`, CUDA Graphs, host `nvcc 13.0`):** `T=1: 32.60 ms` (was `32.95`), `T=2: 35.27` (was `36.20`), `T=3: 37.48` (was `38.41`), `T=4: 39.63` (was `39.94`), `T=5: 41.83` (was `43.63`), `T=8: 47.25` (was `50.30`, **−3.05 ms**), `T=12: 57.93` (was `68.28`, **−10.35 ms / −15.2%**), `T=16: 70.01` (was `76.46`, **−6.45 ms / −8.4%**).

**What [`patches/0003-w2-zero-skip-and-gb10-target-opt.patch`](patches/0003-w2-zero-skip-and-gb10-target-opt.patch) landed (0 B extra VRAM, 0-ULP bit-exact target verify):**
- **Bit-exact `W2StripeK32` activation zero-skipping (`nc_experts_dec.cu`, `nc_experts_mma.cu`, `weights.zig`, `layer.zig`):** Measured `clamped_relu2` routed MoE sparsity on real tokens is **85.8–88.6%** (`rows=1`), **83.0–84.9%** joint-zero (`rows=4`), and **81.4–82.7%** (`rows=8`). Repacks routed `W2` in-place on GPU at load into K-major `[G=128][N_TILES=12][j=0..31][m=0..31]` (`0 B` extra resident VRAM, `53.72 GiB == 53.72 GiB`) and skips exact-zero `xp_act` columns via `__ballot_sync` + `__ffs` (36–47 regs, 0 spills, 0-ULP identical). Cuts `xp_w2` **3.09×** at `rows=4` (`7.08 → 2.29 ms`) and **~2.0×** at `rows=8..16` (`12.22 → 6.24 ms`, `18.77 → 8.99 ms`), and updates `nc_experts_mma.cu` prefill MMA for K-major `W2` (+8.3% cold prefill `2,255 → 2,443 tok/s`).
- **Bit-exact `SK2`/`split2` `gdp_qkvg` & `lmhead_reg_r8` prefetch (`nc_lbf11_sk.cu`, `nc_lbf11_gemv.cu`, `kernels_dense.zig`):** Enables `SK2` for `gdp_qkvg` (`N=18528`) at `rows=1..5` (cutting `gdp_qkvg` `12.40 → 11.48 ms` at `rows=4`, ~242 GB/s) and adds matching 2-half `split2` FP32 reduction in `nc_lbf11_gemv_1rw_impl` (`rows=6..16`, also dropping `r8` to 55 regs / 0 spills) for strict 0-ULP invariance across `rows=1..16`, plus 1-block prefetch in `lmhead_reg_r8` (`6.10 → 5.82 ms`).
- **Measured GB10 target verify sweep (`72L + LMHead`, CUDA Graphs):** `T=1: 32.61 ms` (was `33.66`), `T=4: 39.68 ms` (was `43.71`, **−4.03 ms / +10.2%**), `T=8: 49.76 ms` (was `53.54`, **−3.78 ms / +7.6%**), `T=12: 65.60 ms` (was `71.07`), `T=16: 72.28 ms` (was `78.66`, **−6.38 ms / +8.8%**). Recalibrated GB10 verify cost curves in `dflash2.zig`, `backend_helpers.zig`, and `tree_draft.zig`.

**What [`patches/0001-gb10-dflash2-perf.patch`](patches/0001-gb10-dflash2-perf.patch) landed (100% lossless target verify):**
- **Target `nc_lbf11_*` spill fixes + single-pass `r16` LBF11 & `rp8_gt4` MXFP4 (`nc_lbf11_sk.cu`, `nc_lbf11_gemv.cu`, `nc_experts_dec.cu`, `layer.zig`):** Replaced `xp[RB]` pointer arrays with base pointer + stride (`0B` stack, `0B` spill), added single-pass `r16` LBF11 kernels (`rows = 9..16` read dense/head weights once instead of twice), and split routed MXFP4 into `rp4_m4` (`count <= 4`, 69/76 regs, 0 spill) + `rp8_gt4` (`count >= 5`, 8 tokens/weight pass, 0 spill).
- **Multi-stream (`nseg = 1..8`) & long-context (`>2K`) CUDA Graphs (`forward_graphs.zig`, `backend.zig`):** Replaced `long_ctx: bool` with `nseg` and power-of-2 `sparse_bkt` bucketing (128-entry ring cache), enabling CUDA Graph replay for multi-stream verify and `>2048`-token sparse DSA contexts.
- **Batched multi-stream DFlash2 & MTP drafting (`dflash2_state.zig`, `dflash2_forward.zig`, `dflash2.zig`, `backend.zig`, `backend_helpers.zig`):** Added `absorbBatch` + `encodeBlockBatch` (single weight read across up to 8 streams, +0.03 GiB VRAM, `.batched = true`) and batched multi-stream MTP drafting (`f.draft_streams = true`, 1 `encodeMtpEx` + 1 `lmheadArgmaxMr` per depth step + 1 final sync). Lifts 4-stream `code_python` to **106.3 tok/s** (`DFlash2`, +30.6%) and **117.4 tok/s** (`MTP`, +21.2%), and `MTP` `reasoning` to **126.1 tok/s** (+17.9%).
- **GPU-side exact Gumbel-max sampling (`nc_route.cu`, `forward.zig`, `forward_graphs.zig`, `backend.zig`, `round.zig`):** Keeps unmasked `T > 0, top_k == 0, top_p >= 1.0` sampling on GPU (bit-exact with `lanes.gpu_full.sample`), avoiding 1 MB/row logit DtoH copies (+30–35% faster drafted sampled decode on `top_p=1.0`, verified bit-identical across CPU, GPU drafted/plain, and 4 concurrent streams).
- **Upstream `nc_dsa_kv_ix_write` shared-memory WAR race fix (`nc_dsa.cu`):** Separated `part_s[4]`, `part_v[4]`, `part_m[4]` reductions in FP8 indexer key quantization (caught by `compute-sanitizer --tool racecheck`; 0 hazards, 23 regs, 0 spill).
- **In-memory `q4`/`q8` DFlash2 weights, 32K `qhead`, `BN=32` 8×-prefetch `m16n8k16` Tensor Core MMA, & DFlash2 CUDA Graphs (`nc_dflash2.cu`, `dflash2*.zig`):** Single-pass Tensor Core MMA over `Wq` with 8× weight/scale MLP prefetching (`0B` spill) + full `encodeBlock` CUDA Graph capture (`prep_g`, `attend_g`, `attend_merge_g` with device-side `dyn_pos`). Cuts `block_ms` by **76%** (`11.58 → 2.84 ms`, near GB10's 1.95 ms memory roofline) and saves **0.46 GiB VRAM** (`59.01 GiB` total).
- **GB10 cost curve, `.copy_first = true`, `.plain_guard = true`, `.limit_shared_drafts = true` (`dflash2.zig`):** Calibrates the planner for GB10's 273 GB/s unified memory with single-pass `r16` verify costs, checks context copies before neural drafting, and lets plain rounds compete with drafted rounds when concurrency makes drafting too costly.

**What didn't help (tested and reverted):**
- K-major LBF11 activation zero-skipping (`Lbf11Kmaj`) for `shared_w2` / `df.w2`: measured `shared_w2` joint activation sparsity was only `26–29%` at `rows=4` and `14–18%` at `rows=8` (far below routed `W2`'s `81–85%`), so skipped.
- 1-stream `MTP_TREE=1` (`depth=7` with fused shortlist top-4) and linear `MTP_DEPTH=4` (`shared_mtp_cap=3`): `MTP_DEPTH=4` slightly regressed 1s (`41.2/39.7/41.3/47.5` vs `41.4/41.7/42.0/47.6` at `depth=3`), and `MTP_TREE=1` regressed 1s, failed `exact parity (reasoning)`, and threw `NemochonkWindow` on `code_python`.
- DFlash2 4-stream readout pruning (gathering active `sum_i cap_i` rows before `draft_head` + `hproj` in `encodeBlockBatch`): regressed DFlash2 4s across all 4 workloads (`88.3 / 89.7 / 92.8 / 90.9` vs `94.3 / 90.4 / 94.4 / 101.4`) and dropped `check.py` from `8/8` to `7/8`.
- Updating DFlash2's `gb10_verify_window_costs` table to lower `v2` latencies regressed 4s (`84.9–90.0` vs `88.3–92.8`).
- Switching `nc_df2_q4_gemv` from coalesced 128B/warp `uint32_t` loads (`r0 += 8`) to strided `uint4` loads (`r0 += 16`) regressed `block_ms` to `9.47–11.55 ms`.
- Shrinking DFlash2 Q4 MMA from `BN=32` (4 warps) to `BN=16` (2 warps, 94 regs) regressed `block_ms` (`5.17 → 5.20 ms`) and `reasoning` 4s (`93.0 → 84.5 tok/s`).
- Raising `DRAFTS=mtp` verify/draft cost estimates in `backend_helpers.zig` / `tree_draft.zig` made the planner draft too shallowly (`code_python` 4s `96.9 → 88.8 tok/s`).
- Software-pipelined prefetching in target MXFP4 (`nc_experts_dec.cu`) and LBF11 (`nc_lbf11_gemv.cu`/`nc_lbf11_sk.cu`) raised `rp4` register pressure (80 regs) and regressed 3 of 4 workloads (`reasoning` `48.3 → 46.8 tok/s`).
- `Q4` 32K shortlist head (`TF_NEMOCHONK_MTP_Q4_HEAD`) and deeper/wider `TreeConfig` (`max_depth=4, expand_max=3, stop_thresh=0.18`) for `DRAFTS=mtp` lifted `reasoning` 1s (`47.9 → 48.9 tok/s`) but slightly regressed `prose_sampled` (`37.6 → 35.7–36.6`) and `code_python` (`42.0 → 41.5–41.7`).
- Concurrent `overlap_moe` on small decode/verify batches (`rows <= 16` in `forward.zig`): regressed every verify width `T=1..16` by `+0.04..+0.67 ms` and `MTP r=1` (`2.15 → 2.25 ms`) due to fork/join overhead and LPDDR5x/L2 contention.
- Shared-`X` 4-row/CTA `SK2` (`nc_lbf11_sk2_smx_bf16_r8/r12/r16`, 62–64 regs, 0B spill): per-`g` `__syncthreads()` stalled DRAM-bound warps and dropped occupancy, regressing `T=8 (+0.95 ms)`, `T=12 (+1.44 ms)`, and `T=16 (+1.70 ms)`.
- Hoisted FP4 nibble unpacking in `nc_xp_w1_rp8_gt4` (107 regs, 0B spill): halved occupancy and regressed `xp_w1` by `+0.16..+0.33 ms` at `rows=8, 12, 16`.
- 96-block 48-SM split-DV verify GDP kernel (`nc_gdp_dec_verify`, 56 regs, 0B spill, bit-exact): redundant `conv_head`/`log_x`/`log_k`/`qkvg` reads plus `nc_gdp_onorm` launch regressed real verify `gdp_k` (`rows=4: 0.93 → 1.22 ms`, `rows=8: 1.46 → 1.71 ms`).
- Round 2 LBF11 target Tensor Core MMA dispatch for `rows <= 16` (`BN=32`, `BN=16` 2-warp/all-8-warp 4×K-split, `BN=8` 128-th, and selective `gd_up`+`head`): although `BN=16` flattened `T=16` (`65.02 → 58.32 ms`), it lost `+1.8..+2.2 ms` on `T=1..4` (`38.55 → 40.51 ms`), added `+1.38 ms/step` to `MTP r=1` `UTF8_64K` (`lmh_mma`: `2.83 vs 1.45 ms`), and trailed pure `SK + L1::no_allocate` in 3-run median A/B tests (MTP `42.7/114.2` and `43.6/107.8` vs `45.5/117.6`). `BN=8` (`69 regs`, `T=4: 41.02`, `T=16: 60.09`), `BN=32` (`T=16: 60.15`), `128-th BN=16` (`T=16: 61.38`), and `__launch_bounds__(256, 5)` were all slower.
- Round 2 outer-`j` loop restructure in `nc_xp_w1_rp8_gt4` (107 regs): regressed `xp_w1` at `rows=8..16` (`17.36 → 18.21 ms`).
- Bare `L2::evict_first` (invalid PTX on `sm_121`) and `createpolicy.fractional.L2::evict_first.b64` + `L2::cache_hint`: caused 4–24B register spills and regressed LM-head by `+0.11..+0.28 ms`.
- Round 3 draft-only `Q8` group-32 32K MTP shortlist head (`TF_NEMOCHONK_MTP_Q8_HEAD`, `0B` spill): because `ascii_32k_len` is `65536` while runtime `draft_vocab` is `32768`, the real `32K LBF11` vs `32K Q8` head gap was only `~0.22 ms/step` (`~0.73` vs `0.51 ms`), while `Q8_HEAD=1` regressed 4-stream MTP on all 4/4 workloads (`119.6 → 112.3 tok/s` on `nvcc 13.0`) and added `+0.50 GiB` VRAM and `+5.0s` load time.
- Round 3 batched 4-stream DFlash2 attention (`nc_df2_prep_batch_g`, `nc_df2_attend_batch_g`, `nc_df2_attend_merge_batch_g`, `0B` spill, `kv_ptrs`): neutral on 3-run median (`43.0/100.6` vs `42.5/101.0` on `nvcc 13.0`) while adding `+74 MiB` VRAM for expanded `pm`/`pl`/`po`.
- Round 3 `f.allocate_shared_drafts = true` with `f.drafts = 7` on MTP (without `shared_mtp_cap = 3`): regressed 4-stream MTP (`119.6 → 111.9 tok/s` on `nvcc 13.0`).
- Round 3 spilling kernel experiments: `RB == 8` `g+1` prefetch in `sk_gemv_impl`/`sk4_gd_impl` (`T=8: 45.94 → 46.32`, `T=12: 55.77 → 56.10`, `MTP body: 0.65 → 0.73 ms`), `nc_w1_rp4_smem_run<RN<=2>` prefetch (72 regs, 24B/48B spill, `xp_w1 r=4: 7.01 → 7.27 ms`), `nc_xp_w1_rp8_gt4` `__launch_bounds__(128, 6)` (172B/232B spill, `xp_w1 r=16: 17.25 → 17.74 ms`), and `nc_gdp_dec` `__launch_bounds__(512, 2)` (48B/72B spill, `gdp_k r=16: 2.24 → 2.40 ms`).
- Round 4 LBF11 & `W2` experiments (tested on host `nvcc 13.0` and reverted): branchless `__funnelshift_r` in `nc_lbf11_lane24_codes` (only removed 4 `BSSY`/`BSYNC` while spilling 4–8B on 9 kernels); zero-escape `if/else` loop split in `nc_lbf11_lane24_dec8_f_from` (spilled 8–20B on `lmhead_reg_r8/r16` and `lmhead_sample_reg_r16`, grew static insts `2,184 → 2,280`); pre-converted coalesced split-half FP32 `X` (`F32X` via `nc_bf16_to_f32_g8` into `lbf11_tmp_a`/`b`, doubled `LDG.E.128` `31 → 62` and added extra launches, regressing `T=12: 54.85 → 58.82 ms` / `T=16: 62.44 → 69.34 ms`); cooperative `NW=8` SMEM-`X` (`SMEMX`, `2×G` barriers and sequential `SK` loop destroyed DRAM MLP, regressing `T=12: 54.85 → 65.28 ms` / `T=16: 62.44 → 73.91 ms`); `SK` `RB=8` & `SK4_GD` `RB=8,16` `g+1` prefetch (spilled `r12/r16` or regressed `T=8`); and `nc_experts_dec.cu` `raw << 16` + 2-way `j0/j1` unroll in `nc_w2_kmaj_run8` (spilled 4B/8B on `nc_xp_w2_rp4` and 20B/24B on `nc_xp_w2_rp8_gt4`, slowed `xp_w2` at `r=4,8,12`).
- Round 4 Tree-MTP experiments (reverted): unlocking Tree-MTP for sampled lone streams (removing `and is_greedy` in `backend.zig`) failed `tools/check.py` `exact parity (prose): drafted == draft:false`; raising `TreeConfig.max_depth` from `3` to `5` passed `8/8` parity but regressed 1s MEAN (`46.4 → 44.8 tok/s` on `nvcc 13.0`: `code_python 46.5 → 41.3`, `prose_greedy 45.1 → 43.6`, only `+0.5` on `reasoning`).
- Round 5 kernel & drafter experiments (tested on host `nvcc 13.0` and reverted): cold-patch zero-escape decode in `nc_dense_common.cuh` (warp-wide `__any_sync(em != 0)` spans `32 × 8 = 256` weights/warp, firing 72–98% of warps and executing both loops plus `BRA.DIV` live-range pressure; regressed `T=8: 45.55 → 46.26`, `T=12: 54.47 → 55.96`, `T=16: 62.40 → 64.75 ms`); byte-stepped `xr += x_stride_bytes` in `nc_lbf11_sk.cu` (`nvcc` re-associated it back to `IADD.64 + LEA + LEA.HI.X` and spilled 4B on `lmhead_reg_r16`); `g+1` streaming prefetch on `RB >= 5` SK kernels (`0B` spill, but lowered `MIN_BLK` occupancy and regressed `T=5: 40.31 → 40.82`, `T=8: 45.55 → 47.09`, `T=12: 54.47 → 57.51`, `T=16: 62.40 → 66.75 ms`); 96-block SM-saturated `nc_gdp_dec4` (56 regs, `0B` spill, but 4× redundant Conv1d/weight reads + extra `nc_gdp_onorm` launch regressed `gdp_k` by `+0.18..+0.27 ms` at `rows=8..16`); `__ldg(ws)` + `__launch_bounds__(128, 8)` on `nc_xp_w1_rp4_m4` (flat within noise overall, `xp_w1 r=12: 15.07 → 15.57 ms`); MTP `draft_vocab = 16384` (passed `8/8`, regressed `46.4/124.1 → 44.9/113.6 tok/s` due to missed BPE tokens); and high-confidence `TreeConfig.max_depth = 4` (`cp >= 0.45` gate, passed `8/8`, regressed `46.4/124.1 → 45.5/121.1 tok/s`).

## What is pinned

| Component | Pin |
| --- | --- |
| Engine | `ashhart/TensorFold` `v1.4.8` @ `f72ae86` (`tensorfold-nemochonk`, `Zig 0.17.0`, `sm_121` fatbins) |
| Grammar lib | `libtfgrammar.so` from `v1.4.8` `tensorfold-1.4.8-linux-aarch64.tar.gz` (SHA-256 verified) |
| Target model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `734979ee` (~63.3 GB) |
| Drafter | `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` @ `58774b4a` (~1.84 GB) |
| Base image | `nvcr.io/nvidia/pytorch:26.07-py3` |

## Usage

```bash
./start.sh                                 # default: Tree-DFlash2, 131k ctx, 4 streams, 16 GiB prompt cache
./start.sh restart                         # validate args, then restart cleanly
./start.sh restart --context 262144        # larger context window (model supports up to 1M)
DRAFTS=mtp ./start.sh restart              # built-in Tree-MTP (32K shortlist) instead of DFlash2
DRAFTS=0 ./start.sh restart                # plain decode (--no-drafts)
DRY_RUN=1 ./start.sh                       # print the exact docker run command without changing anything
```

### Verification & Benchmarking

```bash
python3 tools/check.py                     # drafted == draft:false, concurrent == solo, tool JSON, cache parity
python3 tools/bench.py                     # 1s & 4s decode throughput + cold prefill tok/s
```

### Preparing Separately

```bash
scripts/prepare.sh --image-only            # build the Docker image only
scripts/prepare.sh --download-only         # download target + DFlash2 checkpoints only
scripts/prepare.sh --rebuild               # force Docker image rebuild
```

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or `.env`
(see [`.env.example`](.env.example)):

| Setting | Default | Notes |
| --- | --- | --- |
| `DRAFTS` | `dflash2` | `dflash2`, `mtp`, or `0` (`--no-drafts`) |
| `CONTEXT` | `131072` | Up to `1048576` |
| `PARALLEL` | `4` | `1` to `8` (TensorFold NemoChonk CUDA limit) |
| `PROMPT_CACHE_GIB` | `16` | Target + 5-layer DFlash2 KV-ring snapshot budget |
| `MAX_TOKENS` | `32768` | Max completion tokens |
| `TEMPERATURE`, `TOP_P`, `TOP_K` | `1.0`, `1.0`, `0` | Request parameters override defaults |
| `TF_NEMOCHONK_GRAPHS` | `1` | CUDA Graph capture across verify widths `r=1..16` (and DFlash2 `encodeBlock`) |
| `TF_NEMOCHONK_SHORTLIST` | `1` | 32K DFlash2 / 32K MTP UTF-8 shortlist (drafts only) |
| `TF_NEMOCHONK_MTP` | `1` | Built-in MTP when `DRAFTS=mtp` |
| `TF_NEMOCHONK_MTP_TREE` | `1` | Adaptive cost-pruned Tree-MTP for lone greedy streams when `DRAFTS=mtp` |
| `TF_NEMOCHONK_DF2_QUANT` | `q4` | DFlash2 draft-side weight quant (`q4`, `q4h8`, `q8`, or `lbf11`); target verify stays exact |
| `TF_NEMOCHONK_DF2_SHORTLIST_VOCAB` | `32768` | DFlash2 shortlist vocab size (`2048..65536`) |
| `TF_NEMOCHONK_DF2_GB10_COSTS` | `1` | GB10-calibrated verify cost curve for DFlash2 |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Minimum `MemAvailable` kept free |
| `HOST`, `PORT`, `SERVED_NAME` | `127.0.0.1`, `8888`, `nemochonk-nano-95b` | OpenAI-compatible HTTP endpoint (defaults to `0.0.0.0` when `TENSORFOLD_API_KEY` is set) |

## Credits & Licenses

- `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`: Mistral 5 Ecosystem Open-Weight License.
- `TensorFold`: by ashhart (`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, and `LICENSES/` copied into `/opt/tensorfold/share/doc/tensorfold/`).
- `libtfgrammar.so`: prebuilt from the TensorFold release archive with `xgrammar` Apache-2.0 notices.
