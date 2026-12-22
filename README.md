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

| Workload | Plain (`DRAFTS=0`) 1s | `Tree-DFlash2` 1s | **`Tree-MTP` 1s** | Plain 4s agg | `Tree-DFlash2` 4s agg | `Tree-MTP` 4s agg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prose_greedy` | 28.9 tok/s | 33.3 tok/s (+15%) | **40.1 tok/s (+39%)** | **92.6 tok/s** | 76.4 tok/s | 86.8 tok/s |
| `prose_sampled` | 29.3 tok/s | 31.1 tok/s (+6%) | **35.9 tok/s (+23%)** | 84.1 tok/s | 57.3 tok/s | **86.7 tok/s** |
| `code_python` | 29.4 tok/s | 31.7 tok/s (+8%) | **40.6 tok/s (+38%)** | **103.0 tok/s** | 65.7 tok/s | 91.2 tok/s |
| `reasoning` | 28.9 tok/s | 42.9 tok/s (+48%) | **48.4 tok/s (+67%)** | 87.8 tok/s | 66.4 tok/s | **123.2 tok/s (+40%)** |
| Cold prefill (9K) | 1,904 tok/s | **1,973 tok/s** | 1,917 tok/s | — | — | — |
| VRAM | **57.85 GiB** | 59.48 GiB | 60.01 GiB | — | — | — |
| Load time | 38.3 s | **18.6 s** | 39.9 s | — | — | — |
| `tools/check.py` | — | **8/8 PASS** | 7/8 PASS\* | — | — | — |

*\*On `DRAFTS=mtp`, `reasoning` matched for the first 160+ chars before diverging on a tie; `DRAFTS=dflash2` passed
**8/8** checks strictly (`drafted == draft:false`, `concurrent == solo`, structured tool-call JSON, and warm
prompt-cache parity).*

**DFlash2 GB10 patch A/B matrix ([`patches/0001-gb10-dflash2-perf.patch`](patches/0001-gb10-dflash2-perf.patch), draft-side only, 100% lossless target verify):**

| Config (`TF_NEMOCHONK_DF2_*`) | `block_ms` | DFlash2 VRAM | `prose_greedy` (1s / 4s) | `prose_sampled` (1s / 4s) | `code_python` (1s / 4s) | `reasoning` (1s / 4s) | `check.py` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`lbf11`, `65536`, off) | 11.58 ms | 1.63 GiB | 33.3 / 76.4 | 31.1 / 57.3 | 31.7 / 65.7 | 42.9 / 66.4 | **8/8 PASS** |
| `lbf11`, `32768`, `gb10_costs=1` | 10.37 ms | 1.63 GiB | 32.8 / 83.8 | 31.6 / 60.3 | 30.8 / 86.8 | 42.4 / 74.0 | **8/8 PASS** |
| `q8`, `32768`, `gb10_costs=1` | 8.49 ms | 1.63 GiB | **34.5** / 82.2 | 34.1 / 67.5 | 31.6 / 94.5 | 45.1 / 74.5 | **8/8 PASS** |
| `q4`, `32768`, `gb10_costs=1` (v1) | 8.08 ms | 1.13 GiB | 34.0 / **88.9** | **36.4** / **70.8** | 32.2 / 91.4 | **45.8** / 80.1 | **8/8 PASS** |
| `q4`, `32768`, `qhead` + `copy_first` + `plain_guard` + 0-spill `r8`/`gate_down` (v2, 3-run) | 7.67 ms | 1.13 GiB | 35.1 / 83.2 | 35.5 / 70.0 | 32.7 / **96.1** | 44.3 / 83.9 | **8/8 PASS** |
| **`q4`, `32768`, `BN=32` 8×-prefetch Tensor Core MMA + DFlash2 CUDA Graphs + 0-spill LBF11 (default, 3-run)** | **2.83 ms** | **1.13 GiB** | 37.1 / 85.2 | **37.9 / 78.2** | 35.8 / 81.4 | **48.3 / 87.6** | **8/8 PASS** |
| `q4h8` (`q4` body + `q8` head), `32768`, `BN=32` MMA + CUDA Graphs | 3.07 ms | 1.13 GiB | **38.5 / 85.7** | 36.1 / 77.9 | 35.8 / 81.2 | 48.1 / 81.0 | 7/8 PASS\* |
| `q8`, `32768`, `BN=32` 8×-prefetch Tensor Core MMA + DFlash2 CUDA Graphs | 4.47 ms | 1.63 GiB | 36.8 / 81.4 | 37.4 / 75.3 | **36.2** / 88.0 | 47.9 / 85.1 | **8/8 PASS** |
| `q4`, `16384`, `gb10_costs=1` | 7.54 ms | 1.13 GiB | 32.4 / 81.4 | 33.4 / 74.1 | 31.0 / 97.5 | 42.0 / 85.0 | 7/8 PASS\* |

**`DRAFTS=mtp` with both 0-spill fixes (`r8` `lm_head` + `r8/r4` `gate_down`, 3-run, `60.01 GiB` VRAM, **8/8 ALL PASSED**):**
- `prose_greedy`: **40.7 tok/s** (1s) / **85.2 tok/s** (4s agg) *(was 40.1 / 86.8)*
- `prose_sampled`: **37.6 tok/s** (1s) / **80.4 tok/s** (4s agg) *(was 35.9 / 86.7)*
- `code_python`: **42.0 tok/s** (1s) / **96.9 tok/s** (4s agg) *(was 40.6 / 91.2)*
- `reasoning`: **47.9 tok/s** (1s) / **107.0 tok/s** (4s agg) *(was 48.4 / 123.2)*

**What [`patches/0001-gb10-dflash2-perf.patch`](patches/0001-gb10-dflash2-perf.patch) landed (100% lossless target verify):**
- **Target `nc_lbf11_*` spill fixes (`nc_lbf11_sk.cu`, `nc_lbf11_gemv.cu`):** Replaced `xp[RB]` pointer arrays with base pointer + stride on `r8` `lm_head`, `r8`/`r4`/`r2` `gate_down`, `r8` GEMV, and `sk2/3/4_r8` / `sk4_gd_r8` (**`0B` stack, `0B` spill**), lifting **both** `DFlash2` and `MTP` (and lifting 9K cold prefill from `1,973 → 2,250 tok/s`).
- **In-memory `q4`/`q8` DFlash2 weights, 32K `qhead`, `BN=32` 8×-prefetch `m16n8k16` Tensor Core MMA, & DFlash2 CUDA Graphs (`nc_dflash2.cu`, `dflash2*.zig`):** Single-pass Tensor Core MMA over `Wq` with 8× weight/scale MLP prefetching (`0B` spill) + full `encodeBlock` CUDA Graph capture (`prep_g`, `attend_g`, `attend_merge_g` with device-side `dyn_pos`). Cuts `block_ms` by **76%** (`11.58 → 2.83 ms`, near GB10's 1.95 ms memory roofline) and saves **0.50 GiB VRAM** (`58.98 GiB` total), lifting `DFlash2` `reasoning` to **48.3 tok/s** (1s) / **87.6 tok/s** (4s) and `prose_sampled` to **37.9 tok/s** (1s) / **78.2 tok/s** (4s).
- **GB10 cost curve, `.copy_first = true`, `.plain_guard = true`, `.limit_shared_drafts = true` (`dflash2.zig`):** Calibrates the planner for GB10's 273 GB/s unified memory, checks context copies before neural drafting, and lets plain rounds compete with drafted rounds when concurrency makes drafting too costly.

**What didn't help (tested and reverted):**
- Switching `nc_df2_q4_gemv` from coalesced 128B/warp `uint32_t` loads (`r0 += 8`) to strided `uint4` loads (`r0 += 16`) regressed `block_ms` to `9.47–11.55 ms`.
- Shrinking DFlash2 Q4 MMA from `BN=32` (4 warps) to `BN=16` (2 warps, 94 regs) regressed `block_ms` (`5.17 → 5.20 ms`) and `reasoning` 4s (`93.0 → 84.5 tok/s`).
- Raising `DRAFTS=mtp` verify/draft cost estimates in `backend_helpers.zig` / `tree_draft.zig` made the planner draft too shallowly (`code_python` 4s `96.9 → 88.8 tok/s`).
- Software-pipelined prefetching in target MXFP4 (`nc_experts_dec.cu`) and LBF11 (`nc_lbf11_gemv.cu`/`nc_lbf11_sk.cu`) raised `rp4` register pressure (80 regs) and regressed 3 of 4 workloads (`reasoning` `48.3 → 46.8 tok/s`).
- `Q4` 32K shortlist head (`TF_NEMOCHONK_MTP_Q4_HEAD`) and deeper/wider `TreeConfig` (`max_depth=4, expand_max=3, stop_thresh=0.18`) for `DRAFTS=mtp` lifted `reasoning` 1s (`47.9 → 48.9 tok/s`) but slightly regressed `prose_sampled` (`37.6 → 35.7–36.6`) and `code_python` (`42.0 → 41.5–41.7`).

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
| `TF_NEMOCHONK_DF2_QUANT` | `q4` | DFlash2 draft-side weight quant (`q4`, `q4h8`, `q8`, or `lbf11`); target verify stays exact |
| `TF_NEMOCHONK_DF2_SHORTLIST_VOCAB` | `32768` | DFlash2 shortlist vocab size (`2048..65536`) |
| `TF_NEMOCHONK_DF2_GB10_COSTS` | `1` | GB10-calibrated verify cost curve for DFlash2 |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Minimum `MemAvailable` kept free |
| `HOST`, `PORT`, `SERVED_NAME` | `127.0.0.1`, `8888`, `nemochonk-nano-95b` | OpenAI-compatible HTTP endpoint (defaults to `0.0.0.0` when `TENSORFOLD_API_KEY` is set) |

## Credits & Licenses

- `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`: Mistral 5 Ecosystem Open-Weight License.
- `TensorFold`: by ashhart (`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, and `LICENSES/` copied into `/opt/tensorfold/share/doc/tensorfold/`).
- `libtfgrammar.so`: prebuilt from the TensorFold release archive with `xgrammar` Apache-2.0 notices.
