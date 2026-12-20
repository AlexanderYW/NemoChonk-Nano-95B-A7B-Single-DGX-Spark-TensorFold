<h1 align="center">NemoChonk-Nano-95B-A7B + DFlash2 on one DGX Spark (TensorFold SM12.1)</h1>

Serve [**`mistralai/NemoChonk-Nano-95B-A7B-Preview`**](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano, 95B total / ~6.7B active MoE) with
[**`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`**](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)
on a single **NVIDIA DGX Spark (GB10, 128 GB unified memory, SM12.1)** using TensorFold's dedicated native CUDA server
`tensorfold-nemochonk` (built from [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) `main@dcb3079`,
post-`v1.4.7`), with **zero quality loss**.

```bash
./start.sh              # build image, download DFlash2 (~1.84 GB) if needed, serve on 127.0.0.1:8888
DRAFTS=mtp ./start.sh restart   # fastest measured mode on GB10 (built-in Tree-MTP, 32K shortlist)
./stop.sh               # stop and remove the container, freeing GPU memory
```

> **Security default:** TensorFold v1.4.7+ refuses to bind `0.0.0.0` without `TENSORFOLD_API_KEY`. This recipe
> defaults to `HOST=127.0.0.1` when `TENSORFOLD_API_KEY` is unset. Set both `HOST=0.0.0.0` and `TENSORFOLD_API_KEY=...`
> for LAN access.

## Why built from source (`tensorfold-nemochonk`)

The prebuilt `v1.4.7` `tensorfold-native` release binary does **not** compile in the NemoChonk CUDA backend.
`scripts/prepare.sh` builds the dedicated `tensorfold-nemochonk` server via `zig build nemochonk-cuda-serve`
(`Zig 0.17.0`, `nvcc`, `-Dnemochonk-sm=121`, `-Doptimize=fast`) from `ashhart/TensorFold` `main@dcb3079`—which also
includes post-`v1.4.7` fixes:

- **`3d015573c9`:** Restores SM12.1 exactness across cuBLAS `clamped_relu2`, `rows=9..16`, and deterministic DSA top-k.
- **`3e45641271`:** Tekken v15 grammar metadata, parallel Tree-MTP transitions, and Mistral tool fixes.
- **`80ce935ce9`:** Recovers bare Mistral `offered_tool[ARGS]{...}` calls when `[TOOL_CALLS]` is omitted.

`libtfgrammar.so` (xgrammar) is taken from the SHA-256-verified official `v1.4.7` release archive.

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
| **`q4`, `32768`, `qhead` + `copy_first` + `plain_guard` + 0-spill `r8`/`gate_down` (default, 3-run)** | **7.67 ms** | **1.13 GiB** | **35.1 / 83.2** | **35.5 / 70.0** | **32.7 / 96.1** | **44.3 / 83.9** | **8/8 PASS** |
| `q4`, `16384`, `gb10_costs=1` | 7.54 ms | 1.13 GiB | 32.4 / 81.4 | 33.4 / 74.1 | 31.0 / 97.5 | 42.0 / 85.0 | 7/8 PASS\* |

**`DRAFTS=mtp` with both 0-spill fixes (`r8` `lm_head` + `r8/r4` `gate_down`, 3-run, `60.01 GiB` VRAM, **8/8 ALL PASSED**):**
- `prose_greedy`: **40.7 tok/s** (1s) / **85.2 tok/s** (4s agg) *(was 40.1 / 86.8)*
- `prose_sampled`: **37.6 tok/s** (1s) / **80.4 tok/s** (4s agg) *(was 35.9 / 86.7)*
- `code_python`: **42.0 tok/s** (1s) / **96.9 tok/s** (4s agg) *(was 40.6 / 91.2)*
- `reasoning`: **47.9 tok/s** (1s) / **107.0 tok/s** (4s agg) *(was 48.4 / 123.2)*

**What [`patches/0001-gb10-dflash2-perf.patch`](patches/0001-gb10-dflash2-perf.patch) landed (100% lossless target verify):**
- **Target `nc_lbf11_lmhead_reg_r8` & `nc_lbf11_gate_down_r8/r4` spill fixes (`nc_lbf11_sk.cu`, `nc_lbf11_gemv.cu`):** Replaced `xp[RB]` pointer arrays with base pointer + stride (**`0B` stack, `0B` spill** on `r8` `lm_head`, `r8` & `r4` `gate_down`; `r5` `lm_head` `80 → 72` regs), lifting **both** `DFlash2` and `MTP`.
- **In-memory `q4`/`q8` DFlash2 weights & 32K `qhead` (`nc_dflash2.cu`, `dflash2_weights.zig`, `dflash2_forward.zig`):** Cuts `block_ms` by **34%** (`11.58 → 7.60 ms`) and saves **0.50 GiB VRAM** (`58.98 GiB` total), boosting 4-stream code by **+47%** (`65.7 → 96.5 tok/s`).
- **GB10 cost curve, `.copy_first = true`, `.plain_guard = true`, `.limit_shared_drafts = true` (`dflash2.zig`):** Calibrates the planner for GB10's 273 GB/s unified memory, checks context copies before neural drafting, and lets plain rounds compete with drafted rounds when concurrency makes drafting too costly.

**What didn't help (tested and reverted):** Switching `nc_df2_q4_gemv` from coalesced 128B/warp `uint32_t` loads (`r0 += 8`)
to strided `uint4` loads (`r0 += 16`) regressed `block_ms` to `9.47 ms` (122-reg pressure) and `11.55 ms` (uncoalesced 512B/warp
+ `#pragma unroll 1`), so we kept the proven coalesced `r0 += 8` layout.

## What is pinned

| Component | Pin |
| --- | --- |
| Engine | `ashhart/TensorFold` `main@dcb3079` (`tensorfold-nemochonk`, `Zig 0.17.0`, `sm_121` fatbins) |
| Grammar lib | `libtfgrammar.so` from `v1.4.7` `tensorfold-1.4.7-linux-aarch64.tar.gz` (SHA-256 verified) |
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
| `TF_NEMOCHONK_GRAPHS` | `1` | CUDA Graph capture across verify widths `r=1..16` |
| `TF_NEMOCHONK_SHORTLIST` | `1` | 64K DFlash2 / 32K MTP UTF-8 shortlist (drafts only) |
| `TF_NEMOCHONK_MTP` | `1` | Built-in MTP when `DRAFTS=mtp` |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Minimum `MemAvailable` kept free |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `nemochonk-nano-95b` | OpenAI-compatible HTTP endpoint |

## Credits & Licenses

- `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`: Mistral 5 Ecosystem Open-Weight License.
- `TensorFold`: by ashhart (`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, and `LICENSES/` copied into `/opt/tensorfold/share/doc/tensorfold/`).
- `libtfgrammar.so`: prebuilt from the TensorFold release archive with `xgrammar` Apache-2.0 notices.
