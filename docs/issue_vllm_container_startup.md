# Investigate: slow vLLM start in the Apptainer demo on Explorer H200 nodes

You are joining a CS6120 course project, an intelligent customer support assistant for banking, as a reviewer and
investigator. Your task is one problem: the demo's LLM server takes too long to start on a GPU node. Find out why,
check the lead below (try to disprove it, not just confirm it), and propose a fix. Report back to the user. Don't
commit or push.

## Background

- **Repository:** branch `integration`, HEAD `098550b`. The Explorer clone is at `~/cs6120/CS6120_Final_Project`.
  Read `README.md` for the project and `slurm/demo_apptainer.slurm` for the demo job.
- **The demo** runs two Docker images with Apptainer on one H200, on Northeastern's Explorer HPC cluster:
  - `vllm/vllm-openai:v0.19.1` serves Qwen 3.8 27B (`/scratch/zha.j/cs6120/models/Qwen3.8-27B`, BF16, 56 GB);
  - `ghcr.io/usp787/cs6120-assistant:latest` serves the app (UI and API on port 7860).
  - The images are at `/scratch/zha.j/cs6120/containers/{vllm.sif,app.sif}`. In `vllm.sif` the squashfs partition
    starts at byte 45056.
- **Why it matters:**
  - The course requires Docker and a working demo.
  - Research Computing's idle-GPU monitor warns after 15 minutes of GPU idle time and may cancel the job. On
    2026-12-04 it emailed the user about job 12409685's start-up.
  - The aim is a GPU idle time under about 10 minutes from job start to "vLLM ready".
- **What's already fixed:** commits `51c56bd` and `098550b` unpack `vllm.sif` to the GPU node's local `/tmp` at job
  start (about 14–30 s) and run vLLM from that folder. Python imports through squashfuse from the `.sif` were slow,
  and an unpacked copy on `/scratch` couldn't be built in time.

## The symptom

Demo test job 12416305 (node d4054, 2026-12-04, US Eastern) passed, but took 962 s from launching vLLM to "ready":

| Time | Event |
|---|---|
| 22:41:13 | Job starts |
| 22:41:27 | Image unpacked to local disk (14 s); `apptainer exec --nv ... vllm serve` launched |
| **22:49:26** | **First vLLM log line (banner): about 8 minutes with no output** |
| 22:49:43 → 22:51:06 | API server set up → EngineCore process initialised (83 s; it's a new process, so it imports again) |
| 22:51:28 → 22:52:24 | Attention backend chosen; FlashInfer GDN kernel is JIT-compiled (56 s) |
| 22:52:27 → 22:53:32 | Weights loaded (65 s, read ahead into page cache) |
| 22:56:11 → 22:56:43 | torch.compile: new cache hash `78ce64900f`, so it compiled (graph 28.8 s, 190 s in total); AOT result saved |
| 22:57:09 | Engine init done (216 s) |
| ~22:57:49 | vLLM ready (962 s after launch); app ready 35 s later; `DEMO_TEST passed` 22:58:18 |

For comparison:

- **Job 12412427** ran vLLM from the `.sif` copied to local disk. It took about 10 minutes from launch to the first
  log line, and was ready 1,418 s after launch.
- **The same vLLM 0.19.1 from a venv, with no container** (`slurm/serve_qwen.slurm`, venv
  `/scratch/zha.j/gemma4/venvs/vllm_host`):
  - job 12409289: first log line 48 s after job start, ready after 185 s;
  - job 12414213: first log line 3 min after job start, ready after 425 s.

## Measurements so far

| Test | Where | Result |
|---|---|---|
| CPU job 12413732 | d0100 | Import `vllm.entrypoints.openai.api_server` from the `.sif` on /scratch: 461 s cold, 79 s warm. `OMP_NUM_THREADS` and a bytecode cache made no difference. In the `-X importtime` profile, `transformers.utils.import_utils` alone took 36.7 s |
| CPU job 12414196 | c0592 | `apptainer build --sandbox` to local disk took 2,035 s. Import from that sandbox: 56 s cold, 20 s warm |
| CPU job 12416052 | d0027 | `dd` of the squashfs partition 17 s; `unsquashfs -p 16` 13 s (22 GB); import 41.7 s cold |
| In-job diagnostic | d4054, inside job 12416305 via `srun --overlap`, after vLLM's own start | torch + CUDA import 9 s; vLLM import 77 s without `--nv`, 60 s with it. Caveats: page cache already warm; environment of an ssh shell, not the batch job's `bash -l`; ran while vLLM was compiling. Steps 4–5 of that script are invalid (the sandbox was deleted when the job ended) |

/scratch is VAST over NFS. On the evening of 2026-12-04, creating a 4 KB file there took 80–110 ms, from the login
node and from compute nodes alike, while sequential writes ran at 170–280 MB/s. vLLM's caches are on /scratch
(`VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR` and `XDG_CACHE_HOME` under `/scratch/zha.j/cs6120/cache/vllm_container/`).

## Main lead: the container's Python imports vLLM from the user's home directory

Found while writing this brief. It is not yet tested on a GPU node.

- **The mechanism:**
  - `apptainer exec` mounts `$HOME` (`/home/zha.j`, also NFS) by default.
  - The vLLM image's Python 3.12 has user site-packages enabled.
  - So `~/.local/lib/python3.12/site-packages` comes before the image's own packages on `sys.path`.
- **What that folder holds:** a full vLLM stack installed on 2026-04-24, 234 entries, including `vllm-0.19.1`,
  `torch-2.10.0`, `transformers-5.6.2`, `triton-3.6.0`, `flashinfer_python-0.6.6` and `numpy-2.2.6`.
- **The check:** inside `vllm.sif`, `importlib.util.find_spec` resolves vllm, torch, transformers, triton,
  flashinfer and numpy all to `~/.local/...`.
- **The app image is not affected:** it uses Python 3.13 and `~/.local/lib/python3.13` doesn't exist.

**If this holds:**

- **The 8 minutes:** cold imports read from /home over NFS, not from the local copy. That would explain why unpacking
  the image locally didn't remove the delay on the GPU node.
- **The demo isn't testing the image:** the "container" vLLM is the home-directory install, so the Docker demo on
  Explorer doesn't exercise the image's own software.
- **The earlier CPU timings** may mix reads from /home and from the image. Interpret them with care.

**Untested fix:** add `PYTHONNOUSERSITE=1` to the vLLM `apptainer exec --env`, or use `--no-home` / `--containall`.

**Risk to check first:** the image may not run on Explorer without the home-directory packages. The image is built
for CUDA 12.9.1 (`NVIDIA_REQUIRE_CUDA` says `cuda>=12.9`, and `VLLM_ENABLE_CUDA_COMPATIBILITY=0`). Explorer's driver
is 570.86.15 (CUDA 12.8); the README notes that it can't run CUDA 13 builds. The home-directory torch is
`2.10.0+cu128`, so it may be what makes the image work at all. Find out which torch and CUDA the image itself ships,
and whether it runs on this driver. If it doesn't, compare the options: a different image tag, CUDA compatibility
libraries, or something else.

## Other differences between the venv and container launches

Compare `slurm/serve_qwen.slurm` (venv) with `slurm/demo_apptainer.slurm`. Only the venv launch sets these:

- `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to `$SLURM_CPUS_PER_TASK`, with the comment "unset, startup can stall";
- `PYTHONUNBUFFERED=1`, `DO_NOT_TRACK=1`, `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`;
- `HF_HOME`, `TRANSFORMERS_OFFLINE=1`, `FLASHINFER_WORKSPACE_BASE` and `no_proxy`.

GPU memory utilisation is 0.90 in the venv launch and 0.80 in the container. The batch script starts with
`#!/bin/bash -l`, and the host environment is forwarded into the container: for example, `HF_HOME` from
`~/.bashrc`.

## Questions to answer

1. **Is the user-site import the cause of the 8 minutes before vLLM's first log line?** Start with CPU jobs, which
   cost no GPU time:
   - On a node that hasn't read these files recently, run the container's vLLM import with and without
     `PYTHONNOUSERSITE=1`.
   - Print module origins.
   - Count file opens by path prefix (`/home`, `/tmp`, `/scratch`), for example with
     `strace -f -c -e trace=openat,stat`.
   - Also time `vllm serve --help` and the CLI start-up path, not only `import api_server`.
2. **Does the image's own vLLM stack import and run on driver 570?** Which torch and CUDA build does it contain?
3. **What else costs time after the first log line?**
   - the EngineCore re-import (83 s);
   - the FlashInfer GDN JIT (56 s; where is its cache?);
   - torch.compile (190 s on a cache miss; does the next run load from the cache?);
   - caches on slow /scratch (would node-local caches, seeded from /scratch, help?).
4. **Review commits `51c56bd` and `098550b`** (the local unpack in `slurm/demo_apptainer.slurm`) for bugs:
   - the `set -euo pipefail` interplay, the fallback path and the disk-space check;
   - the `unsquashfs -r` pattern that leaves out `dev/`;
   - the clean-up of read-only folders.

## How to work

- **Access:** `ssh -o BatchMode=yes explorer '<cmd>'` works without a prompt. Explorer's clock is US Eastern.
  - Compute nodes refuse direct ssh. Use `srun --jobid=<id> --overlap ...` to inspect a running job's node.
  - Inside `ssh ... 'bash -s' <<EOF` scripts, give `srun` `</dev/null`.
- **CPU work:** run it as jobs on partition `short` (account default), not on the login node or GPU nodes.
- **GPU jobs:**
  - **Ask the user before each one.** The demo test is
    `DEMO_TEST=1 sbatch --partition=gpu --time=01:00:00 slurm/demo_apptainer.slurm` from the repo root.
  - H200 nodes often run out of memory before GPUs, so a 128 GB request may queue.
  - Never generate fake GPU load to avoid the idle monitor.
- **Leave other files alone:** don't change or delete `~/.local`, other files in `/home/zha.j`, or anything on
  `/scratch/zha.j` outside `/scratch/zha.j/cs6120/`. Ask first: `~/.local` may serve another project.
- **Write scratch files** under `/scratch/zha.j/cs6120/sif_test/`, but avoid creating many small files on /scratch.
- **Never print the API key** in `/scratch/zha.j/cs6120/.qwen_api_key`.
- **Keep the repo as is:** stay on `integration`, and don't commit or push. Slurm scripts must keep LF line endings
  (`.gitattributes` enforces it).

## Evidence to read

- **vLLM logs:** `/scratch/zha.j/cs6120/run/`
  - `vllm_container_12416305.log` and `demo_app_12416305.log`: this run;
  - `vllm_container_12412427.log`: the earlier run from the `.sif`;
  - `vllm_12409289.log` and `vllm_12414213.log`: the venv runs.
- **Job logs:** `~/cs6120/CS6120_Final_Project/logs/`
  - `demo_12416305.out` and `demo_12412427.out`;
  - `qwen_run_h200_12409289.out` and `qwen_run_h200_12414213.out`.
- **Test scripts and results:** `/scratch/zha.j/cs6120/sif_test/`
  - `run.sh` → `out_12413732.txt` and `importtime.txt`;
  - `sandbox.sh` → `sb_12414196.txt`;
  - `localsb.sh` → `localsb_12416052.txt`;
  - `gpu_import.sh` → `gpu_import_12416305.txt`.
- **Caches:** `/scratch/zha.j/cs6120/cache/vllm_container/`.

## What to deliver

A short report for the user covering:

- each hypothesis: confirmed, refuted or open, with the commands you ran and their key output;
- a proposed patch, as a diff, to `slurm/demo_apptainer.slurm` and any other file;
- the expected start-up timeline with the patch;
- open risks, especially whether the image's own CUDA stack works on driver 570;
- any bugs found in the review.

Mark clearly what you measured and what you infer.
