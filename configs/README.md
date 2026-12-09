# Per-Card TensorFold FITQ Configs

Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.

## Launch presets (`presets/`)

Read by [`../scripts/install.sh`](../scripts/install.sh), [`../tools/start.sh`](../tools/start.sh) and [`../tools/verify.sh`](../tools/verify.sh) through [`../tools/fitq_presets.py`](../tools/fitq_presets.py). A preset ships only for a card class with a real-hardware serving receipt in this repo, and its flags match the verified README "Quick start" launch.

- [`presets/rtx-pro-6000.toml`](presets/rtx-pro-6000.toml): RTX PRO 6000 Blackwell 96 GB (`sm_120`), 4.00 bpw + FITQ-6 DFlash2 drafter, `auto` (262,144) × 16 (4.19M simultaneous FP8 KV capacity, 12.3 GiB headroom). Default on 96 GB `sm_120` cards.
- [`presets/rtx-pro-6000-quality.toml`](presets/rtx-pro-6000-quality.toml): RTX PRO 6000 Blackwell 96 GB (`sm_120`), 6.00 bpw + FITQ-6 DFlash2 drafter, `auto` (262,144) × 14 (3.67M simultaneous FP8 KV capacity, 11.4 GiB headroom). Max-quality preset on 96 GB `sm_120`.
- [`presets/dgx-spark.toml`](presets/dgx-spark.toml): DGX Spark GB10 (`sm_121`), 4.00 bpw + FITQ-6 DFlash2 drafter, `auto` (262,144) × 16 (4.19M simultaneous FP8 KV capacity, ~18.8 GiB OS/PLE headroom). Default on GB10.
- [`presets/dgx-spark-quality.toml`](presets/dgx-spark-quality.toml): DGX Spark GB10 (`sm_121`), 6.00 bpw + FITQ-6 DFlash2 drafter, explicit 16,384 × 8 (matches existing verified 6.00 bpw GB10 receipt). Max-quality preset on GB10.
- [`presets/rtx-32gb.toml`](presets/rtx-32gb.toml): 32 GB Blackwell (`sm_120`, RTX 5090 / RTX PRO 4500), 4.00 bpw + FITQ-6 DFlash2 drafter, `auto` (up to 262,144) × 1 (`env = {}` for automatic `sms > 112` gating; desktop 32 GB `6.14 GiB` headroom, headless 32 GB can pass `-- --parallel 2` or explicit `-- --context ... --parallel 2`). Default on 32 GB `sm_120` cards.
- [`presets/rtx-32gb-quality.toml`](presets/rtx-32gb-quality.toml): 32 GB Blackwell (`sm_120`, RTX 5090 / RTX PRO 4500), 5.00 bpw + FITQ-6 DFlash2 drafter, `auto` (~208K desktop / 256K headless) × 1 (`env = {}`). Max-quality preset on 32 GB `sm_120`.
- [`presets/rtx-16gb.toml`](presets/rtx-16gb.toml): 16 GB Blackwell (`sm_120`, RTX 5060 Ti / RTX 5070 Ti), 3.00 bpw + FITQ-6 DFlash2 drafter, 128K (`131,072`) × 1 with Phase 1 Cold-Expert Offload (`TF_FITQ_EXPERT_OFFLOAD=1`, `TF_FITQ_EXPERT_LINES=160`, `TF_FITQ_EXPERT_PROFILE=configs/profiles/qwen4exp-40x256.prof`, `TF_FLASHNEXT_CHUNK=128`, `TF_FLASHNEXT_PLE_HOLD=mapped`). Default on 16 GB `sm_120` cards (**requires >= 32 GB system RAM**).
- [`presets/rtx-16gb-64k.toml`](presets/rtx-16gb-64k.toml): 16 GB Blackwell (`sm_120`), 3.00 bpw + FITQ-6 DFlash2 drafter, 64K (`65,536`) × 1 max-speed offload (`TF_FITQ_EXPERT_LINES=176`, `191.47 tok/s` code / `130.58 tok/s` prose, **requires >= 32 GB system RAM**).
- [`presets/rtx-16gb-256k.toml`](presets/rtx-16gb-256k.toml): 16 GB Blackwell (`sm_120`), 3.00 bpw + FITQ-6 DFlash2 drafter, 256K (`262,144`) × 1 max-context offload (`TF_FITQ_EXPERT_LINES=128`, `168.10 tok/s` code / `122.25 tok/s` prose, 256K NIAH PASS, **requires >= 32 GB system RAM**).
- [`presets/rtx-16gb-no-offload.toml`](presets/rtx-16gb-no-offload.toml): 16 GB Blackwell (`sm_120`), 3.00 bpw text-only all-on-card, explicit 16,384 × 1 guardrail, `TF_FLASHNEXT_CHUNK=128`, `serve_args = ["--no-drafts"]`. Safe on **16 GB system-RAM** hosts where Phase 1 offload's `~12.24 GiB` pinned host bank cannot fit.

Fields: `pack` and `drafter` name a pack from `packs.toml` (`drafter = "off"` for plain decode); `context` is either `"auto"` (omits `--context` so TensorFold's `cuda_auto_window.zig` auto-sizes up to `262,144` against remaining VRAM after `TENSORFOLD_MEMORY_RESERVE_GIB`, default `max(1 GiB, total/32)` discrete / `max(4 GiB, total/10)` unified GB10) or a positive integer passed to `--context` (e.g., `16384` on `rtx-16gb` to avoid `cuda_auto_window.zig`'s `512 MiB` margin collapsing `0.33 GiB` free to `1,024` tokens); `parallel` becomes `--parallel`; `env` is set in front of the command (caller-exported `TENSORFOLD_MEMORY_RESERVE_GIB` overrides any preset value); optional `serve_args` appends extra `tensorfold-native serve` flags (when `--no-drafts` is in `serve_args`, `tools/start.sh` omits `--drafter off` so the built-in MTP head is not loaded); `card_class` ties the preset to a class in `card-classes.toml`; and `evidence` names the receipts in `RESULTS.md`, `README.md`, and `receipts/` it rests on. On DFlash2 presets, `tools/start.sh` enables `TF_DFLASH2_SUFFIX=1` by default in both serving and `--bench` (exact `KL=0.0` hybrid suffix drafter; pass `TF_DFLASH2_SUFFIX=0` to disable for isolated ablations).

## Card classes (`card-classes.toml`)

Detection rules (compute capability and VRAM from `nvidia-smi`) and coverage. Covered: RTX PRO 6000 Blackwell 96 GB, DGX Spark GB10, 32 GB Blackwell (RTX 5090, RTX PRO 4500), and 16 GB Blackwell (RTX 5060 Ti, RTX 5070 Ti). Pending (no live 24 GB receipt or preset yet): 24 GB Blackwell cards.

## Pack download status (`packs.toml`)

Which Hugging Face repos can be downloaded today and which companion files each pack folder needs. Repo, size and SHA-256 come from [`../ENGINE_PIN.json`](../ENGINE_PIN.json). Today 6.00, 5.00, 4.00, 3.50 and 3.00 bpw and the FITQ-6 DFlash2 drafter are available.
