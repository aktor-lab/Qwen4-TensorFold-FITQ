# Per-Card TensorFold FITQ Configs

Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.

## Launch presets (`presets/`)

Read by [`../scripts/install.sh`](../scripts/install.sh), [`../tools/start.sh`](../tools/start.sh) and [`../tools/verify.sh`](../tools/verify.sh) through [`../tools/fitq_presets.py`](../tools/fitq_presets.py). A preset ships only for a card class with a real-hardware serving receipt in this repo, and its flags are exactly the matching README "Quick start" launch.

- [`presets/dgx-spark.toml`](presets/dgx-spark.toml): DGX Spark GB10 (`sm_121`), 4.00 bpw + FITQ-6 DFlash2 drafter, 132,096 × 1. Default on GB10.
- [`presets/dgx-spark-quality.toml`](presets/dgx-spark-quality.toml): DGX Spark GB10 (`sm_121`), 6.00 bpw + FITQ-6 DFlash2 drafter, 16,384 × 8. Max-quality preset on GB10.
- [`presets/rtx-pro-6000.toml`](presets/rtx-pro-6000.toml): RTX PRO 6000 Blackwell 96 GB (`sm_120`), 4.00 bpw + FITQ-6 DFlash2 drafter, 132,096 × 1. Default on 96 GB `sm_120` cards.

Fields: `pack` and `drafter` name a pack from `packs.toml` (`drafter = "off"` for plain decode), `context` and `parallel` become `--context` and `--parallel`, `env` is set in front of the command, `card_class` ties the preset to a class in `card-classes.toml`, and `evidence` names the receipts in `RESULTS.md` and `README.md` it rests on.

## Card classes (`card-classes.toml`)

Detection rules (compute capability and VRAM from `nvidia-smi`) and coverage. Covered: DGX Spark GB10 and RTX PRO 6000 Blackwell 96 GB. Pending (no preset yet): 32 GB, 24 GB and 16 GB cards.

## Pack download status (`packs.toml`)

Which Hugging Face repos can be downloaded today and which companion files each pack folder needs. Repo, size and SHA-256 come from [`../ENGINE_PIN.json`](../ENGINE_PIN.json). Today 6.00, 5.00 and 4.00 bpw and the FITQ-6 DFlash2 drafter are available; 3.50 bpw is not released.
