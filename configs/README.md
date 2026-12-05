# Per-Card TensorFold FITQ Configs

Planned card tier profiles (populated after Qwen4 open-weights release, quantization verification, and hardware checks):

- `16gb.toml` — 16 GB consumer Blackwell (`>= 128K` context target)
- `24gb.toml` — 24 GB GPU (`>= 256K` context target)
- `32gb.toml` — 32 GB RTX 5090 / RTX PRO 4500 (`>= 512K` context target)
- `96gb.toml` — 96 GB RTX PRO 6000 (`<= 6.0 bpw` cap, `>= 512K` context target)
- `gb10-n1.toml` / `gb10-n2.toml` / `gb10-n4.toml` — DGX Spark `sm_121` Arm64 presets (`<= 4.0 bpw` target)
