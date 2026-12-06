# Internal run Cell 5a: FITQ 4.00 full strict panel, TensorFold 0892d1ae, GB10 (DGX Spark #2)

Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).

- Engine: TensorFold 0892d1ae (sm_121 binary sha256 f6ebf6bb8981ac621fac8ec291e730ee0629c62eb59f88374a5b6305682fec82), default env (no TF_FLASHNEXT_QSA_TC).
- Pack: public FITQ 4.00 model.fitq 4067a980... (40,005,459,712 B, no fitq_stats.json). Drafter: DFlash2 FITQ-6.00 47406efe... (455,691,840 B).
- Launch: --context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0, memguard 2.5/4s/1.0 (0 triggers on all 4 arms).
- Protocol: Internal run harness, 8,192 input IDs, 400 output IDs, greedy, arms A1 plain / B1 DF2 / B2 DF2 / A2 plain, 78 streams per arm (c=1 6, c=4 24, c=8 48).
- Result: B1+B2+A2 vs A1 exact-ID streams 234/234 equal (93,600 IDs), 0 mismatches, 0 splits. PARITY_PASS true.
- Clocks: NOT stock-unlocked. DGX Spark #2 runs with a systemd-applied GPU clock limit `nvidia-smi -lgc 0,2200` (gpu-clock-cap.service and spark-gpu-clock-limit.service, active since boot 2026-11-16; internal run clock audit). Measured SM clock during all four arms: 2190 MHz (777 samples) and 2184 MHz (40 samples), n=817 at 2 s, i.e. at the 2,200 MHz cap. The run changed no clock or power setting. Full evidence: `clock-state.txt`.

Local paths and host names were replaced with placeholders.
`harness/abba.py` was sanitized after the run; sha256 of the original file: `edd6d5ec98a58e1441f64c097fe1e0a213ab7dc8f176660efee8bec459b589c1`.
`harness/gates.py` was sanitized after the run; sha256 of the original file: `855ba349fa83506277d87b99e2e66e20fcd59ee85e64eb37cb7471b3764bf6b3`.
`harness/guarded.sh` was sanitized after the run; sha256 of the original file: `230533da05e6437f3b1cbe4f5ec95ad542aadbd6d347ae173e592bbc417da919`.
`harness/prompts.py` was sanitized after the run; sha256 of the original file: `ba929a9c5fe5444a17ce7524d23ffb5ca2d7c925dd5c975516269420028b6154`.
`harness/run.sh` was sanitized after the run; sha256 of the original file: `cfebc2795d8ef1bc566de2cefd0538225d15dad1d4790a18172bddcef26ad0fb`.
