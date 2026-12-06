# Internal run Cell 5b: FITQ 5.00 strict 234-stream DF2-vs-plain exact-ID panel (DGX Spark #6, GB10 sm_121)

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai), equal co-authors.

- Engine: TensorFold 0892d1ae (binary sha256 f6ebf6bb8981ac621fac8ec291e730ee0629c62eb59f88374a5b6305682fec82)
- Pack: FITQ 5.00 model.fitq sha256 33846eb957e7fec42d1242d90aa21d52ad71048823ff7cb5db580c3732b052b9 (44,169,242,560 B, read-only)
- Drafter: DFlash2 drafter.fitq sha256 47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2 (455,691,840 B)
- internal run harness, default env, `--context 16384 --parallel 8 --no-thinking --prompt-cache-gib 0`, GPU clock limit 2,200 MHz (`nvidia-smi -lgc 300,2200` via enabled unit `gpu-clock-2200.service`, the standing Spark setting; nothing was changed for this run), memguard 2.5/4s/1.0, 0 triggers.
- Arms A1 plain, B1 DF2, B2 DF2, A2 plain; 78 streams per arm (c=1 6, c=4 24, c=8 48), 400 greedy IDs each.
- Result: B1+B2+A2 vs A1: 234/234 streams exact (93,600 IDs), 0 mismatches, PARITY_PASS true.
- Median agg decode tok/s (A1/B1/B2/A2): c=1 51.64/71.77/71.12/51.17; c=4 86.79/92.18/92.07/85.87; c=8 100.64/101.28/101.20/100.09.
- Run script: cell5b.sh (the first launch of the script failed at 91.7 s on a SIGPIPE in an environment-capture line before any GPU work; fixed and rerun).

## Clock state

- `gpu-clock-2200.service` on DGX Spark #6 (enabled, active) runs `nvidia-smi -lgc 300,2200`: SM clock limited to 2,200 MHz (hardware max 3,003 MHz, application clock 2,418 MHz). This is the DGX Spark standing setting, not the driver default; the run did not touch clocks or power.
- Measured SM clock during the arms (`abba-*.clocks`, 2 s samples of arm A1: 2,177-2,190 MHz); `abba-*.gpu.start/stop` show 2,177-2,190 MHz at load. Power limit reports N/A on GB10. Clocks Event Reasons (recorded after the run): HW Slowdown and Applications Clocks Setting not active.
- `clock-state.txt` holds the unit definition and `nvidia-smi -q -d CLOCK,PERFORMANCE` queried on DGX Spark #6 after the run (the in-run `run-environment.txt` was captured before the server started, GPU idle at 305 MHz).

Local paths and host names were replaced with placeholders.
`abba.py` was sanitized after the run; sha256 of the original file: `7d3015cf4eae70e53c8ae0fc0811c761ac890cd416bec677b7983ed3b82867c4`.
`cell5b.sh` was sanitized after the run; sha256 of the original file: `040eda349a57064aa7d3f87393caef2dde7c7146e9080a4bec4374d86edda1c9`.
`gates.py` was sanitized after the run; sha256 of the original file: `197a8590ebc6440daeabf2407232be8fac277b7381f9b69b292a8b2e7edd34f0`.
`guarded.sh` was sanitized after the run; sha256 of the original file: `230533da05e6437f3b1cbe4f5ec95ad542aadbd6d347ae173e592bbc417da919`.
`prompts.py` was sanitized after the run; sha256 of the original file: `ba929a9c5fe5444a17ce7524d23ffb5ca2d7c925dd5c975516269420028b6154`.
