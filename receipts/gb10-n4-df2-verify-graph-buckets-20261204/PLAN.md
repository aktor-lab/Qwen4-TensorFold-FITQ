# Internal run on DGX Spark #4

Controlled A/B of the internal run parent e8d655b3858df49e6c7b95984b8ced2f38b207be and the isolated TP1 DFlash2 verify graph bucket candidate. Run the existing six-prompt, 128-token integer-ID panel and a separate cold ABBA for plain and DFlash2 at c=1, 4 and 8 with exact 8,192-ID prompts and prompt caching disabled. Preserve all IDs, protect c=1 and c=4 within 2%, and require at least 5% c=8 DFlash2 improvement or a new qualified card champion for KEEP. Stop before ABBA on parity failure.

DGX Spark #1 cores 12–19 build the Zig host executable against pinned sm_121 CUDA images and run CPU tests. DGX Spark #4 lease 4 runs all GPU work under 2.5/4s/1.0 memguard. Model is the existing Qwen4-35B-A3B 6.00-bpw r4096 FITQ pack and local RadixArk DFlash2. Estimate 10–15 minutes for build, parity and the graph trace, then 35–45 minutes for eight cold ABBA arms with six samples per cell.
