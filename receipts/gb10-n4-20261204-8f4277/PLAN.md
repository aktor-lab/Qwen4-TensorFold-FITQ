# Internal run on DGX Spark #4

Equal collaborators Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Controlled A/B against e8d655b3858df49e6c7b95984b8ced2f38b207be with the internal run 6.00 bpw r4096 FITQ checkpoint, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), greedy generation, thinking and prompt cache disabled, and either plain decoding or the pinned local RadixArk DFlash2. The candidate calibrates FITQ narrow and wave split planning and keeps the Qwen4 top-8 router's logits in distributed shared memory. The two topology changes preserve integer FITQ accumulation and ascending-K BF16 MMA, respectively. Speed changes are unmeasured.

Run CPU and static checks on DGX Spark #1 cores 12–19. Require exact routed IDs and weight bytes against reference, plus exact generated integer IDs vs the parent in both modes. Keep c=8 aggregate throughput at least as high as the faster ABBA control and require a positive validated improvement. Stop throughput on parity failure. Use six matched batch samples per arm for each of c=1, c=4 and c=8, with exactly 8,192 input IDs and 128 generated IDs. Estimate 15–30 minutes for the cold bracket including eight model loads, plus build, host tests and parity.
