# Hardware and latency model

Equal collaborators Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

The queue card supplies approximate peak memory bandwidths in decimal GB/s, numerically equal to B/ns. The values are 242 for 48-SM GB10, 448 for 36-SM RTX 5060 Ti, 745 for 82-SM RTX PRO 4500, 1,792 for 170-SM RTX 5090 and 1,470 for 188-SM RTX PRO 6000. The narrow driver estimates elapsed time from the maximum of serialized tile work and the packed weight bandwidth floor, with a fixed merge penalty. The packed weight traffic in bytes is 128 times the number of 32-bit words in a 16-by-16 encoding tile for every 128-by-64 decode tile. This estimate omits cache reuse, actual fabric contention and metadata traffic. The unit test covers planned CTA counts for a 24-block by 256-K-tile case. Only GB10 has device verification in this dispatch.

The fused Qwen4 router replaces the global logits handoff with an eight-block cluster. Each block computes 32 experts for up to eight rows. Rank zero computes the extra shared gate, then selects the same top eight and performs the reference rounding. A cluster's shared-memory handoff eliminates the global intermediate but uses eight SMs per eight-row tile, so reduced SM spread is a potential regression to measure.
