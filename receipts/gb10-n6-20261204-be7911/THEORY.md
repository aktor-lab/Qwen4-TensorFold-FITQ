# Expected throughput mechanism

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

The candidate fuses GDN normalization and convolution-window maintenance and admits the Qwen4 MoE shape to batched lanes, staged rollback and the TPR launch path. These changes can reduce individual kernel launches and GDN state traffic, with the largest benefit expected when multiple streams share work. The key-head scan uses a different reduction order and caused exact-ID drift in internal run. Measuring with that scan disabled preserves the recurrence used by the parent for the previous parity panel.

The existing internal run profile attributed 31–34% of GPU time on this Spark to FITQ decode GEMV and dequant. That component is outside the changes here. This study measures system throughput and cannot allocate savings to individual GDN kernels. The primary metrics are 8K native decode at c=1 and c=8 and 32K prefill throughput. The matched end-to-end rate includes prefill and any server queue/straggler time. The breakthrough threshold is a reproducible 5% uplift against the faster control.
