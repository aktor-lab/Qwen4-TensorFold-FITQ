# Verify replay hypothesis

Internal run measured 178,512 direct CUDA kernel API calls and 24.06% graph-attributed kernel time in 5.243 s of steady c=8 DFlash2 on Spark 2, compared with 99.36% graph-attributed time for plain decode. Eight-lane verify had 16–27 real rows. Its SharedKey includes each lane's real row count without staging, allowing previously unseen splits to run eagerly and causing updates for moving state and output addresses.

Reuse the existing staged attention/GDN/PLE descriptors on TP1 and make the launch rows a small set of buckets. The kernels mask synthetic rows before touching sequence caches or recurrent state. Only real rows are scattered into per-lane logits and counted by the drafter. Uninstrumented ABBA tests whether saved launches outweigh padding and the existing model's weight traffic. Capture, update, replay and eager counts, plus Nsight graph-node kernel attribution, can falsify the launch-elimination hypothesis independently of speed.
