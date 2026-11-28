# TP2 animations: storyboard v2 (28 Nov 2026)

This version applies Neon's review of the first storyboard, after checking each fix against `tp2_worker.m`, `tp2_verify.py` and the 28 Nov logs (`tp2_bw_mem`, commit `f886673`).

The served build is r20c at `f89439b`. Every number shown on screen is measured. Rank 0 (m6) is blue and rank 1 (m6b) is orange.

## 1. Decode: one token cycle, about 70 ms (30 s)

Built as `decode_cycle.html`. It shows one T=8 chain throughout: 80 KB per exchange, verify about 58-62 ms, cycle 67-71 ms.

| Screen | Real time | On screen | Numbers |
|---|---|---|---|
| 0-3 s | 0 ms | Both Macs idle. The Pi chat bubble shows `def fib(n): if`. The anchor chip is the last accepted token. | cycle 67-71 ms at 2K |
| 3-7 s | 0 to 4.8 ms | forge sends only the anchor's token ID; one small pill crosses. Both GPUs run their half of the 5-layer drafter, with 10 small pulses. Caption: its input projection and K/V already ran behind the previous LM head. | body 4.72-4.87 ms · 198 GB/s |
| 7-10 s | 4.8 to 7.8 ms | Both ANEs run the shared draft LM head, half the vocabulary each. Behind it, both GPUs fill a faint "commit last cycle's state" bar. Top-16 pills swap, then 7 draft chips pop out beside the anchor (8 tokens). | head 3.00-3.02 ms live · commit wait 0.00 ms · draft 7.78-7.93 ms · 211 GB/s |
| 10-18 s | layer 1, about 0.87 ms | Slow motion of one layer, as five steps below. | see the steps |
| 18-22 s | to 63.6 ms | Layers 2-64 fast-forward. The layer counter spins and the cable streams dots. The tally reads "128 exchanges, 4.5 of 55.8 ms". | body 55.9 ms = mixers 20.8 + FFN 30.0 + exchanges 4.5 + CPU 0.4 · 225 GB/s (66% of 340) |
| 22-25 s | to about 66.6 ms | Both ANEs run the target LM head (rows 0-124,159 and 124,160-248,319). Both GPUs fill "next draft prep: projection + K/V". Top-K pills swap. | head 2.27 ms alone (280 GB/s) · full verify 59.8 ms at 8K |
| 25-28 s | about 67 ms | m6 checks the draft: 6 chips turn green, the 7th turns red, and the target adds a bonus chip. Seven tokens stream into the chat. Caption: the commit waits for the next draft. | example tokens · 5.24 accepted per verify weighted at 2K, 7.62 on code |
| 28-30 s | real time | The cycle loops at full speed, about 14 per second. End card. | 1.81-2.21x faster decode than one Mac, 2K-64K |

**The layer 1 steps (10-18 s):**
1. Both GPUs fill "mixer half". Meanwhile each CPU shows a faint "encoding FFN commands (slot 1)" bar.
2. **All-reduce 1:** a blue 80 KB pill goes right and an orange one left, at the same moment (about 20 us). The CPUs poll.
3. The CPUs flash "residual + RMS".
4. Both GPUs fill "FFN half". Orange runs about 5% longer (9,216 against 8,192 columns; 31.1 against 29.7 ms over 64 layers), and blue shows a hatched "waiting for rank 1". The CPUs show "encoding next mixer (slot 0)".
5. **All-reduce 2**, then the CPUs flash "residual + RMS" again.

**Bandwidth meter beside the clock:** drafter body 198 GB/s, draft head 211, mixers 281, decode FFN 218, verify body 225, LM head alone 280. All are out of 340.

## 2. Prefill: a 32K prompt on Forge C1 (30 s)

All comparison numbers use the same model and prompt: Forge C1, 32,138 tokens, from the 27 Nov reference run.

| Screen | On screen | Numbers |
|---|---|---|
| 0-4 s | A ribbon of 32,138 token IDs arrives at m6. A small pill marked "token IDs" crosses the cable. A crossed-out ghost pill reads "330 MB of embeddings: not sent", because each Mac looks up its own. | 32K × 5,120 × 2 B ≈ 330 MB |
| 4-8 s | The ribbon is cut into 4,096-token calls, each 8 groups of 512 tokens. Each Mac gets three lanes: GPU (mixers on 512-token tiles), ANE (FFN on 512-token calls, zero-copy), cable. | one 4,096-token call takes 3.34 s early, 4.20 s near 28K |
| 8-18 s | **The pipeline.** Blocks march through the lanes, four in flight. While the ANE runs the FFN of block *k*, the GPU runs the mixers of block *k+1*. The cable carries two pills per 512-token block, "2.62 MB" each (one per channel half); the CPU adds the first half while the second is in flight. The cable is busy between blocks, not pegged at 100%. | 5.24 MB per 512 tokens per exchange |
| 8-13 s | **Bottleneck, early context:** rank 1's ANE meter sits at 99%, because its FFN half is the larger one. Both GPUs show 76-80%. | 0-8K: 1,197-1,226 tok/s |
| 13-18 s | **Crossover past about 12K:** attention grows, rank 0's GPU meter climbs to 99.7%, and the ANEs drop to 75-80%. A small label: "bottleneck moves from ANE to GPU". | |
| 18-22 s | **Flashback, labelled "26 Nov, same 32K prompt, older weights":** the lanes run in lockstep with visible gaps ("409 tok/s"), then snap back to the overlapped pipeline ("1,112 tok/s"). | W10 409 against W23 1,112 tok/s, both on the 32,275-token sa prompt |
| 22-27 s | **Zoom out to two progress bars on the same C1 prompt.** Two Macs finish 32,138 tokens in 31.3 s (1,027 tok/s), while one Mac (513 tok/s, 62.7 s) is at the halfway mark. Footnote: 1,138 tok/s (28.2 s) with the desktop idle. | 2.00x official, 2.22x idle |
| 27-30 s | **Snapshot for the prompt cache:** each worker holds half of the 48 recurrent states (about 39 MiB each). The orange half crosses the cable to join the blue half on m6, and both go to forge through shared memory. End card. | snapshot 22-38 ms · 2.00-2.28x faster prefill, 8K-96K |

## 3. The 1.7x mystery (15 s)

| Screen | On screen | Numbers |
|---|---|---|
| 0-4 s | One worker process. Its ANE bar fills at normal length. | 570-628 us per ANE call |
| 4-8 s | An idle Thunderbolt socket icon drops into the same process box. No data moves, but the ANE bar stretches to 1.7x, and the GPU bar grows about 20%. | 1,000-1,062 us per ANE call |
| 8-12 s | The socket slides out into a separate "tp2_rdma_helper" box, connected only by shared-memory counters, and the bar snaps back. | 549-628 us; exchange 19-23 us per 80 KB |
| 12-15 s | Caption: "Keep the network out of the compute process." Footnote: RDMA against TCP, the data, QoS and spin settings were all ruled out, and the root cause is still unknown. | |
