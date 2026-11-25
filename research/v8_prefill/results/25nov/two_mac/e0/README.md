# e0: dual-branch tree on two Macs, offline (25 Nov 2026)

Question: Mac A verifies the served tree8. Mac B verifies a second 8-row tree at the same time. Acceptance walks
the union. How many more tokens per verify does the union accept than tree A alone?

Offline on CPU. No model, no server, no ANE or GPU.

    PY=/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/.venv/bin/python
    $PY e0_dual_tree.py research/v8_prefill/results/25nov/two_mac/e0

Files: `e0_dual_tree.py` (script), `e0_out.txt` (printed output), `e0_out.json` (all numbers, also per rung and
the lookup split).

## Method

- Data: `treelog_s21` (1,887 sampled cycles, realistic 2K / 8K / 32K) and `treelog_lgo21` (2,642 sampled cycles).
  Greedy cycles have no target distributions and are skipped, as in the 22 Nov probe.
- Loaders and scoring are reused from `serve_t/probe_tree_ceiling.py`. The tree build is `tree_verify.build_tree`.
- Tree A is the logged served tree. Tree B has at most 8 rows including the anchor. It must contain every ancestor
  of its nodes. Ancestors shared with A are duplicated in B. The union counts unique token paths.
- Score: expected tok/verify = 1 + sum over union nodes of the target probability of the node's path.
- LB (the A3 convention): only A's rows have logged target distributions. So a B node is known only if its parent
  is an A row. Nodes under a B-only node count 0. This is a lower bound.
- HY (unbiased, extra): known nodes are exact as in LB. Every other node scores 1 if the realized output after the
  anchor starts with its path, else 0. The served walk is lossless, so the realized text is a sample of the target
  law, and the indicator has the path probability as its mean. HY uses only cycles with 7 known continuation tokens
  (1,841 of 1,887 and 2,578 of 2,642). Served is re-measured on the same cycles. 95% CIs are a request-level
  bootstrap.
- Tree B variants:
  - a: realistic greedy. Drafter information only. Candidates are the served best-first expansion (topc 4, tau 1.5)
    continued to 63 nodes, in pop order. Each node is added with its missing ancestors if B still fits in 8 rows.
  - a2: realistic best. The 8-row subtree of the same pool with the largest sum of drafter path probabilities on
    nodes not in A (exact tree knapsack).
  - b_d / b_t: oracle with hindsight, A3 semantics. New nodes are children of A rows, taken from the drafter's 16
    candidates of that depth (b_d) or from the target's top 20 (b_t). Ancestors are duplicated. All its nodes are
    known, so LB equals HY.
  - c: "deeper continuation" is not possible. The logs hold 7 drafter depths. Also, a depth-8 node needs the anchor
    plus 7 ancestors, which already fills 8 rows. As a substitute, c is the drafter's argmax chain to depth 7. When A
    is already that chain (27.7% of cycles), c falls back to a.
  - d: the prompt-lookup chain when one exists, else a. Only `treelog_lgo21` has lookup fields (`LOOKUP_OBSERVE`).
    `treelog_s21` has none, so d is skipped there. d2 (use a when the lookup chain lies inside A) equals d to within
    0.0002 tok, so it is not shown.

## Checks

- Served LB: 4.0832 (s21) and 4.0750 (lgo21). This reproduces the probe's 4.083 / 4.075. Per rung: 4.1102 / 4.1901 /
  3.9513, the same as 21 Nov forkrank.
- The A3 single-tree oracle-d reproduces 4.4353 / 4.4896.
- The rebuilt best-first tree equals the logged tree in every cycle (0 mismatches).
- `tree_verify.walk_sampled` Monte Carlo (200 walks on every 8th cycle) against the formula. Tree A: diff -0.0051
  (SE 0.0050) and +0.0022 (SE 0.0037). Union a under LB (unknown rows stop the walk): +0.0045 (SE 0.0054) and +0.0005
  (SE 0.0039).
- Realized accepted length from the continuation equals the logged length, except 2 + 1 cycles. In those, an
  accepted stop token ended the walk.

## Results: expected tok/verify

Gain is relative to served. LB is the lower bound. HY is the unbiased estimate.

| set : rung | cycles | served | a LB | a HY | a2 LB | a2 HY | b_d | b_t | c LB | c HY | d LB | d HY |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s21 all | 1887 | 4.0832 | +4.11% | +6.12% | +3.81% | +7.20% | +11.50% | +14.04% | +2.31% | +4.57% | n/a | n/a |
| s21 2k | 663 | 4.1102 | +4.39% | +6.75% | +3.88% | +7.97% | +11.51% | +14.09% | +2.29% | +4.96% | n/a | n/a |
| s21 8k | 601 | 4.1901 | +3.55% | +5.46% | +3.52% | +6.65% | +10.61% | +12.94% | +2.09% | +4.18% | n/a | n/a |
| s21 32k | 623 | 3.9513 | +4.37% | +6.09% | +4.02% | +6.89% | +12.40% | +15.10% | +2.55% | +4.53% | n/a | n/a |
| lgo21 all | 2642 | 4.0750 | +4.01% | +5.95% | +3.93% | +6.81% | +12.44% | +15.69% | +1.94% | +3.73% | +6.65% | +18.29% |
| lgo21 code | 808 | 3.9814 | +4.22% | +5.80% | +4.21% | +6.68% | +14.48% | +18.88% | +1.81% | +3.31% | +12.44% | +42.47% |
| lgo21 agent | 568 | 4.8749 | +3.34% | +4.83% | +3.28% | +5.98% | +9.11% | +10.99% | +1.88% | +3.42% | +4.32% | +10.58% |
| lgo21 2k | 402 | 3.7751 | +4.48% | +7.30% | +4.31% | +8.58% | +13.02% | +16.02% | +2.30% | +4.82% | +4.29% | +6.90% |
| lgo21 8k | 429 | 3.8080 | +4.01% | +6.41% | +3.84% | +7.02% | +12.97% | +16.43% | +1.92% | +3.95% | +3.90% | +6.29% |
| lgo21 32k | 435 | 3.7449 | +4.29% | +6.43% | +4.20% | +6.62% | +13.02% | +16.33% | +1.95% | +3.86% | +4.13% | +6.28% |

In tokens (all cycles): a gives +0.168 LB / +0.251 HY (s21) and +0.163 / +0.243 (lgo21). b_d gives +0.470 / +0.507.
d gives +0.271 LB / +0.747 HY on lgo21. HY 95% CI for a: [5.43, 6.84]% (s21) and [5.20, 6.80]% (lgo21).

Union shape (all cycles; A alone has 8 unique nodes; dup rows include the anchor):

| set | variant | unique nodes | new nodes | dup rows in B | B adds a node | B adds target mass (LB) | realized walk longer |
|---|---|---|---|---|---|---|---|
| s21 | a | 11.562 | 3.562 | 4.438 | 1.000 | 0.703 | 0.169 |
| s21 | a2 | 12.733 | 4.733 | 3.267 | 1.000 | 0.679 | 0.155 |
| s21 | b_d | 10.945 | 2.945 | 3.484 | 0.856 | 0.856 | 0.480 |
| s21 | c | 11.577 | 3.577 | 4.423 | 1.000 | 0.504 | 0.099 |
| lgo21 | a | 11.424 | 3.424 | 4.576 | 1.000 | 0.597 | 0.158 |
| lgo21 | a2 | 12.588 | 4.588 | 3.412 | 1.000 | 0.591 | 0.154 |
| lgo21 | b_d | 10.587 | 2.587 | 3.377 | 0.814 | 0.814 | 0.500 |
| lgo21 | d | 11.444 | 3.444 | 4.556 | 0.934 | 0.697 | 0.266 |

Lookup split (lgo21). A lookup proposal exists in 24.3% of cycles (642).

| cycles | served | a LB | a HY | d LB | d HY | d HY 95% CI |
|---|---|---|---|---|---|---|
| lookup (642) | 5.3311 | +2.36% | +3.17% | +10.68% | +42.04% | [26.54, 56.20]% |
| no lookup (2000) | 3.6718 | +4.77% | +7.24% | +4.77% | +7.24% | (d = a) |

## Reading

- A realistic tree B adds about 4% (LB) to 6-7% (HY) tok/verify at every rung. a2 has the best HY (+7.2% / +6.8%).
- B spends 3.3 to 4.6 of its 8 rows (anchor included) on duplicated ancestors. So it adds only 2.6 to 4.7 new
  nodes per cycle, not 7.
- With hindsight (b), the union reaches +11.5% / +12.4% (drafter candidates) and +14.0% / +15.7% (perfect proposer).
  The gap between a and b is the same selection gap that A3 found. Drafter scores alone do not close it.
- The drafter's argmax chain (c) is worse than a.
- The lookup chain as tree B is the largest realistic gain, but only where lookup fires. On lgo21 code it gives +42.5%
  HY. On math / chat it gives about the same as a.

## Caveats

- Tokens per verify only, not tok/s. When the walk ends in a B-only node, the next cycle needs that path's KV,
  DeltaNet pending tape, conv rows and drafter tap features on Mac A. That transfer, and the cost of Mac B running its
  own verify, are not modeled. Both Macs must hold the full model.
- LB undercounts every B node below a B-only node. HY share from such nodes: a 33%, a2 43 to 47%, c 49 to 50%, d 64%.
  HY is unbiased but noisy. There are 6 to 9 requests per rung, so the per-rung CIs are wide (see `e0_out.json`).
- HY drops cycles near a stream gap or the request end. A gap is a forced span (the next cycle's position jumps
  past the accepted tokens), at most once per request. Served is re-measured on the same cycles.
- b uses the A3 semantics (children of A rows only). It is a lower bound of the best hindsight B, not a true ceiling.
- The 22 Nov write-up calls `treelog_lgo21` a long Pi-like session. Its bench files (`21nov/bench/lgo_s_ca`,
  `lgo_s_rm`) show code / agent prompts and math / chat at 2K / 8K / 32K, T 1.0, thinking on, with `LOOKUP_OBSERVE`.
  The 21 Nov long Pi session found no gain from gated lookup. The d gain here comes mostly from the code set.
- Sampled T 1.0 only.
