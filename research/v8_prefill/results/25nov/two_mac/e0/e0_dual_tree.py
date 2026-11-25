"""25 Nov 2026, two-Mac e0 (offline, CPU only, no model, no server): expected tok/verify of a DUAL-BRANCH tree.
Mac A verifies the served 8-row tree (anchor + 7 drafter nodes, the logged rows). Mac B verifies, at the same time,
a second 8-row tree built from the same drafter output. Acceptance walks the union of both trees (unique token paths).
Constraint: a node can only be verified on a Mac that also verifies all its ancestors, so tree B is ancestor-closed
and duplicates the A ancestors it needs (they use B's rows). Each tree has at most 8 rows including the anchor.

Data: TREE_LOG + TREE_LOG_DIST sampled logs (per cycle: the 8 verified rows, the drafter's cand / unary / hp for all
7 depths, the target's sampling distribution of each verified row as top-20 ids / probs, the accepted path, next).
Loaders, tree build and scoring are those of serve_t/probe_tree_ceiling.py (A3) and tree_verify.build_tree.

Scoring (expected tok/verify = 1 + sum over union nodes of the target probability of the node's path; the served
walk_sampled reaches this, Section 3.4 of TREE_VERIFY.md):
  LB  the A3 convention: a node's target probability is known only when its parent is a row of tree A (only A's
      rows have logged distributions). A node of B whose parent is a B-only node counts 0 (lower bound).
  HY  unbiased hybrid: known nodes exact as in LB; every other node scores the indicator "the realized output
      continuation after the anchor starts with this node's path" (the served walk is lossless, so the realized
      text is a sample of the target's own sampling law; E[indicator] = path probability). Only cycles whose
      realized continuation is known for 7 tokens (no stream gap, not at the request end) enter HY.
Tree B variants:
  a   realistic greedy: drafter information only. Candidate nodes = the served best-first expansion (topc 4, tau 1.5)
      continued past the 7 served nodes, in pop order (non-increasing drafter path probability); each node is added
      with its missing ancestors if the 8-row budget allows.
  a2  realistic best: the rooted 8-row subtree of the same candidate pool that maximizes the sum of drafter path
      probabilities of the nodes not in A (exact tree knapsack). Drafter information only.
  b   oracle (hindsight, A3 semantics): the best B under LB, new nodes = children of A rows from the drafter's 16
      candidates of that depth (b_d) or from the target's top-20 (b_t); ancestors duplicated from A. All its nodes are
      known, so LB = HY for b.
  c   substitute for "deeper continuation": the drafter's argmax chain to depth 7 (the deepest 8 rows allow);
      when tree A is already that chain, B falls back to a. A true continuation past depth 7 is not possible
      (the logged drafter block has 7 depths, and root + 7 ancestors already fill 8 rows).
  d   (logs with LOOKUP_OBSERVE only) the prompt-lookup chain (7 drafts) when a lookup proposal exists, else a.
  d2  as d, but a when the lookup chain lies entirely inside tree A (it would add nothing).
Checks: served LB = probe A3 4.083 / 4.075; A3 oracle-d reproduced; the rebuilt first 7 pool nodes equal the logged
tree; tree_verify.walk_sampled Monte Carlo on tree A and on the LB union (unknown rows stop the walk) vs the formula.
    PY e0_dual_tree.py OUTDIR"""
import glob, json, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(REPO / "research/v8_prefill/serve_t")]
import probe_tree_ceiling as P  # noqa: E402  (adds the pipe paths; tdist, exp_tok, oracle, selector)
import tree_verify as TV  # noqa: E402

VOL = Path("/Volumes/SSD4TB/anemll-forge-research")
R21 = REPO / "research/v8_prefill/results/21nov/bench"
DATASETS = {"treelog_s21": ["tslog_s"], "treelog_lgo21": ["lgo_s_ca", "lgo_s_rm"]}
NPOOL = 63       # drafter candidate pool: best-first nodes besides the root (the first 7 are tree A)
ROWS = 8         # rows per Mac, anchor included
MC_EVERY, MC_DRAWS = 8, 200
BOOT = 2000


def ts(s):
    return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))


def file_labels(dr, labs):
    """file -> (set, rung, cat) from the bench windows (as serve_t/lookup_gate_sim.py)"""
    files = sorted(glob.glob(f"{dr}/tree_*.npz"), key=lambda f: int(Path(f).stem.split("_")[1]))
    stamp = {f: int(Path(f).stem.split("_")[1]) / 1e3 for f in files}
    out = {}
    for lab in labs:
        b = json.loads((R21 / f"{lab}.json").read_text())
        rows = [(rung, r) for rung, rs in b["rungs"].items() for r in rs]
        inwin = [f for f in files if ts(b["started"]) - 1 <= stamp[f] <= ts(b["ended"]) + 1]
        inwin = inwin[len(inwin) - len(rows):]
        assert len(inwin) == len(rows), (lab, len(inwin), len(rows))
        for f, (rung, r) in zip(inwin, rows):
            out[f] = (lab, rung, r["cat"])
    return files, out


def continuations(z):
    """realized continuation (up to 7 tokens) after each cycle's anchor; the stream is cut where the next cycle does
    not continue this one (p0 + k + 1, anchor = next): a forced span, not a target sample"""
    n = len(z["p0"])
    acc, nxt, link = [], [], []
    for i in range(n):
        pa = [int(x) for x in z["path"][i] if x >= 0]
        acc.append([int(z["tok"][i][r]) for r in pa[1:]]); nxt.append(int(z["nxt"][i]))
        link.append(i + 1 < n and int(z["p0"][i + 1]) == int(z["p0"][i]) + len(pa) and int(z["anchor"][i + 1]) == nxt[i])
    cont, tail = [None] * n, []
    for i in range(n - 1, -1, -1):
        tail = acc[i] + [nxt[i]] + (tail if link[i] else [])
        cont[i] = tail[:7]
    return cont


def keys_of(parent, tok):
    k = [()]
    for r in range(1, len(tok)):
        k.append(k[int(parent[r])] + (int(tok[r]),))
    return k


def closure(key):
    return [key[:m] for m in range(0, len(key) + 1)]


class Cycle:
    def __init__(self, z, i, cont, pcf, scf):
        self.parent, self.tok = z["parent"][i], z["tok"][i]
        self.D = [P.tdist(z["dist_ids"][i][r], z["dist_p"][i][r]) or None for r in range(8)]
        self.depth = np.zeros(8, np.int64)
        for r in range(1, 8):
            self.depth[r] = self.depth[self.parent[r]] + 1
        self.cand = z["cand"][i]
        self.kA = keys_of(self.parent, self.tok)
        self.setA = set(self.kA)
        self.rowA = {k: r for r, k in enumerate(self.kA)}
        self.ppA = {}
        for r, k in enumerate(self.kA):
            self.ppA[k] = 1.0 if r == 0 else self.ppA[self.kA[self.parent[r]]] * (
                self.D[self.parent[r]].get(int(self.tok[r]), 0.0) if self.D[self.parent[r]] is not None else 0.0)
        self.served = P.exp_tok(self.parent, self.tok, self.D)
        self.cont = tuple(cont)
        self.valid = len(cont) >= 7
        self.k_real = int((z["path"][i] >= 0).sum()) - 1
        # drafter pool: the served best-first expansion continued (first 7 nodes = tree A)
        par, tk, dp, pr, ctok, _ = TV.build_tree(int(z["anchor"][i]), self.cand, z["unary"][i],
                                                 z["hp"][i].astype(np.float32), pcf, scf, n=NPOOL)
        self.pool_par, self.pool_prob = par, pr
        self.pool_key = keys_of(par, tk)
        self.replica_ok = list(par[:8]) == list(self.parent) and list(tk[:8]) == list(self.tok)
        self.ctok = [int(t) for t in ctok]
        self.is_chain = all(self.parent[r] == r - 1 for r in range(1, 8)) and list(self.tok[1:]) == self.ctok

    # ---------------- tree B selections ----------------
    def b_greedy(self):
        B = {()}
        for j in range(1, len(self.pool_key)):
            k = self.pool_key[j]
            if k in self.setA or k in B:
                continue
            need = [c for c in closure(k) if c not in B]
            if len(B) + len(need) <= ROWS:
                B.update(need)
            if len(B) == ROWS:
                break
        return B

    def b_knapsack(self):
        M = len(self.pool_key)
        kids = [[] for _ in range(M)]
        for j in range(1, M):
            kids[int(self.pool_par[j])].append(j)
        val = [0.0 if self.pool_key[j] in self.setA else float(self.pool_prob[j]) for j in range(M)]
        best = [None] * M
        for j in range(M - 1, -1, -1):
            cur = {1: (val[j], (j,))}
            for c in kids[j]:
                cc = best[c]
                if max(v for v, _ in cc.values()) <= 0:
                    continue
                new = dict(cur)
                for s1, (v1, n1) in cur.items():
                    for s2, (v2, n2) in cc.items():
                        s = s1 + s2
                        if s <= ROWS and (s not in new or v1 + v2 > new[s][0] + 1e-15):
                            new[s] = (v1 + v2, n1 + n2)
                cur = new
            best[j] = cur
        v, nodes = max(best[0].values(), key=lambda t: (t[0], -len(t[1])))
        return {self.pool_key[j] for j in nodes}

    def b_oracle(self, any_tok):
        """best B under LB: a rooted subset S of A's rows (duplicated) + the best ROWS - |S| new children of S rows"""
        opts = {}
        for r in range(8):
            if self.depth[r] >= self.cand.shape[0] or self.D[r] is None:
                opts[r] = []
                continue
            have = {int(self.tok[c]) for c in range(1, 8) if self.parent[c] == r}
            src = self.D[r].keys() if any_tok else (int(c) for c in self.cand[self.depth[r]])
            o = []
            for c in set(src):
                q = self.D[r].get(int(c), 0.0)
                if c not in have and q > 0:
                    o.append((self.ppA[self.kA[r]] * q, self.kA[r] + (int(c),)))
            o.sort(key=lambda t: -t[0])
            opts[r] = o[:ROWS - 1]
        bestv, bestB = -1.0, {()}
        for mask in range(1 << 7):
            S = [0] + [r for r in range(1, 8) if mask >> (r - 1) & 1]
            Ss = set(S)
            if any(int(self.parent[r]) not in Ss for r in S[1:]):
                continue
            slots = ROWS - len(S)
            if slots <= 0:
                continue
            cands = sorted((t for r in S for t in opts[r]), key=lambda t: -t[0])[:slots]
            v = sum(t[0] for t in cands)
            if v > bestv + 1e-15:
                bestv, bestB = v, {self.kA[r] for r in S} | {k for _, k in cands}
        return bestB

    def b_chain(self):
        B = {tuple(self.ctok[:m]) for m in range(0, 8)}
        return (B, False) if not B <= self.setA else (self.b_greedy(), True)

    @staticmethod
    def b_lookup(lk):
        return {tuple(lk[:m]) for m in range(0, len(lk) + 1)}

    # ---------------- scoring ----------------
    def score(self, B):
        assert () in B and len(B) <= ROWS, len(B)
        assert all(k[:-1] in B for k in B if k), "tree B not ancestor-closed"
        new = B - self.setA
        lb = hy = 0.0
        unk = 0
        for k in new:
            pk = k[:-1]
            if pk in self.setA:
                r = self.rowA[pk]
                lb += self.ppA[pk] * (self.D[r].get(k[-1], 0.0) if self.D[r] is not None else 0.0)
            else:
                unk += 1
                if self.valid and self.cont[:len(k)] == k:
                    hy += 1.0
        U = self.setA | B
        real_u = max(len(k) for k in U if self.cont[:len(k)] == k) if self.valid else None
        real_a = max(len(k) for k in self.setA if self.cont[:len(k)] == k) if self.valid else None
        return dict(lb=self.served + lb, hy=self.served + lb + hy, hy_unk=hy, uniq=len(U), new=len(new), unk=unk,
                    dup=len(B) - len(new), adds=int(len(new) > 0), adds_lb=int(lb > 0),
                    real_gain=None if real_u is None else int(real_u > real_a))

    # ---------------- walk_sampled Monte Carlo ----------------
    def mc(self, B, rng, draws):
        U = sorted(self.setA | B, key=lambda k: (k not in self.setA, self.rowA.get(k, 0), len(k), k))
        row = {k: i for i, k in enumerate(U)}
        kids = {}
        for k in U[1:]:
            kids.setdefault(row[k[:-1]], {})[k[-1]] = row[k]
        dist = {}
        for k in U:
            r = self.rowA.get(k)
            if r is not None and self.D[r] is not None:
                ids = np.array(list(self.D[r].keys()), np.int64); p = np.array(list(self.D[r].values()), np.float64)
                dist[row[k]] = (ids, p / p.sum())
        stop = (np.array([-1], np.int64), np.array([1.0]))

        def row_dist(v, toks):
            return dist.get(v, stop)
        tot = 0
        for _ in range(draws):
            path, _, _ = TV.walk_sampled(row_dist, kids, rng, set(), lambda t: None)
            tot += len(path)
        # the formula with the same normalized distributions
        e = 0.0; pp = {(): 1.0}
        for k in U[1:]:
            d = dist.get(row[k[:-1]])
            q = 0.0 if d is None else float(d[1][d[0] == k[-1]].sum())
            pp[k] = pp[k[:-1]] * q; e += pp[k]
        return tot / draws, 1.0 + e


VARIANTS = ["a_greedy", "a2_knapsack", "b_oracle_d", "b_oracle_t", "c_chain", "d_lookup", "d2_lookup_or_a"]
LOOKUP_VARIANTS = ("d_lookup", "d2_lookup_or_a")


def run(dr, labs, pcf, scf, rng):
    files, lab = file_labels(dr, labs)
    rows, unm, mcA, mcU = [], 0, [], []
    a3 = dict(n=0, od=0.0, served=0.0)
    has_lk = False
    depths = set()
    for f in files:
        z = np.load(f)
        if "has_draft" not in z.files:
            continue
        has_lk = has_lk or "lk_len" in z.files
        depths.add(int(z["cand"].shape[1]))
        cont = continuations(z)
        for i in range(len(z["p0"])):
            if not z["has_draft"][i] or z["dist_p"][i][0].sum() <= 0:
                continue
            if f not in lab:
                unm += 1
                continue
            c = Cycle(z, i, cont[i], pcf, scf)
            a3["n"] += 1; a3["served"] += c.served
            a3["od"] += P.oracle(c.parent, c.tok, c.depth, c.D, c.cand, False)
            Bs = {"a_greedy": c.b_greedy(), "a2_knapsack": c.b_knapsack(),
                  "b_oracle_d": c.b_oracle(False), "b_oracle_t": c.b_oracle(True)}
            Bs["c_chain"], fb = c.b_chain()
            lk_on = None
            if "lk_len" in z.files:
                lk = [int(x) for x in z["lk_drafts"][i] if x >= 0]
                lk_on = int(z["lk_len"][i]) > 0 and len(lk) > 0
                Bs["d_lookup"] = c.b_lookup(lk) if lk_on else Bs["a_greedy"]
                # d2: the lookup chain only when it adds a node A lacks, else a
                Bs["d2_lookup_or_a"] = Bs["d_lookup"] if lk_on and not Bs["d_lookup"] <= c.setA else Bs["a_greedy"]
            rec = dict(file=Path(f).name, set=lab[f][0], rung=lab[f][1], cat=lab[f][2], served=c.served,
                       valid=c.valid, replica_ok=c.replica_ok, is_chain=c.is_chain, c_fallback=fb, lk_on=lk_on,
                       k_real=c.k_real, real_a_check=None if not c.valid else
                       max(len(k) for k in c.setA if c.cont[:len(k)] == k))
            for v, B in Bs.items():
                rec[v] = c.score(B)
            rows.append(rec)
            if len(rows) % MC_EVERY == 0:
                mcA.append(c.mc({()}, rng, MC_DRAWS))
                mcU.append(c.mc(Bs["a_greedy"], rng, MC_DRAWS))
    return rows, unm, a3, has_lk, np.array(mcA), np.array(mcU), sorted(depths)


def mc_stat(m):
    """walk_sampled Monte Carlo (MC_DRAWS walks per checked cycle) vs the formula on the same cycles"""
    d = m[:, 0] - m[:, 1]
    return dict(cycles=len(m), draws_per_cycle=MC_DRAWS, walk=round(float(m[:, 0].mean()), 4),
                formula=round(float(m[:, 1].mean()), 4), diff=round(float(d.mean()), 4),
                diff_se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 4))


def boot_ci(rows, v, key, rng):
    """request-level bootstrap of the relative gain sum(union) / sum(served) - 1 over HY-valid cycles"""
    by = {}
    for r in rows:
        if r["valid"]:
            s = by.setdefault(r["file"], [0.0, 0.0])
            s[0] += r["served"]; s[1] += r[v][key]
    a = np.array(list(by.values()))
    if len(a) < 2:
        return None
    g = []
    for _ in range(BOOT):
        j = rng.integers(0, len(a), len(a))
        g.append(a[j, 1].sum() / a[j, 0].sum() - 1)
    return [round(100 * float(np.percentile(g, 2.5)), 2), round(100 * float(np.percentile(g, 97.5)), 2)]


def summarize(rows, variants, rng):
    n = len(rows)
    srv = float(np.mean([r["served"] for r in rows]))
    val = [r for r in rows if r["valid"]]
    srv_v = float(np.mean([r["served"] for r in val])) if val else None
    out = dict(cycles=n, served=round(srv, 4), hy_cycles=len(val), served_on_hy_cycles=None if srv_v is None else round(srv_v, 4))
    for v in variants:
        if v not in rows[0]:
            continue
        lb = float(np.mean([r[v]["lb"] for r in rows]))
        hy = float(np.mean([r[v]["hy"] for r in val])) if val else None
        out[v] = dict(
            lb=round(lb, 4), lb_gain_pct=round(100 * (lb / srv - 1), 2), lb_gain_tok=round(lb - srv, 4),
            hy_gain_tok=None if hy is None else round(hy - srv_v, 4),
            hy=None if hy is None else round(hy, 4), hy_gain_pct=None if hy is None else round(100 * (hy / srv_v - 1), 2),
            hy_ci95_pct=boot_ci(rows, v, "hy", rng),
            hy_share_from_unknown_nodes=None if hy is None or hy == srv_v else
            round(float(np.mean([r[v]["hy_unk"] for r in val])) / (hy - srv_v), 3),
            uniq_nodes=round(float(np.mean([r[v]["uniq"] for r in rows])), 3),
            new_nodes=round(float(np.mean([r[v]["new"] for r in rows])), 3),
            dup_rows=round(float(np.mean([r[v]["dup"] for r in rows])), 3),
            unknown_nodes=round(float(np.mean([r[v]["unk"] for r in rows])), 3),
            share_adds_node=round(float(np.mean([r[v]["adds"] for r in rows])), 4),
            share_adds_lb_mass=round(float(np.mean([r[v]["adds_lb"] for r in rows])), 4),
            share_realized_longer=None if not val else round(float(np.mean([r[v]["real_gain"] for r in val])), 4))
    return out


def main():
    outdir = Path(sys.argv[1])
    pc, sc = P.selector()
    pcf, scf = (lambda t: pc[int(t)]), (lambda c: sc[np.asarray(c, np.int64)])
    rng = np.random.default_rng(2511)
    res = {}
    lines = []

    def say(s):
        print(s, flush=True); lines.append(s)
    for ds, labs in DATASETS.items():
        rows, unm, a3, has_lk, mcA, mcU, depths = run(str(VOL / ds), labs, pcf, scf, rng)
        variants = VARIANTS if has_lk else [v for v in VARIANTS if v not in LOOKUP_VARIANTS]
        R = dict(lookup_fields=has_lk, unmapped_sampled_cycles=unm,
                 checks=dict(
                     served_probe_formula=round(a3["served"] / a3["n"], 4),
                     a3_oracle_d=round(a3["od"] / a3["n"], 4),
                     replica_mismatch=int(sum(not r["replica_ok"] for r in rows)),
                     drafter_depths_logged=depths,
                     chain_shaped_share=round(float(np.mean([r["is_chain"] for r in rows])), 4),
                     c_fallback_share=round(float(np.mean([r["c_fallback"] for r in rows])), 4),
                     realized_accept_check_mismatch=int(sum(r["valid"] and r["real_a_check"] != r["k_real"] for r in rows)),
                     mc_tree_a=mc_stat(mcA), mc_union_a_greedy_lb=mc_stat(mcU)),
                 all=summarize(rows, variants, rng), by_rung={})
        if has_lk:
            for tag, sel in (("lookup_cycles", True), ("no_lookup_cycles", False)):
                sub = [r for r in rows if r["lk_on"] == sel]
                R[tag] = dict(share=round(len(sub) / len(rows), 4), **summarize(sub, ["a_greedy", *LOOKUP_VARIANTS], rng))
        for key in sorted({(r["set"], r["rung"]) for r in rows}):
            sub = [r for r in rows if (r["set"], r["rung"]) == key]
            R["by_rung"][f"{key[0]}:{key[1]}"] = summarize(sub, variants, rng)
        res[ds] = R
        say(f"== {ds}: {len(rows)} sampled cycles (unmapped {unm}); lookup fields {has_lk}")
        say(f"checks {json.dumps(R['checks'])}")
        for scope, S in [("all", R["all"])] + list(R["by_rung"].items()) + \
                ([("lookup_cycles", R["lookup_cycles"]), ("no_lookup_cycles", R["no_lookup_cycles"])] if has_lk else []):
            say(f"[{scope}] cycles {S['cycles']} served {S['served']} (HY cycles {S['hy_cycles']}, served there {S['served_on_hy_cycles']})")
            for v in variants:
                if v in S:
                    q = S[v]
                    say(f"   {v:14s} LB {q['lb']:.4f} ({q['lb_gain_pct']:+.2f}%, {q['lb_gain_tok']:+.3f} tok)  HY {q['hy']} ({q['hy_gain_pct']:+.2f}%, "
                        f"{q['hy_gain_tok']:+.3f} tok, CI {q['hy_ci95_pct']})"
                        f"  uniq {q['uniq_nodes']} new {q['new_nodes']} dup {q['dup_rows']} unk {q['unknown_nodes']}"
                        f"  adds {q['share_adds_node']:.3f} addsLB {q['share_adds_lb_mass']:.3f} realized+ {q['share_realized_longer']}")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "e0_out.json").write_text(json.dumps(res, indent=1))
    (outdir / "e0_out.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
