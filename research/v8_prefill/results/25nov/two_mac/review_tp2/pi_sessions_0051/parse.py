import re, sys
L = open(sys.argv[1]).read().splitlines()
reqs = []; cur = None
for l in L:
    m = re.match(r'\[(\d\d:\d\d:\d\d)\] request: prompt (\d+) tok \| cache: (.*?), reused (\d+) \| prefilling (\d+)', l)
    if m:
        cur = dict(t=m[1], prompt=int(m[2]), cache=m[3][:12], reused=int(m[4]), pf=int(m[5])); reqs.append(cur); continue
    m = re.match(r'\[(\S+)\] prefill: (\d+) tok in ([\d.]+)s', l)
    if m and cur: cur['pf_s'] = float(m[3]); continue
    m = re.match(r'\[(\S+)\] tp2_pf: (\d+) tok \((.*?)\) in (\d+) ms', l)
    if m and cur: cur.setdefault('tp2pf', []).append((int(m[2]), int(m[4]), m[3])); continue
    if 'reasoning budget' in l and cur: cur['think_cap'] = True
    m = re.search(r'\| gen (\d+) in ([\d.]+)s \(([\d.]+) tok/s, ([\d.]+) tok/verify.*ms/cycle (\d+) \(draft ([\d.]+) verify ([\d.]+)', l)
    if m and cur: cur.update(gen=int(m[1]), gen_s=float(m[2]), tps=float(m[3]), tpv=float(m[4]), cyc=int(m[5]), draft=float(m[6]), ver=float(m[7]))
    m = re.search(r'tp2: (\d+) cycles .*?(\d+) fallback', l)
    if m and cur: cur['fb'] = int(m[2])
for r in reqs:
    print(f"{r['t']} ctx {r['prompt']:6d} {r['cache']:12s} pf {r['pf']:5d} in {r.get('pf_s',0):5.2f}s ({r['pf']/max(r.get('pf_s',1e-9),1e-9):6.0f}/s) | gen {r.get('gen',0):6d} in {r.get('gen_s',0):6.1f}s {r.get('tps',0):5.1f} tok/s tpv {r.get('tpv',0):.2f} cyc {r.get('cyc',0)} ver {r.get('ver',0)} {'THINKCAP' if r.get('think_cap') else ''} fb {r.get('fb','?')}")
def agg(rs, name):
    pf = sum(r['pf'] for r in rs); pfs = sum(r.get('pf_s',0) for r in rs)
    g = sum(r.get('gen',0) for r in rs); gs = sum(r.get('gen_s',0) for r in rs)
    print(f"{name}: {len(rs)} req, ctx {rs[0]['prompt']}->{rs[-1]['prompt']+rs[-1].get('gen',0)}, prefill {pf} tok in {pfs:.1f}s = {pf/pfs:.0f} tok/s, decode {g} tok in {gs:.1f}s = {g/gs:.1f} tok/s, busy {pfs+gs:.0f}s (decode {gs/(pfs+gs)*100:.0f}%)")
    small = [r for r in rs if r['pf'] <= 100]; big = [r for r in rs if r['pf'] > 100]
    for nm, s in (('feeds<=100', small), ('feeds>100', big)):
        if s:
            a = sum(r['pf'] for r in s); b = sum(r['pf_s'] for r in s)
            print(f"   {nm}: {len(s)} feeds, {a} tok in {b:.1f}s = {a/b:.0f} tok/s, mean {b/len(s)*1000:.0f} ms")
import itertools
# sessions split on system-snapshot restore / cold
sess = []; 
for r in reqs:
    if r['cache'].startswith(('cold','restore')) and r['prompt'] > 1000: sess.append([r])
    elif sess and r['prompt'] > 1000: sess[-1].append(r)
for i, s in enumerate(sess): agg(s, f"session {i+1} ({s[0]['t']})")
