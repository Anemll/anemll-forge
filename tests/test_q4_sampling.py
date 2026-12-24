"""Distribution of the Qwen4 server's token sampling: the block between Q4_SAMPLE_BEGIN and Q4_SAMPLE_END of
q4_dense_kernels.metal, compiled for the CPU. Needs a C++17 compiler; no model or GPU."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

M6 = Path(__file__).resolve().parents[1] / "research/qwen4/m6_ane"

PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <sys/types.h>
using std::exp; using std::log;
#define Q4_CAND_PTR const Q4Cand *
'''

MAIN = r'''
// temperature -> top_k -> top_p, computed independently of the kernel
static std::vector<double> exact(const std::vector<Q4Cand> &c, double T, double p, unsigned K) {
    std::vector<std::pair<double, uint>> v;
    for (auto &x : c) v.push_back({x.v, x.id});
    std::sort(v.rbegin(), v.rend());
    if (K && v.size() > K) v.resize(K);
    double z = 0; for (auto &x : v) z += std::exp((x.first - v[0].first) / T);
    std::vector<double> pr(c.size(), 0); double cum = 0;
    for (auto &x : v) { double q = std::exp((x.first - v[0].first) / T) / z; pr[x.second] = q; cum += q; if (cum >= p) break; }
    for (auto &q : pr) q /= cum;
    return pr;
}
int main() {
    std::mt19937 rng(7); std::normal_distribution<float> nd(0, 1);
    const uint N = 1024; std::vector<Q4Cand> c(N);
    for (uint i = 0; i < N; ++i) c[i] = {nd(rng), i};
    for (uint i = 0; i < 40; ++i) c[i * 25].v = 6.0f - 0.12f * i + 0.05f * nd(rng);
    std::shuffle(c.begin(), c.end(), rng);
    int fails = 0;
    for (double T : {1.0, 0.6}) {   // chi-square against the exact distribution, p > 0.001
        const Q4Sample s{float(1 / T), 0.95f, 20u, 1234u, 99u, 0u, N};
        const auto pr = exact(c, T, 0.95, 20);
        const int D = 200000; std::vector<long> n(N, 0);
        for (int d = 0; d < D; ++d) n[q4_sample_pick(c.data(), s, (uint)d)]++;
        double chi = 0; int df = -1; long outside = 0;
        for (uint i = 0; i < N; ++i) {
            if (pr[i] == 0) { outside += n[i]; continue; }
            const double e = pr[i] * D; chi += (n[i] - e) * (n[i] - e) / e; ++df;
        }
        const double z = (std::pow(chi / df, 1.0 / 3) - (1 - 2.0 / (9 * df))) / std::sqrt(2.0 / (9 * df));   // Wilson-Hilferty
        const bool ok = z < 3.09 && outside == 0;
        printf("T=%.1f survivors=%d chi2=%.1f df=%d z=%.2f outside=%ld %s\n", T, df + 1, chi, df, z, outside, ok ? "PASS" : "FAIL");
        fails += !ok;
    }
    uint best = 0; for (uint i = 1; i < N; ++i) if (c[i].v > c[best].v) best = i;
    long miss = 0;
    const Q4Sample cold{1e4f, 0.95f, 20u, 5u, 0u, 0u, N};
    for (uint d = 0; d < 20000; ++d) miss += q4_sample_pick(c.data(), cold, d) != c[best].id;
    printf("temperature near 0: non-argmax picks=%ld %s\n", miss, miss ? "FAIL" : "PASS"); fails += miss != 0;
    // a draw depends on seed and position only; another seed gives another sequence
    const Q4Sample s{1.0f, 0.95f, 20u, 42u, 0u, 0u, N};
    Q4Sample o = s; o.seed_lo = 43u;
    long diff = 0, same = 0;
    for (uint p = 0; p < 600; ++p) {
        const uint a = q4_sample_pick(c.data(), s, p);
        diff += q4_sample_pick(c.data(), s, p) != a;
        same += q4_sample_pick(c.data(), o, p) == a;
    }
    printf("repeat diffs=%ld, other seed agrees %ld/600 %s\n", diff, same, (!diff && same < 300) ? "PASS" : "FAIL");
    fails += diff != 0 || same >= 300;
    return fails;
}
'''


class Q4SamplingTests(unittest.TestCase):
    def test_embedded_source_matches(self):
        metal = (M6 / "q4_dense_kernels.metal").read_text(encoding="utf-8")
        embedded = (M6 / "q4_dense_kernels_src.h").read_text(encoding="utf-8")
        self.assertIn('R"Q4DENSE(\n' + metal + '\n)Q4DENSE";', embedded)

    @unittest.skipUnless(shutil.which("c++"), "needs a C++ compiler")
    def test_distribution(self):
        source = (M6 / "q4_dense_kernels.metal").read_text(encoding="utf-8")
        core = source[source.index("// Q4_SAMPLE_BEGIN"):source.index("// Q4_SAMPLE_END")]
        with tempfile.TemporaryDirectory() as tmp:
            cpp, exe = Path(tmp) / "sample.cpp", Path(tmp) / "sample"
            cpp.write_text(PRELUDE + core + MAIN, encoding="utf-8")
            subprocess.run(["c++", "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout)


if __name__ == "__main__":
    unittest.main()
