"""Pure math of the compact QSA indexer raw-page release (MADV_FREE_REUSABLE):
page rounding, resident tail keep, rewind reuse decision, and clamp to the buffer length.
Compiles the same header the Metal engine includes; no Metal/model needed."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "research" / "qwen4" / "m6_ane" / "q4_idx_raw_madv.h"

SRC = r"""
#include <cstdio>
#include <cstddef>
#include "q4_idx_raw_madv.h"
using namespace q4_idx_raw;
static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++fails; } } while (0)
int main() {
    const size_t big = (size_t)262144 * kRowBytes;   // 256K-row raw buffer
    CHECK(kRowBytes == 512);
    CHECK(kPageBytes == 16384);
    CHECK(kKeepTailRows == 4096);
    CHECK(kKeepTailBytes == 2u * 1024u * 1024u);
    // dead prefix: only the 4-token blocks strictly below pos_start
    CHECK(dead_bytes(0) == 0);
    CHECK(dead_bytes(3) == 0);
    CHECK(dead_bytes(4) == 4 * kRowBytes);
    CHECK(dead_bytes(4100) == 4100 * kRowBytes);
    // below the resident tail: nothing is released
    CHECK(release_end(0, big) == 0);
    CHECK(release_end(kKeepTailBytes, big) == 0);
    CHECK(release_end(kKeepTailBytes + kPageBytes - 1, big) == 0);
    CHECK(release_end(kKeepTailBytes + kPageBytes, big) == kPageBytes);
    CHECK(release_end(8192 * kRowBytes, big) == 4096 * kRowBytes);
    // page rounding down (32 rows per page)
    CHECK(release_end(kKeepTailBytes + 33 * kRowBytes, big) == kPageBytes);
    CHECK(release_end(kKeepTailBytes + 63 * kRowBytes, big) == kPageBytes);
    CHECK(release_end(kKeepTailBytes + 64 * kRowBytes, big) == 2 * kPageBytes);
    // clamp to the buffer length, rounded down to a page
    CHECK(release_end(big, big) == big - kKeepTailBytes);
    CHECK(release_end(big, big - 1) == big - kKeepTailBytes);
    CHECK(release_end(big, big - kKeepTailBytes - kPageBytes) == big - kKeepTailBytes - kPageBytes);
    CHECK(release_end(big, big / 2) == big / 2);
    CHECK(release_end(big, 100 * kPageBytes + 123) == 100 * kPageBytes);
    // rewind decision: any write starting below the released boundary needs REUSE
    CHECK(!write_needs_reuse(0, 0));
    CHECK(write_needs_reuse(0, kPageBytes));
    CHECK(write_needs_reuse(kPageBytes - kRowBytes, kPageBytes));
    CHECK(!write_needs_reuse(kPageBytes, kPageBytes));
    return fails ? 1 : 0;
}
"""


class QsaIdxRawMadvMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cxx = shutil.which("c++") or shutil.which("clang++")
        if not cls.cxx:
            raise unittest.SkipTest("no C++ compiler available")

    def test_page_rounding_tail_and_rewind_math(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "probe.cpp"
            src.write_text(SRC)
            exe = Path(td) / "probe"
            subprocess.run(
                [self.cxx, "-std=c++17", "-I", str(HEADER.parent), str(src), "-o", str(exe)],
                check=True, capture_output=True, text=True,
            )
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
