"""Embedding rows of a real-text prompt for the PP2 tests (25 Nov 2026): tokenizes the given text files (concatenated,
repeated if short) with the served model's tokenizer and writes x0 [n, 5120] fp16 (+ the ids) from the memory-mapped
embedding table. Usage: python make_x0.py OUT.npy N file1.md [file2.md ...]"""
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

MODEL = Path("/Users/anemll/Models/anemll-forge-qwen3.8-27B-192K/model")
out, n, files = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
text = "\n\n".join(Path(f).read_text(errors="replace") for f in files)
ids = tok.encode(text).ids
while len(ids) < n:
    ids = ids + ids
ids = np.array(ids[:n], np.int64)
emb = np.load(MODEL / "embed_tokens_fp16.npy", mmap_mode="r")
x0 = np.ascontiguousarray(emb[ids], np.float16)
np.save(out, x0)
np.save(out.with_name(out.stem + "_ids.npy"), ids)
print(out, x0.shape, x0.dtype, "ids", ids[:8].tolist())
