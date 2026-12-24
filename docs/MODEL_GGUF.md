# Selecting another target GGUF

`Q4H_MODEL_GGUF=<path>` loads that file instead of the default target GGUF. A blank value counts as unset and `~` is
expanded. If there is no readable file at the path, loading stops with an error that names it; the default file is not
used instead.

PLE, drafter, small weights (routers, layer mixing, PLE projections) and the ANE packages stay as installed, so use a
file made from the same base model. The app still checks that the default files are installed.

The file must hold `token_embd.weight` in BF16, which the engine reads directly. Files with quantized token embeddings
(many small mixed quantizations) are refused at load.

The path, size and modification time are part of the on-disk prefix-state hash, so states from different weights are
not mixed. States of the default file stay valid.

On macOS, when all experts are requested resident (`10240` MiB or more) and physical memory is at least four times
their size, every expert slot is kept, also for files whose experts exceed that budget.

Experts are read directly from the file when each layer's gate, up and down arrays are stored together, as in the
default file. If they are far apart, all experts are copied to RAM at load instead, which needs their size in free
memory.
