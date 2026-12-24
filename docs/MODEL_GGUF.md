# Selecting another target GGUF

`Q4H_MODEL_GGUF=<path>` loads that file instead of the default target GGUF. PLE, drafter and small weights are
unchanged. The path is part of the on-disk prefix-state hash, so states from different weights are not mixed.

On macOS, when all experts are requested resident (`10240` MiB or more) and physical memory is at least four times
their size, every expert slot is kept, also for files whose experts exceed that budget.
