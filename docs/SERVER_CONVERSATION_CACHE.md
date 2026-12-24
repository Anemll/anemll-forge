# Server mode: conversation cache

The server keeps one conversation's KV state in memory. With this option the state is written to disk before a
different conversation replaces it, and the longest stored prefix of a new request is restored. Off by default.

| Argument | Environment | Meaning |
|---|---|---|
| `-kv_conv_dir PATH` | `Q4H_KV_CONV_DIR` | Directory for the stored states |
| `-kv_conv_gib N` | `Q4H_KV_CONV_GIB` | Size limit in GiB; least recently used states are removed |

Both must be set.

Limits:

- The index is held in memory: files of an earlier run are deleted at startup.
- Do not share one directory between two running servers.
- Conversations under 2048 tokens and conversations with images are not stored.
- Every switch writes the state, which is SSD wear; a RAM disk avoids it.
- The files contain conversation state. Treat the directory as sensitive.
