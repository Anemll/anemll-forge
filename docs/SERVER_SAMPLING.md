# Server mode: temperature (off by default)

By default the Qwen4 server always picks the most likely token and ignores any `temperature` a client sends. The log says so
once per value. With the switch on, `/v1/chat/completions` follows the `temperature`, `top_p`, `top_k` and `seed` of each request.

Turn it on with one of:

- **Server Mode > Follow Client Temperature** in the Mac app (applies from the next request)
- the launch argument `-q4_server_sampling 1`
- `Q4H_SERVER_SAMPLING=1` (or `0`)

The environment variable wins over the launch argument, which wins over the app switch.

With the switch on:

- No `temperature`, or `temperature: 0`: greedy, the same output as with the switch off.
- `temperature` above 0 (capped at 2): missing `top_p` and `top_k` are 0.95 and 20, the values stored in the model file.
  `top_k` is capped at 256; 0 means 256.
- Without `seed` a random one is used. Each sampled request's settings, seed included, are printed.
- The same seed gives the same text under the same conditions. It is not a guarantee across versions, settings or cached
  prompts: scores move slightly with the number of drafted tokens per pass, which can change a close pick.
- Decoding speed follows how many drafted tokens are accepted. On an M6, four prompts at temperature 1.0 ran 5% slower to 6% faster
  than greedy.

The setting holds for one request. Overlapping requests and the app's own chat do not affect each other.

## How it works

Order: temperature, top_k, top_p, then the largest `score / temperature + Gumbel noise`. The noise depends only on the seed, the
token's position and its id. Drafts stay greedy and are accepted when they equal the sampled token, so drafting does not change the
distribution. Every pass sets its position through `q4h_m4_sampling_position` before it picks tokens; a new decode path must do the same.

The engine code also builds for iPhone, but it has not been tested there and the app shows no switch.

## Check

CPU build of the sampling code; no model or GPU needed:

```sh
python3 -m unittest discover -s tests -p test_q4_sampling.py -v
```

The sampling kernels, their CPU test and the first version of this feature are by mnott (pull request 46).
