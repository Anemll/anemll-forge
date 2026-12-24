# Server mode: sampling

`/v1/chat/completions` accepts `temperature`, `top_p`, `top_k` and `seed`.

- `temperature` 0 or absent (with no server default): greedy, as before.
- With `temperature > 0`, missing `top_p` / `top_k` are 0.95 / 20 (the model's `generation_config`). `top_k` is
  capped at 256; 0 means 256.
- Order: temperature, top_k, top_p, then Gumbel-max. The noise is keyed by seed, position and token id, so verified
  speculative tokens follow the same distribution. Draft tokens stay greedy.
- Without `seed` a random one is used; each request's parameters are logged.

Server defaults (a request value wins): `-srv_temperature`, `-srv_top_p`, `-srv_top_k`, or
`Q4H_SRV_TEMPERATURE`, `Q4H_SRV_TOP_P`, `Q4H_SRV_TOP_K`.

Check (CPU build of the sampling code, no model):

```sh
python -m unittest discover -s tests -p test_q4_sampling.py -v
```

On an engine path without sampling support the request is decoded greedily and the log says so.
