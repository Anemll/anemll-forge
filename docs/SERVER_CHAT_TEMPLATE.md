# Server mode: Qwen4 chat template

The server renders `/v1/chat/completions` requests in the layout of the model's own chat template
(`tokenizer.chat_template` in the target GGUF). The renderer is `Qwen4Template.swift`; it does not run Jinja.

- The first system block starts with `Reasoning effort is set to <effort>.`, followed by the tools. Each system or
  developer message keeps its own block.
- Tool calls are requested, replayed and parsed as
  `<tool_call><function=NAME><parameter=P>…</parameter></function></tool_call>`. JSON tool calls are still accepted.
  Clients see the usual OpenAI `tool_calls`, streamed.
- Tool results use the `tool` role.
- `tool_choice: "none"` leaves the tools out of the prompt. Other `tool_choice` values are not enforced.
- If generation stops inside a tool call (token limit, stop sequence, loop guard), `finish_reason` is `length`, not
  `tool_calls`, and the call is not completed: a plain response leaves it out, a stream leaves its `arguments` as
  unfinished JSON. Clients must not run it. Calls that were finished before the cut are still returned.

Check (synthetic requests, needs `swiftc`):

```sh
python -m unittest discover -s tests -p test_qwen4_template.py -v
```

With `QWEN4_CHAT_TEMPLATE=<file>` set (needs `jinja2`), the expected renders are also checked against that template.

The layout follows the chat template shipped with the model (Qwen, Apache 2.0).
