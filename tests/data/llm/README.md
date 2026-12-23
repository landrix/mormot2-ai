# Recorded provider responses

Real answers of the provider APIs, replayed offline by the LLM test suite. Recorded with
`scripts/record-llm-fixtures.sh <provider> [name filter]` (keys from the environment or the
gitignored `demos/.env`; spends a few cents per run).

Each case is a pair:

- `<name>.body` - the response body as the HTTP client received it (chunked transfer decoded),
  byte for byte; `.gitattributes` keeps git from converting its line ends.
- `<name>.meta` - `status`, `content-type` and `transfer-encoding` of the response. Every other
  header (request ids, organization, rate limits) is dropped by the recorder.

| Folder | Recorded | Models | API |
|---|---|---|---|
| `openai/` | 2026-12-22 | `gpt-4.1-mini` (answers as `gpt-4.1-mini-2025-04-14`), `gpt-5.4-nano` (`gpt-5.4-nano-2026-03-17`) | Chat Completions, Responses |
| `anthropic/` | 2026-12-22 | `claude-haiku-5-5` | Messages, `anthropic-version` 2023-06-01 and 2026-10-21 |

`msg-stream-omitted`, `msg-stream-web-search`, `msg-container-source` and
`msg-container-followup` are recorded by `scripts/anthropic-stream-timing.py`, which also
writes the time of each stream event to `<name>.timing` (the gaps a stream leaves, for the
idle time limit) and sends the container of `msg-container-source` back in
`msg-container-followup`.

The Responses cases `responses-tool-*`, `-schema`, `-history`, `-incomplete`, `-err-400` and
`responses-stream-tool`, `-reasoning`, `-incomplete`, `-err` were recorded on 2026-12-23, stateless
(`store: false`). `responses-tool-2` sends the output items of `responses-tool-1` back unchanged
(`scripts/responses-followup.py`); its request is kept as `responses-tool-2.request`, because the
tests compare the request a client builds with it.

The requests behind each case are in the recorder script (`record_openai`, `record_anthropic`);
`msg-tool-followup` sends the assistant content of `msg-tool` back unchanged
(`scripts/anthropic-followup.py`). Re-record a provider when its wire is to be checked again and
review the diff: a changed field is a finding for the parsers, not noise.
