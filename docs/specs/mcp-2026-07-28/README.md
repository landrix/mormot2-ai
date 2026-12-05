# MCP specification 2026-07-28 (local copy)

An **unmodified copy** of the protocol specification `mormot.ai.mcp.*` is built against.
It lives here so review and audit runs can cite the **normative text** instead of memory -
the most common error in protocol work is not the code but the reviewer who invents a
requirement or has an older revision in mind.

That is exactly why this revision is delicate: **2026-07-28 is stateless**. `initialize`,
protocol sessions, batching, SSE resumability and the HTTP+SSE transport are **removed**;
every request carries its protocol version and the client capabilities in `params._meta`.
Whoever reviews from older MCP knowledge reports wrong findings systematically.

## Provenance

| | |
|---|---|
| Source | https://github.com/modelcontextprotocol/modelcontextprotocol |
| Path | `docs/specification/2026-07-28/` |
| Commit | `e1effa02221f6406a7ae04940df16801c9e16351` (2026-12-03; the last change to this path: `2bbace55`, 2026-11-24) |
| Fetched | 2026-12-05 (first copy 2026-08-03 from `db4bfcff`, then 2026-10-14 from `3f6e5e17`) |
| Scope | 31 `.mdx` files including `schema.mdx` (the complete TypeScript schema reference), and the two images the server pages show |

What changed between `3f6e5e17` and `e1effa02` is almost entirely editorial: typos,
links, examples brought in line with the unchanged schema, deprecated features no longer
presented as current on the overview pages. One contradiction was resolved:
`CallToolRequestParams` always typed `arguments` as an optional object, but the
`InvalidParamsError` description listed "invalid tool arguments" under `-32602`. It now
names an unknown tool or a request that does not satisfy the `CallToolRequest` schema
(example: `arguments` that is not an object); invalid arguments of a well-formed call are a
tool error with `isError: true`. The server enforces the object since 2026-12-05
(`TMcpServer.ExecuteToolCall`).

## License

See [LICENSE](LICENSE) - taken word for word from the source repository. In short: the MCP
project is in the middle of a license change from MIT to **Apache-2.0**; new specification
contributions are under Apache-2.0, older contributions without a relicensing consent stay
MIT. Both allow unmodified redistribution with the license notice.

**These files are not part of LandrixAI** and are **not** under its MPL/GPL/LGPL triple
license. They are an unmodified enclosure, not a derived work - hence the own `LICENSE` in
this directory and the entry in the extension's [NOTICE](../../../NOTICE). **Do not edit**:
a modified specification would be worthless as a yardstick and a derivative under the
license. This README is the only file of our own here.

## Updating

When a new revision appears, it is placed **next to** this one (`mcp-<date>/`), not over
it - the old one stays the yardstick the current code is built against until the code is
moved over. After moving over, remove the old revision and update
[DESIGN.md](../../../DESIGN.md) ("Protocol").

Corrections to the same revision replace the files here (line endings LF, as in the
repository), and the provenance table above records the new commit.

```bash
BASE=https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/specification/<revision>
# per file: curl -sfS -o <target> "$BASE/<path>"
# commit pin for the table above:
curl -s "https://api.github.com/repos/modelcontextprotocol/modelcontextprotocol/commits?path=docs/specification/<revision>&per_page=1"
```

## Where to start when reviewing

| Question | File |
|---|---|
| What changed against the previous revision? | [changelog.mdx](changelog.mdx) |
| What is *deprecated* and must **not** be built anew? | [deprecated.mdx](deprecated.mdx) |
| What exactly does a message look like (fields, types)? | [schema.mdx](schema.mdx) |
| Authorization duties of the server | [basic/authorization/](basic/authorization/) |
| Transport (Streamable HTTP, stdio) | [basic/transports/](basic/transports/) |
| Patterns: MRTR, progress, cancellation, subscriptions | [basic/patterns/](basic/patterns/) |
| Tools / resources / prompts | [server/](server/) |
