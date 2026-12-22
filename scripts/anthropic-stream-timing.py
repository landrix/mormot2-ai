"""Records Anthropic cases that the curl recorder cannot: the time of each
stream event, and a request that sends back the container id of an earlier
answer (it shows the id is accepted, not that the container is reused).

    python scripts/anthropic-stream-timing.py <case> [out dir]

Cases:
  stream-omitted     a long thinking stream with thinking display "omitted"
  stream-web-search  a stream with the web search server tool
  container-source   a web search answer (not streamed) that ran in a container
  container-followup a request with the container of container-source, as a
                     string (needs container-source recorded first)

Each case writes <name>.body and <name>.meta as record-llm-fixtures.sh does
(default out dir tests/data/llm/anthropic); a stream case also writes
<name>.timing: one line per SSE event, seconds since the request was sent,
the gap since the event before, and the event type; the last lines sum up the
largest gaps.

The key comes from ANTHROPIC_API_KEY or demos/.env; it is never printed.
Spends a few cents per case.
"""
import http.client
import json
import os
import sys
import time

MODEL = "claude-haiku-5-5"
VERSION = "2023-06-01"
HERE = os.path.dirname(os.path.abspath(__file__))
LAI = os.path.dirname(HERE)


def api_key():
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    env = os.path.join(LAI, "demos", ".env")
    if not key and os.path.isfile(env):
        with open(env, encoding="utf-8") as f:
            for line in f:
                if line.startswith("ANTHROPIC_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip("\"'")
                    break
    if not key:
        sys.exit("missing ANTHROPIC_API_KEY")
    return key


def post(body):
    conn = http.client.HTTPSConnection("api.anthropic.com", timeout=600)
    data = json.dumps(body).encode("utf-8")
    start = time.monotonic()
    conn.request("POST", "/v1/messages", data, {
        "x-api-key": api_key(),
        "anthropic-version": VERSION,
        "content-type": "application/json",
        "accept-encoding": "identity"})
    return conn, conn.getresponse(), start


def write_meta(out, name, resp):
    with open(os.path.join(out, name + ".meta"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("status=%d\n" % resp.status)
        f.write("content-type=%s\n" % (resp.getheader("content-type") or ""))
        f.write("transfer-encoding=%s\n" % (
            resp.getheader("transfer-encoding") or ""))


def record_stream(out, name, body):
    conn, resp, start = post(body)
    raw = bytearray()
    timing = []
    last = start
    while True:
        line = resp.readline()
        if not line:
            break
        raw += line
        if line.startswith(b"data:"):
            now = time.monotonic()
            try:
                kind = json.loads(line[5:]).get("type", "?")
            except ValueError:
                kind = "?"
            timing.append((now - start, now - last, kind))
            last = now
    conn.close()
    with open(os.path.join(out, name + ".body"), "wb") as f:
        f.write(bytes(raw))
    write_meta(out, name, resp)
    with open(os.path.join(out, name + ".timing"), "w", encoding="utf-8",
              newline="\n") as f:
        for at, gap, kind in timing:
            f.write("%8.3f %8.3f %s\n" % (at, gap, kind))
        top = sorted(timing, key=lambda t: t[1], reverse=True)[:5]
        f.write("# largest gaps: %s\n" % ", ".join(
            "%.3f before %s" % (t[1], t[2]) for t in top))
        f.write("# events %d, total %.3f s\n" % (
            len(timing), timing[-1][0] if timing else 0))
    print("%s: HTTP %d, %d events" % (name, resp.status, len(timing)))


def record_once(out, name, body):
    conn, resp, _ = post(body)
    data = resp.read()
    conn.close()
    with open(os.path.join(out, name + ".body"), "wb") as f:
        f.write(data)
    write_meta(out, name, resp)
    print("%s: HTTP %d, %d bytes" % (name, resp.status, len(data)))


SEARCH = {"type": "web_search_20260318", "name": "web_search", "max_uses": 1}


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else ""
    out = (sys.argv[2] if len(sys.argv) > 2
           else os.path.join(LAI, "tests", "data", "llm", "anthropic"))
    if case == "stream-omitted":
        record_stream(out, "msg-stream-omitted", {
            "model": MODEL, "max_tokens": 16000, "stream": True,
            "thinking": {"type": "adaptive", "display": "omitted"},
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content":
                "Find all positive integers n below 200 for which n^2 + n + 41 "
                "is not prime. Check each candidate carefully, then give only "
                "the list."}]})
    elif case == "stream-web-search":
        record_stream(out, "msg-stream-web-search", {
            "model": MODEL, "max_tokens": 2000, "stream": True,
            "tools": [SEARCH],
            "messages": [{"role": "user", "content":
                "Search the web: what is the latest stable release of Free "
                "Pascal? One sentence."}]})
    elif case == "container-source":
        record_once(out, "msg-container-source", {
            "model": MODEL, "max_tokens": 2000, "tools": [SEARCH],
            "messages": [{"role": "user", "content":
                "Search the web: what is the latest stable release of Free "
                "Pascal? One sentence."}]})
    elif case == "container-followup":
        with open(os.path.join(out, "msg-container-source.body"),
                  encoding="utf-8") as f:
            source = json.load(f)
        container = (source.get("container") or {}).get("id", "")
        if not container:
            sys.exit("msg-container-source holds no container id")
        record_once(out, "msg-container-followup", {
            "model": MODEL, "max_tokens": 2000, "container": container,
            "tools": [SEARCH],
            "messages": [{"role": "user", "content": "Reply ok."}]})
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
