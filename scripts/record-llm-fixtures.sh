#!/usr/bin/env bash
# Records real provider responses as test fixtures under tests/data/llm/<provider>/.
#
#   scripts/record-llm-fixtures.sh openai      # about 23 small calls, a few cents
#   scripts/record-llm-fixtures.sh anthropic
#   scripts/record-llm-fixtures.sh openai reasoning   # only cases whose name holds it
#
# Not part of any test suite: the suites replay the fixtures offline. Run it only
# when a provider's wire is to be checked again; it spends money.
#
# Keys come from the environment or from demos/.env (gitignored): OPENAI_API_KEY,
# ANTHROPIC_API_KEY. Nothing but the response body is stored, plus a .meta file with
# the HTTP status, Content-Type and Transfer-Encoding; every other header (request
# ids, organization, rate limits) is dropped. Bodies are checked for organization
# and project ids before they are kept.
set -euo pipefail

LAI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROVIDER="${1:?usage: record-llm-fixtures.sh openai|anthropic [name filter]}"
FILTER="${2:-}"
OUT="$LAI/tests/data/llm/$PROVIDER"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP:?}"' EXIT

# a key from the environment, else from demos/.env; CR and quotes are removed
key_of() {
  local name="$1" val="${!1:-}"
  if [ -z "$val" ] && [ -f "$LAI/demos/.env" ]; then
    val="$(grep "^$name=" "$LAI/demos/.env" | head -1 | cut -d= -f2- | tr -d "\r\"' ")"
  fi
  [ -n "$val" ] || { echo "missing $name" >&2; exit 1; }
  printf '%s' "$val"
}

# record NAME URL BODY [extra curl args...]: POST BODY, keep body + meta
record() {
  local name="$1" url="$2" body="$3"
  shift 3
  if [ -n "$FILTER" ] && [[ "$name" != *"$FILTER"* ]]; then
    return 0
  fi
  local hdr="$TMP/$name.hdr" out="$TMP/$name.body"
  # the body goes in through stdin: as an argument, a native curl on Windows
  # gets it converted to the console code page, which breaks non-ASCII text
  printf '%s' "$body" | curl -sS --no-buffer --max-time 120 -o "$out" -D "$hdr" \
    -H 'Content-Type: application/json' "$@" --data-binary @- "$url"
  # the last status line wins (a 100 Continue may come first); a missing
  # header is no error (|| true against pipefail)
  local status ctype te
  status="$(grep -i '^HTTP/' "$hdr" | tail -1 | awk '{print $2}' || true)"
  ctype="$(grep -i '^content-type:' "$hdr" | tail -1 | cut -d: -f2- | tr -d '\r' | sed 's/^ *//' || true)"
  te="$(grep -i '^transfer-encoding:' "$hdr" | tail -1 | cut -d: -f2- | tr -d '\r' | sed 's/^ *//' || true)"
  if grep -Eq 'org-[A-Za-z0-9]{8,}|proj_[A-Za-z0-9]{8,}' "$out"; then
    echo "$name: body holds an organization or project id - not kept" >&2
    exit 1
  fi
  mkdir -p "$OUT"
  cp "$out" "$OUT/$name.body"
  printf 'status=%s\ncontent-type=%s\ntransfer-encoding=%s\n' \
    "$status" "$ctype" "$te" > "$OUT/$name.meta"
  echo "$name: HTTP $status ($(wc -c < "$out") bytes, ${te:-no transfer-encoding})"
}

# a prompt above the 1024 tokens a cached prefix needs, identical on each call
long_prompt() {
  local i text=''
  for i in $(seq 1 120); do
    text="$text Rule $i: a fixture line that stays the same on every call, so the provider can cache it."
  done
  printf '%s' "$text"
}

record_openai() {
  local key api=https://api.openai.com/v1 auth long
  local rtool rfirst rsecond
  key="$(key_of OPENAI_API_KEY)"
  auth="Authorization: Bearer $key"
  long="$(long_prompt)"
  # Chat Completions, classic model: usage, dated model in the answer
  record chat-basic "$api/chat/completions" \
    '{"model":"gpt-4.1-mini","max_tokens":20,"messages":[{"role":"user","content":"Say hi in two words."}]}' \
    -H "$auth"
  record chat-stream-usage "$api/chat/completions" \
    '{"model":"gpt-4.1-mini","max_tokens":20,"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Count from one to five."}]}' \
    -H "$auth"
  record chat-stream-tool "$api/chat/completions" \
    '{"model":"gpt-4.1-mini","stream":true,"stream_options":{"include_usage":true},"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"user","content":"What is the weather in Berlin? Use the tool."}]}' \
    -H "$auth"
  # the same long prefix twice: the second answer reports cached prompt tokens
  record chat-cache-1 "$api/chat/completions" \
    "{\"model\":\"gpt-4.1-mini\",\"max_tokens\":5,\"messages\":[{\"role\":\"system\",\"content\":\"$long\"},{\"role\":\"user\",\"content\":\"Reply ok.\"}]}" \
    -H "$auth"
  sleep 2
  record chat-cache-2 "$api/chat/completions" \
    "{\"model\":\"gpt-4.1-mini\",\"max_tokens\":5,\"messages\":[{\"role\":\"system\",\"content\":\"$long\"},{\"role\":\"user\",\"content\":\"Reply ok.\"}]}" \
    -H "$auth"
  # reasoning model: max_tokens against max_completion_tokens, reasoning tokens
  record chat-reasoning-max-tokens "$api/chat/completions" \
    '{"model":"gpt-5.4-nano","max_tokens":200,"messages":[{"role":"user","content":"Say hi."}]}' \
    -H "$auth"
  # the new name with models without reasoning (the default of OpenAIConfig among them)
  record chat-max-completion-classic "$api/chat/completions" \
    '{"model":"gpt-4.1-mini","max_completion_tokens":20,"messages":[{"role":"user","content":"Say hi in two words."}]}' \
    -H "$auth"
  record chat-max-completion-4o-mini "$api/chat/completions" \
    '{"model":"gpt-4o-mini","max_completion_tokens":20,"messages":[{"role":"user","content":"Say hi in two words."}]}' \
    -H "$auth"
  record chat-reasoning "$api/chat/completions" \
    '{"model":"gpt-5.4-nano","max_completion_tokens":400,"messages":[{"role":"user","content":"Is 91 prime? Answer yes or no."}]}' \
    -H "$auth"
  record chat-reasoning-effort "$api/chat/completions" \
    '{"model":"gpt-5.4-nano","reasoning_effort":"medium","max_completion_tokens":2000,"messages":[{"role":"user","content":"How many primes are below 60? Answer with the number only."}]}' \
    -H "$auth"
  record chat-reasoning-stream "$api/chat/completions" \
    '{"model":"gpt-5.4-nano","max_completion_tokens":400,"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Is 91 prime? Answer yes or no."}]}' \
    -H "$auth"
  # error bodies
  record err-400 "$api/chat/completions" \
    '{"model":"gpt-4.1-mini","temperature":"hot","messages":[{"role":"user","content":"hi"}]}' \
    -H "$auth"
  record err-401 "$api/chat/completions" \
    '{"model":"gpt-4.1-mini","messages":[{"role":"user","content":"hi"}]}' \
    -H "Authorization: Bearer sk-invalid-fixture-key"
  record err-404 "$api/chat/completions" \
    '{"model":"no-such-model-fixture","messages":[{"role":"user","content":"hi"}]}' \
    -H "$auth"
  # Responses API: usage and the terminal event of a stream
  record responses-basic "$api/responses" \
    '{"model":"gpt-5.4-nano","max_output_tokens":400,"input":"Is 91 prime? Answer yes or no."}' \
    -H "$auth"
  record responses-stream "$api/responses" \
    '{"model":"gpt-5.4-nano","max_output_tokens":400,"stream":true,"input":"Is 91 prime? Answer yes or no."}' \
    -H "$auth"
  # Responses API, the same long prefix twice: cached input in its usage form
  record responses-cache-1 "$api/responses" \
    "{\"model\":\"gpt-4.1-mini\",\"max_output_tokens\":16,\"instructions\":\"$long\",\"input\":\"Reply ok.\"}" \
    -H "$auth"
  sleep 2
  record responses-cache-2 "$api/responses" \
    "{\"model\":\"gpt-4.1-mini\",\"max_output_tokens\":16,\"instructions\":\"$long\",\"input\":\"Reply ok.\"}" \
    -H "$auth"
  # Responses API, stateless (store: false): two turns with a function tool and
  # reasoning; the second request is kept too, the tests replay it
  rtool='{"type":"function","name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}'
  rfirst="{\"model\":\"gpt-5.4-nano\",\"store\":false,\"max_output_tokens\":2000,\"reasoning\":{\"effort\":\"high\",\"summary\":\"auto\"},\"include\":[\"reasoning.encrypted_content\"],\"tools\":[$rtool],\"input\":[{\"role\":\"user\",\"content\":\"Which of Berlin, Paris and Madrid lies furthest north? Get the weather of that city with the tool.\"}]}"
  record responses-tool-1 "$api/responses" "$rfirst" -H "$auth"
  if [ -z "$FILTER" ] || [[ "responses-tool-2" == *"$FILTER"* ]]; then
    rsecond="$(python "$LAI/scripts/responses-followup.py" "$OUT/responses-tool-1.body" "$rfirst")"
    record responses-tool-2 "$api/responses" "$rsecond" -H "$auth"
    printf '%s' "$rsecond" > "$OUT/responses-tool-2.request"
  fi
  # structured output: text.format with a JSON schema
  record responses-schema "$api/responses" \
    '{"model":"gpt-5.4-nano","store":false,"max_output_tokens":2000,"text":{"format":{"type":"json_schema","name":"verdict","strict":true,"schema":{"type":"object","properties":{"prime":{"type":"boolean"}},"required":["prime"],"additionalProperties":false}}},"input":"Is 91 prime?"}' \
    -H "$auth"
  # a history as a client writes it without the provider's own items: a system
  # message inside input, an assistant message as a string, a function_call
  # without an id, its function_call_output, and temperature
  record responses-history "$api/responses" \
    "{\"model\":\"gpt-4.1-mini\",\"store\":false,\"max_output_tokens\":200,\"temperature\":0.2,\"tools\":[$rtool],\"input\":[{\"role\":\"system\",\"content\":\"Answer in one short sentence.\"},{\"role\":\"user\",\"content\":\"Hello.\"},{\"role\":\"assistant\",\"content\":\"Hello, how can I help?\"},{\"role\":\"user\",\"content\":\"What is the weather in Berlin?\"},{\"type\":\"function_call\",\"call_id\":\"call_fixture1\",\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Berlin\\\"}\"},{\"type\":\"function_call_output\",\"call_id\":\"call_fixture1\",\"output\":\"Sunny, 21 degrees Celsius.\"}]}" \
    -H "$auth"
  # the answer cut by max_output_tokens, and the error body of this endpoint
  record responses-incomplete "$api/responses" \
    '{"model":"gpt-4.1-mini","store":false,"max_output_tokens":16,"input":"Write three paragraphs about the sea."}' \
    -H "$auth"
  record responses-err-400 "$api/responses" \
    '{"model":"gpt-4.1-mini","store":false,"temperature":"hot","input":"hi"}' \
    -H "$auth"
  # streams: a function call after reasoning, a reasoning summary, a cut answer,
  # and a request the provider refuses
  record responses-stream-tool "$api/responses" \
    "{\"model\":\"gpt-5.4-nano\",\"store\":false,\"stream\":true,\"max_output_tokens\":2000,\"reasoning\":{\"effort\":\"medium\",\"summary\":\"auto\"},\"include\":[\"reasoning.encrypted_content\"],\"tools\":[$rtool],\"input\":[{\"role\":\"user\",\"content\":\"What is the weather in Berlin and in Paris? Use the tool for each city.\"}]}" \
    -H "$auth"
  record responses-stream-reasoning "$api/responses" \
    '{"model":"gpt-5.4-nano","store":false,"stream":true,"max_output_tokens":3000,"reasoning":{"effort":"high","summary":"auto"},"include":["reasoning.encrypted_content"],"input":"How many positive integers below 1000 are divisible by 7 but not by 11? Explain briefly."}' \
    -H "$auth"
  record responses-stream-incomplete "$api/responses" \
    '{"model":"gpt-4.1-mini","store":false,"stream":true,"max_output_tokens":16,"input":"Write three paragraphs about the sea."}' \
    -H "$auth"
  record responses-stream-err "$api/responses" \
    '{"model":"no-such-model-fixture","store":false,"stream":true,"input":"hi"}' \
    -H "$auth"
}

record_anthropic() {
  local key api=https://api.anthropic.com/v1/messages model=claude-haiku-5-5 long
  local tool v1 v2 followup
  key="$(key_of ANTHROPIC_API_KEY)"
  v1='anthropic-version: 2023-06-01'
  v2='anthropic-version: 2026-10-21'
  tool='{"name":"get_weather","description":"Weather of a city","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}'
  # text, on both API versions
  record msg-basic "$api" \
    "{\"model\":\"$model\",\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in two words.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  record msg-basic-v2026 "$api" \
    "{\"model\":\"$model\",\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in two words.\"}]}" \
    -H "x-api-key: $key" -H "$v2"
  # sampling parameters on the newer version
  record msg-temperature-v2026 "$api" \
    "{\"model\":\"$model\",\"max_tokens\":200,\"temperature\":0.5,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}]}" \
    -H "x-api-key: $key" -H "$v2"
  # summarized adaptive thinking: thinking block with signature, thinking tokens
  record msg-thinking "$api" \
    "{\"model\":\"$model\",\"max_tokens\":4000,\"thinking\":{\"type\":\"adaptive\",\"display\":\"summarized\"},\"output_config\":{\"effort\":\"high\"},\"messages\":[{\"role\":\"user\",\"content\":\"How many primes are below 60? Think it through, then answer with the number only.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  # stream with thinking and a tool call
  record msg-stream-thinking-tool "$api" \
    "{\"model\":\"$model\",\"max_tokens\":4000,\"stream\":true,\"thinking\":{\"type\":\"adaptive\",\"display\":\"summarized\"},\"tools\":[$tool],\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Berlin? Use the tool.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  # stream with summarized thinking: thinking_delta and signature_delta
  record msg-stream-thinking "$api" \
    "{\"model\":\"$model\",\"max_tokens\":4000,\"stream\":true,\"thinking\":{\"type\":\"adaptive\",\"display\":\"summarized\"},\"output_config\":{\"effort\":\"high\"},\"messages\":[{\"role\":\"user\",\"content\":\"How many primes are below 60? Think it through, then answer with the number only.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  # thinking and a tool call in one answer: the signature must go back with the result
  record msg-thinking-tool "$api" \
    "{\"model\":\"$model\",\"max_tokens\":4000,\"thinking\":{\"type\":\"adaptive\",\"display\":\"summarized\"},\"output_config\":{\"effort\":\"high\"},\"tools\":[$tool],\"messages\":[{\"role\":\"user\",\"content\":\"I may travel to Berlin or Munich tomorrow. Think about which city to check first, then check its weather with the tool.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  if [ -f "$OUT/msg-thinking-tool.body" ]; then
    followup="$(python "$LAI/scripts/anthropic-followup.py" "$OUT/msg-thinking-tool.body" "$model" "$tool" \
      "I may travel to Berlin or Munich tomorrow. Think about which city to check first, then check its weather with the tool.")"
    record msg-thinking-tool-followup "$api" "$followup" -H "x-api-key: $key" -H "$v1"
  fi
  # a tool call, then the follow-up with the assistant content sent back unchanged
  record msg-tool "$api" \
    "{\"model\":\"$model\",\"max_tokens\":4000,\"thinking\":{\"type\":\"adaptive\",\"display\":\"summarized\"},\"tools\":[$tool],\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Berlin? Use the tool.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  if [ -f "$OUT/msg-tool.body" ]; then
    followup="$(python "$LAI/scripts/anthropic-followup.py" "$OUT/msg-tool.body" "$model" "$tool")"
    record msg-tool-followup "$api" "$followup" -H "x-api-key: $key" -H "$v1"
  fi
  # the same cached prefix twice: creation, then read
  long="$(long_prompt)$(long_prompt)$(long_prompt)"
  record msg-cache-1 "$api" \
    "{\"model\":\"$model\",\"max_tokens\":50,\"system\":[{\"type\":\"text\",\"text\":\"$long\",\"cache_control\":{\"type\":\"ephemeral\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"Reply ok.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  sleep 2
  record msg-cache-2 "$api" \
    "{\"model\":\"$model\",\"max_tokens\":50,\"system\":[{\"type\":\"text\",\"text\":\"$long\",\"cache_control\":{\"type\":\"ephemeral\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"Reply ok.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  # server tool: web search, one use
  record msg-web-search "$api" \
    "{\"model\":\"$model\",\"max_tokens\":2000,\"tools\":[{\"type\":\"web_search_20260318\",\"name\":\"web_search\",\"max_uses\":1}],\"messages\":[{\"role\":\"user\",\"content\":\"Search the web: what is the latest stable release of Free Pascal? One sentence.\"}]}" \
    -H "x-api-key: $key" -H "$v1"
  # error bodies
  record msg-err-401 "$api" \
    "{\"model\":\"$model\",\"max_tokens\":20,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" \
    -H "x-api-key: sk-ant-invalid-fixture-key" -H "$v1"
  record msg-err-404 "$api" \
    '{"model":"no-such-model-fixture","max_tokens":20,"messages":[{"role":"user","content":"hi"}]}' \
    -H "x-api-key: $key" -H "$v1"
}

case "$PROVIDER" in
  openai) record_openai ;;
  anthropic) record_anthropic ;;
  *) echo "unknown provider: $PROVIDER" >&2; exit 1 ;;
esac
