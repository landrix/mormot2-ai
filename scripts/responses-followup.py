"""Builds the second request of a recorded OpenAI Responses tool call.

Used by record-llm-fixtures.sh: the output items of the recorded answer are sent
back unchanged and in order (reasoning items with their encrypted_content,
function_call items with their ids), followed by one function_call_output per
function_call. The request stays stateless (store: false).

    python responses-followup.py <answer.body> <first request json>

The first request is the one that was recorded: its model, tools and settings
are kept, and its input is the start of the new one.
"""
import json
import sys


def main():
    path, first = sys.argv[1], json.loads(sys.argv[2])
    with open(path, encoding="utf-8") as f:
        answer = json.load(f)
    output = answer["output"]
    results = [
        {"type": "function_call_output", "call_id": item["call_id"],
         "output": "Sunny, 21 degrees Celsius."}
        for item in output if item.get("type") == "function_call"]
    if not results:
        sys.exit("the recorded answer holds no function_call item")
    start = first["input"]
    if isinstance(start, str):
        start = [{"role": "user", "content": start}]
    request = dict(first)
    request["input"] = start + output + results
    # bytes, not text: the console encoding of the platform must not touch them
    sys.stdout.buffer.write(json.dumps(request, ensure_ascii=False).encode("utf-8"))


if __name__ == "__main__":
    main()
