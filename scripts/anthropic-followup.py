"""Builds the follow-up request of a recorded Anthropic tool call.

Used by record-llm-fixtures.sh: the assistant content of the recorded answer is
sent back unchanged (thinking blocks with their signatures included, in order),
followed by a user turn holding one tool_result per tool_use block.

    python anthropic-followup.py <answer.body> <model> <tool json> [user prompt]

The user prompt must be the one of the recorded request: the history is sent
back as it was, with only the new turn appended.
"""
import json
import sys


def main():
    path, model, tool = sys.argv[1], sys.argv[2], sys.argv[3]
    prompt = (sys.argv[4] if len(sys.argv) > 4
              else "What is the weather in Berlin? Use the tool.")
    with open(path, encoding="utf-8") as f:
        answer = json.load(f)
    content = answer["content"]
    results = [
        {"type": "tool_result", "tool_use_id": block["id"],
         "content": "Sunny, 21 degrees Celsius."}
        for block in content if block.get("type") == "tool_use"]
    if not results:
        sys.exit("the recorded answer holds no tool_use block")
    request = {
        "model": model,
        "max_tokens": 4000,
        "thinking": {"type": "adaptive", "display": "summarized"},
        "tools": [json.loads(tool)],
        "messages": [
            {"role": "user",
             "content": prompt},
            {"role": "assistant", "content": content},
            {"role": "user", "content": results},
        ],
    }
    sys.stdout.write(json.dumps(request, ensure_ascii=False))


if __name__ == "__main__":
    main()
