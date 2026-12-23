// - tests of mormot.ai.llm.usage: the usage of a response as disjoint parts,
// against the recorded provider responses of tests/data/llm, and how the
// OpenAI and Anthropic parsers and streams fill TLlmUsageDetail
unit test.llm.usage;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.variants,
  mormot.core.test,
  mormot.ai.llm.types,
  mormot.ai.llm.usage,
  mormot.ai.llm.sse,
  mormot.ai.llm,
  mormot.ai.llm.anthropic;

/// the body of a recorded provider response, tests/data/llm/<aName>.body
// - searched from the executable upwards; '' when it is not found
function LoadLlmFixture(const aName: RawUtf8): RawUtf8;

/// a file of tests/data/llm by its name with extension, e.g. the recorded
// request openai/responses-tool-2.request; '' when it is not found
function LoadLlmFixtureFile(const aFile: RawUtf8): RawUtf8;

type
  /// keeps the usage chunks of a stream
  TUsageCollector = class
  public
    Count: integer;
    Usage: TLlmUsage;
    Detail: TLlmUsageDetail;
    procedure Handle(const aDelta: TLlmStreamDelta);
  end;

  TTestLlmUsage = class(TSynTestCase)
  protected
    function Fixture(const aName: RawUtf8): RawUtf8;
    function Parse(aWire: TLlmWire; const aJson: RawUtf8;
      out aUsage: TLlmUsageDetail): boolean;
    procedure Feed(aStream: TStream; const aBody: RawUtf8);
  published
    /// OpenAI Chat: cached tokens split from the prompt, reasoning from the
    // completion, the service tier from beside usage
    procedure OpenAIChatParts;
    /// OpenAI Responses: the same split, the web search count beside usage
    procedure OpenAIResponsesParts;
    /// Anthropic: the cache parts beside the input, the lifetimes of the
    // writes, thinking split from the output, the server tool counts
    procedure AnthropicParts;
    /// a count this unit does not map goes to Unrated - also the cache writes
    // of the Responses wire, which are not decided
    procedure UnmappedCountsAreUnrated;
    /// a response that reports no cache or reasoning counts: the whole goes
    // to the rest, the part stays unknown
    procedure MissingPartsStayUnknown;
    /// contradicting numbers give false and keep only Raw; no usage is fine
    procedure ContradictionsAreRefused;
    /// the parsers fill UsageDetail; Anthropic PromptTokens counts the cache
    procedure ParsersFillTheDetail;
    /// the OpenAI stream: the usage chunk carries the detail
    procedure OpenAIStreamCarriesTheDetail;
    /// the Anthropic stream: one usage, start and delta merged
    procedure AnthropicStreamMergesStartAndDelta;
  end;


implementation

var
  LlmFixtureDir: TFileName;

function LoadLlmFixture(const aName: RawUtf8): RawUtf8;
begin
  result := LoadLlmFixtureFile(aName + '.body');
end;

function LoadLlmFixtureFile(const aFile: RawUtf8): RawUtf8;
var
  dir, cand: TFileName;
  i: integer;
begin
  if LlmFixtureDir = '' then
  begin
    dir := ExcludeTrailingPathDelimiter(Executable.ProgramFilePath);
    for i := 1 to 6 do
    begin
      cand := MakePath([dir, 'tests', 'data', 'llm'], true);
      if FileExists(cand + 'README.md') then
      begin
        LlmFixtureDir := cand;
        break;
      end;
      dir := ExtractFileDir(dir);
    end;
  end;
  result := '';
  if LlmFixtureDir <> '' then
    result := StringFromFile(LlmFixtureDir + Utf8ToString(aFile));
end;


{ TUsageCollector }

procedure TUsageCollector.Handle(const aDelta: TLlmStreamDelta);
begin
  if not aDelta.HasUsage then
    exit;
  inc(Count);
  Usage := aDelta.Usage;
  Detail := aDelta.UsageDetail;
end;


{ TTestLlmUsage }

function TTestLlmUsage.Fixture(const aName: RawUtf8): RawUtf8;
begin
  result := LoadLlmFixture(aName);
  CheckUtf8(result <> '', 'tests/data/llm/%.body found', [aName]);
end;

function TTestLlmUsage.Parse(aWire: TLlmWire; const aJson: RawUtf8;
  out aUsage: TLlmUsageDetail): boolean;
var
  err: RawUtf8;
begin
  err := '';
  result := LlmUsageFromResponse(aWire, aJson, aUsage, @err);
  CheckUtf8(result, 'parsed: %', [err]);
end;

procedure TTestLlmUsage.Feed(aStream: TStream; const aBody: RawUtf8);
begin
  aStream.WriteBuffer(pointer(aBody)^, length(aBody));
end;

procedure TTestLlmUsage.OpenAIChatParts;
var
  u: TLlmUsageDetail;
  body: RawUtf8;
begin
  // chat-cache-2: prompt_tokens 2654 with cached_tokens 2432 in it
  body := Fixture('openai/chat-cache-2');
  Parse(lwOpenAIChat, body, u);
  Check(u.Known = [lupInputUncached, lupInputCacheRead, lupOutput,
    lupOutputReasoning], 'known parts');
  CheckEqual(u.Count[lupInputUncached], 222, 'uncached');
  CheckEqual(u.Count[lupInputCacheRead], 2432, 'cache read');
  CheckEqual(u.Count[lupOutput], 2, 'output');
  CheckEqual(u.Count[lupOutputReasoning], 0, 'no reasoning');
  CheckEqual(LlmUsageInput(u), 2654, 'the input parts sum to prompt_tokens');
  CheckEqual(u.ServiceTier, 'default', 'tier beside usage');
  CheckEqual(u.Unrated, '', 'the zero audio counts are no unrated cost');
  Check(PosEx(u.Raw, body) > 0, 'raw as written');
  Check((u.Raw[1] = '{') and (u.Raw[length(u.Raw)] = '}'),
    'raw without the text around it');
  // chat-reasoning-effort: completion_tokens 55 with reasoning_tokens 45
  Parse(lwOpenAIChat, Fixture('openai/chat-reasoning-effort'), u);
  CheckEqual(u.Count[lupOutput], 10, 'output without reasoning');
  CheckEqual(u.Count[lupOutputReasoning], 45, 'reasoning');
  CheckEqual(LlmUsageOutput(u), 55, 'the output parts sum to completion_tokens');
end;

procedure TTestLlmUsage.OpenAIResponsesParts;
var
  u: TLlmUsageDetail;
begin
  // responses-cache-2: input_tokens stays 2654 when 2432 of it are cached
  Parse(lwOpenAIResponses, Fixture('openai/responses-cache-2'), u);
  Check(u.Known = [lupInputUncached, lupInputCacheRead, lupOutput,
    lupOutputReasoning, lupToolWebSearch], 'known parts');
  CheckEqual(u.Count[lupInputUncached], 222, 'uncached');
  CheckEqual(u.Count[lupInputCacheRead], 2432, 'cache read');
  CheckEqual(u.Count[lupOutput], 2, 'output');
  CheckEqual(u.Count[lupToolWebSearch], 0, 'web search count beside usage');
  CheckEqual(u.ServiceTier, 'default', 'tier');
  CheckEqual(u.Unrated, '', 'all other counts are zero');
  Parse(lwOpenAIResponses, Fixture('openai/responses-basic'), u);
  CheckEqual(u.Count[lupInputUncached], 16, 'basic input');
  CheckEqual(u.Count[lupOutput], 6, 'basic output');
end;

procedure TTestLlmUsage.AnthropicParts;
var
  u: TLlmUsageDetail;
begin
  // msg-cache-1: the prefix written for five minutes, beside 12 input tokens
  Parse(lwAnthropicMessages, Fixture('anthropic/msg-cache-1'), u);
  Check(u.Known = [lupInputUncached, lupInputCacheRead, lupInputCacheWrite,
    lupInputCacheWrite5m, lupInputCacheWrite1h, lupOutput,
    lupOutputReasoning], 'known parts');
  CheckEqual(u.Count[lupInputUncached], 12, 'input_tokens without the cache');
  CheckEqual(u.Count[lupInputCacheWrite5m], 10444, 'written for 5 minutes');
  CheckEqual(u.Count[lupInputCacheWrite1h], 0, 'none for an hour');
  CheckEqual(u.Count[lupInputCacheWrite], 0, 'no write of unknown lifetime');
  CheckEqual(LlmUsageInput(u), 10456, 'all input');
  CheckEqual(u.Count[lupOutputReasoning], 50, 'thinking');
  CheckEqual(u.Count[lupOutput], 0, 'output_tokens 50 is all thinking');
  CheckEqual(u.ServiceTier, 'standard', 'tier in usage');
  CheckEqual(u.InferenceGeo, 'global', 'region');
  CheckEqual(u.Speed, 'standard', 'speed');
  // msg-cache-2: the same prefix read back
  Parse(lwAnthropicMessages, Fixture('anthropic/msg-cache-2'), u);
  CheckEqual(u.Count[lupInputCacheRead], 10444, 'cache read');
  CheckEqual(u.Count[lupInputCacheWrite5m], 0, 'nothing written');
  // msg-web-search: one search request, thinking inside output_tokens
  Parse(lwAnthropicMessages, Fixture('anthropic/msg-web-search'), u);
  CheckEqual(u.Count[lupToolWebSearch], 1, 'web search requests');
  Check(lupToolWebFetch in u.Known, 'web fetch reported');
  CheckEqual(u.Count[lupToolWebFetch], 0, 'no fetch');
  CheckEqual(u.Count[lupOutputReasoning], 195, 'thinking');
  CheckEqual(u.Count[lupOutput], 323, 'output without thinking');
  CheckEqual(u.Unrated, '', 'nothing unmapped');
end;

procedure TTestLlmUsage.UnmappedCountsAreUnrated;
var
  u: TLlmUsageDetail;
  json: RawUtf8;
begin
  Parse(lwOpenAIChat, '{"usage":{"prompt_tokens":20,"completion_tokens":3,' +
    '"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":5}}}', u);
  CheckEqual(u.Unrated, '{"prompt_tokens_details.audio_tokens":5}',
    'audio input is no part');
  CheckEqual(u.Count[lupInputUncached], 20, 'the input still counted');
  // the cache writes of the Responses wire: not decided, so not subtracted
  json := StringReplaceAll(Fixture('openai/responses-cache-1'),
    '"cache_write_tokens": 0', '"cache_write_tokens": 2432');
  Parse(lwOpenAIResponses, json, u);
  CheckEqual(u.Unrated, '{"input_tokens_details.cache_write_tokens":2432}',
    'cache writes unrated');
  CheckEqual(u.Count[lupInputUncached], 2654, 'input_tokens left whole');
  // the tool counts beside usage
  Parse(lwOpenAIResponses, '{"usage":{"input_tokens":5,"output_tokens":1},' +
    '"tool_usage":{"image_gen":{"input_tokens":7},' +
    '"web_search":{"num_requests":2}}}', u);
  CheckEqual(u.Unrated, '{"tool_usage.image_gen.input_tokens":7}',
    'image generation unrated');
  CheckEqual(u.Count[lupToolWebSearch], 2, 'web search mapped');
end;

procedure TTestLlmUsage.MissingPartsStayUnknown;
var
  u: TLlmUsageDetail;
begin
  // a shim without the details: the cache split is unknown, not zero
  Parse(lwOpenAIChat,
    '{"usage":{"prompt_tokens":13,"completion_tokens":3,"total_tokens":16}}', u);
  Check(u.Known = [lupInputUncached, lupOutput], 'only the wholes');
  CheckEqual(u.Count[lupInputUncached], 13, 'all input in the rest');
  CheckEqual(u.Count[lupOutput], 3, 'all output in the rest');
  // null details are not reported either
  Parse(lwOpenAIChat, '{"usage":{"prompt_tokens":13,"completion_tokens":3,' +
    '"prompt_tokens_details":null,"completion_tokens_details":' +
    '{"reasoning_tokens":null}}}', u);
  Check(u.Known = [lupInputUncached, lupOutput], 'null is not reported');
  // Anthropic without cache_creation: the writes without a lifetime
  Parse(lwAnthropicMessages, '{"usage":{"input_tokens":4,' +
    '"cache_creation_input_tokens":100,"output_tokens":2}}', u);
  Check(u.Known = [lupInputUncached, lupInputCacheWrite, lupOutput],
    'no lifetime parts');
  CheckEqual(u.Count[lupInputCacheWrite], 100, 'the writes');
  CheckEqual(LlmUsageInput(u), 104, 'all input');
  // no usage at all
  Parse(lwOpenAIChat, '{"choices":[]}', u);
  Check(u.Known = [], 'nothing known');
  CheckEqual(u.Raw, '', 'no raw');
  Parse(lwOpenAIChat, '{"usage":null}', u);
  Check(u.Known = [], 'null usage');
  CheckEqual(u.Raw, '', 'null usage has no raw');
end;

procedure TTestLlmUsage.ContradictionsAreRefused;

  procedure Refused(aWire: TLlmWire; const aJson: RawUtf8; const aWhat: string);
  var
    u: TLlmUsageDetail;
    err: RawUtf8;
  begin
    err := '';
    Check(not LlmUsageFromResponse(aWire, aJson, u, @err), aWhat);
    Check(err <> '', 'error text');
    Check(u.Known = [], 'no parts');
  end;

var
  u: TLlmUsageDetail;
  err: RawUtf8;
begin
  err := '';
  Check(not LlmUsageFromResponse(lwOpenAIChat, '{"usage":{"prompt_tokens":10,' +
    '"prompt_tokens_details":{"cached_tokens":11}}}', u, @err), 'cached > prompt');
  CheckEqual(err, 'cached_tokens 11 is larger than its whole 10', 'error text');
  CheckEqual(u.Raw, '{"prompt_tokens":10,"prompt_tokens_details":' +
    '{"cached_tokens":11}}', 'raw kept');
  Check(u.Known = [], 'no parts');
  Refused(lwOpenAIChat, '{"usage":{"completion_tokens":4,' +
    '"completion_tokens_details":{"reasoning_tokens":5}}}', 'reasoning > completion');
  Refused(lwAnthropicMessages, '{"usage":{"output_tokens":4,' +
    '"output_tokens_details":{"thinking_tokens":5}}}', 'thinking > output');
  Refused(lwAnthropicMessages, '{"usage":{"cache_creation_input_tokens":4,' +
    '"cache_creation":{"ephemeral_5m_input_tokens":3,' +
    '"ephemeral_1h_input_tokens":2}}}', 'lifetimes > writes');
  Refused(lwOpenAIChat, '{"usage":{"prompt_tokens":-1}}', 'negative');
  Refused(lwOpenAIChat, '{"usage":{"prompt_tokens":1.5}}', 'fraction');
  Refused(lwOpenAIChat, '{"usage":{"prompt_tokens":"12"}}', 'string');
  Refused(lwOpenAIChat, '{"usage":{"prompt_tokens":1},"usage":{}}', 'twice');
  Refused(lwOpenAIChat, '{"usage":7}', 'no object');
  Refused(lwOpenAIChat, '[1]', 'no object response');
  Refused(lwOpenAIChat, '{"usage":{"prompt_tokens":1}', 'cut JSON');
end;

procedure TTestLlmUsage.ParsersFillTheDetail;
var
  r: TLlmChatResponse;
begin
  r := ParseOpenAIChatResponse(Fixture('openai/chat-cache-2'));
  CheckEqual(r.Usage.PromptTokens, 2654, 'prompt tokens as before');
  CheckEqual(r.UsageDetail.Count[lupInputCacheRead], 2432, 'detail filled');
  r := ParseAnthropicChatResponse(Fixture('anthropic/msg-cache-2'));
  CheckEqual(r.Usage.PromptTokens, 10456, 'all input, the cache read included');
  CheckEqual(r.Usage.CompletionTokens, 4, 'output');
  CheckEqual(r.Usage.TotalTokens, 10460, 'total');
  CheckEqual(r.UsageDetail.Count[lupInputCacheRead], 10444, 'detail filled');
end;

procedure TTestLlmUsage.OpenAIStreamCarriesTheDetail;
var
  coll: TUsageCollector;
  s: TLlmSseStream;
begin
  coll := TUsageCollector.Create;
  s := TLlmSseStream.Create(coll.Handle);
  try
    Feed(s, Fixture('openai/chat-stream-usage'));
    CheckEqual(coll.Count, 1, 'one usage chunk');
    CheckEqual(coll.Usage.TotalTokens, 23, 'total');
    Check(coll.Detail.Known = [lupInputUncached, lupInputCacheRead, lupOutput,
      lupOutputReasoning], 'detail');
    CheckEqual(coll.Detail.Count[lupInputUncached], 13, 'input');
    CheckEqual(coll.Detail.Count[lupOutput], 10, 'output');
    CheckEqual(coll.Detail.ServiceTier, 'default', 'tier beside usage in ' +
      'the chunk');
  finally
    s.Free;
    coll.Free;
  end;
end;

procedure TTestLlmUsage.AnthropicStreamMergesStartAndDelta;
var
  coll: TUsageCollector;
  s: TAnthropicSseStream;
begin
  coll := TUsageCollector.Create;
  s := TAnthropicSseStream.Create(coll.Handle);
  try
    // message_start: output_tokens 8, cache_creation, tier; message_delta:
    // output_tokens 142 with thinking_tokens 139
    Feed(s, Fixture('anthropic/msg-stream-thinking'));
    CheckEqual(coll.Count, 1, 'usage reported once, with the final counts');
    CheckEqual(coll.Usage.PromptTokens, 30, 'input');
    CheckEqual(coll.Usage.CompletionTokens, 142, 'output of the delta');
    CheckEqual(coll.Usage.TotalTokens, 172, 'total');
    CheckEqual(coll.Detail.Count[lupOutputReasoning], 139, 'thinking');
    CheckEqual(coll.Detail.Count[lupOutput], 3, 'output without thinking');
    Check(lupInputCacheWrite5m in coll.Detail.Known,
      'the lifetimes come from message_start');
    CheckEqual(coll.Detail.ServiceTier, 'standard', 'tier from message_start');
    CheckEqual(coll.Detail.Speed, 'standard', 'speed from message_start');
  finally
    s.Free;
    coll.Free;
  end;
  CheckEqual(LlmUsageMergeAnthropic('{"a":1,"b":2}', '{"b":3,"c":4}'),
    '{"a":1,"b":3,"c":4}', 'the delta wins, name by name');
  CheckEqual(LlmUsageMergeAnthropic('', '{"b":3}'), '{"b":3}', 'no start');
  CheckEqual(LlmUsageMergeAnthropic('{"a":1}', ''), '{"a":1}', 'no delta');
end;

end.
