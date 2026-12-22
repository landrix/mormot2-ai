/// LandrixAI LLM Client - the usage of one call, per part
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - clean-room implementation from recorded provider responses
//   (tests/data/llm); no third-party code
unit mormot.ai.llm.usage;

{
  *****************************************************************************

    - LlmUsageFromResponse: the usage of an OpenAI Chat, OpenAI Responses or
      Anthropic Messages response as disjoint parts (TLlmUsageDetail)
    - LlmUsageInput / LlmUsageOutput: the sums of the known parts
    - LlmUsageMergeAnthropic: one usage object out of the two stream events

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  mormot.core.base,
  mormot.ai.llm.types;

/// the usage of one provider response, as disjoint parts
// - aResponseJson is the whole response object, not its usage member: the
//   service tier (OpenAI) and the tool counts (OpenAI Responses) lie outside
//   it; for a stream pass the chunk or event object that carries the usage
//   (OpenAI Chat: the last chunk; OpenAI Responses: the response object of
//   response.completed; Anthropic: '{"usage":' + LlmUsageMergeAnthropic + '}')
// - a whole the provider splits is split here: OpenAI cached tokens are part
//   of the prompt tokens, reasoning tokens part of the completion tokens; the
//   Anthropic input tokens already leave the cache out, the thinking tokens
//   are part of the output tokens (each shown by a recorded response)
// - a part the response does not report stays out of Known; its tokens are
//   then counted in the rest (lupInputUncached, lupOutput)
// - not decided: the cache writes of the OpenAI Responses wire
//   (cache_write_tokens) - no recorded response shows whether they are part
//   of input_tokens; a non-zero count goes to Unrated, not into a part
// - a response without usage gives true with Known = [], except for the
//   tool counts beside usage (OpenAI Responses tool_usage, reported also in
//   response.created with "usage":null)
// - false, with aError set, when the text is no strict JSON object or the
//   numbers contradict each other (a part larger than its whole, a count that
//   is no integer >= 0, usage given twice): aUsage then only carries Raw;
//   never raises - the call is paid for, its accounting must not fail it
function LlmUsageFromResponse(aWire: TLlmWire; const aResponseJson: RawUtf8;
  out aUsage: TLlmUsageDetail; aError: PRawUtf8 = nil): boolean;

/// the sum of the known input parts (cache reads and writes included)
function LlmUsageInput(const aUsage: TLlmUsageDetail): Int64;

/// the sum of the known output parts (reasoning included)
function LlmUsageOutput(const aUsage: TLlmUsageDetail): Int64;

/// the usage of an Anthropic stream: the usage object of message_start with
// the members of the message_delta usage put over it, name by name
// - the delta carries the final counts (its output_tokens replaces the early
//   one of message_start), the start event alone carries cache_creation and
//   the service tier, region and speed (msg-stream-thinking)
// - either argument may be '' (returns the other); the result is written
//   anew, not byte for byte as the provider wrote it
function LlmUsageMergeAnthropic(const aStartUsage, aDeltaUsage: RawUtf8): RawUtf8;


implementation

uses
  mormot.core.text,
  mormot.core.variants;

const
  // the counts each wire maps into a part, as paths below its usage object
  // (OpenAI Responses: tool_usage.* lies beside usage); every other non-zero
  // count goes to Unrated
  MAPPED_OPENAI_CHAT: array[0..4] of RawUtf8 = (
    'prompt_tokens',
    'completion_tokens',
    'total_tokens',
    'prompt_tokens_details.cached_tokens',
    'completion_tokens_details.reasoning_tokens');
  MAPPED_OPENAI_RESPONSES: array[0..5] of RawUtf8 = (
    'input_tokens',
    'output_tokens',
    'total_tokens',
    'input_tokens_details.cached_tokens',
    'output_tokens_details.reasoning_tokens',
    'tool_usage.web_search.num_requests');
  MAPPED_ANTHROPIC: array[0..8] of RawUtf8 = (
    'input_tokens',
    'cache_creation_input_tokens',
    'cache_read_input_tokens',
    'cache_creation.ephemeral_5m_input_tokens',
    'cache_creation.ephemeral_1h_input_tokens',
    'output_tokens',
    'output_tokens_details.thinking_tokens',
    'server_tool_use.web_search_requests',
    'server_tool_use.web_fetch_requests');

  INPUT_PARTS: TLlmUsageParts = [lupInputUncached, lupInputCacheRead,
    lupInputCacheWrite, lupInputCacheWrite5m, lupInputCacheWrite1h];
  OUTPUT_PARTS: TLlmUsageParts = [lupOutput, lupOutputReasoning];

/// the member aName of aObj when it is an object, else a void read-only one
function Sub(aObj: PDocVariantData; const aName: RawUtf8): PDocVariantData;
var
  i: integer;
begin
  i := aObj^.GetValueIndex(aName);
  if i < 0 then
    result := _Safe(Null)
  else
    result := _Safe(aObj^.Values[i]);
end;

/// true for a JSON number; aIsInt and aInt when it is an integer
function NumberOf(const aValue: variant; out aInt: Int64;
  out aIsInt: boolean): boolean;
begin
  result := true;
  aIsInt := false;
  aInt := 0;
  case TVarData(aValue).VType of
    varByte, varShortInt, varSmallint, varWord, varInteger, varLongWord,
    varInt64:
      begin
        aInt := aValue;
        aIsInt := true;
      end;
    varSingle, varDouble, varCurrency:
      ;
  else
    result := false;
  end;
end;

/// true when aObj reports the count aName; a reported value that is no
// integer >= 0 sets aError (null counts as not reported)
function GetCount(aObj: PDocVariantData; const aName: RawUtf8;
  out aCount: Int64; var aError: RawUtf8): boolean;
var
  i: integer;
  isInt: boolean;
begin
  result := false;
  aCount := 0;
  i := aObj^.GetValueIndex(aName);
  if (i < 0) or VarIsEmptyOrNull(aObj^.Values[i]) then
    exit;
  if not NumberOf(aObj^.Values[i], aCount, isInt) or not isInt or
     (aCount < 0) then
  begin
    if aError = '' then
      aError := FormatUtf8('% is no count', [aName]);
    aCount := 0;
    exit;
  end;
  result := true;
end;

/// put a whole and its reported part into aRest and aPart
function Split(var aUsage: TLlmUsageDetail; aHasWhole: boolean; aWhole: Int64;
  aHasPart: boolean; aPartCount: Int64; aRest, aPart: TLlmUsagePart;
  const aWhat: RawUtf8; var aError: RawUtf8): boolean;
begin
  result := false;
  if aHasPart then
  begin
    aUsage.Count[aPart] := aPartCount;
    include(aUsage.Known, aPart);
  end
  else
    aPartCount := 0;
  if aHasWhole then
  begin
    if aPartCount > aWhole then
    begin
      if aError = '' then
        aError := FormatUtf8('% % is larger than its whole %',
          [aWhat, aPartCount, aWhole]);
      exit;
    end;
    aUsage.Count[aRest] := aWhole - aPartCount;
    include(aUsage.Known, aRest);
  end;
  result := true;
end;

procedure SetCount(var aUsage: TLlmUsageDetail; aPart: TLlmUsagePart;
  aCount: Int64);
begin
  aUsage.Count[aPart] := aCount;
  include(aUsage.Known, aPart);
end;

function IsMapped(const aPath: RawUtf8; const aMapped: array of RawUtf8): boolean;
var
  i: PtrInt;
begin
  result := true;
  for i := 0 to high(aMapped) do
    if aMapped[i] = aPath then
      exit;
  result := false;
end;

/// add every non-zero number below aObj whose path is not mapped
procedure CollectUnrated(aObj: PDocVariantData; const aPrefix: RawUtf8;
  const aMapped: array of RawUtf8; var aUnrated: TDocVariantData);
var
  i: PtrInt;
  path: RawUtf8;
  n: Int64;
  isInt: boolean;
  sub: PDocVariantData;
begin
  for i := 0 to aObj^.Count - 1 do
  begin
    if aObj^.IsObject then
    begin
      if aPrefix = '' then
        path := aObj^.Names[i]
      else
        path := aPrefix + '.' + aObj^.Names[i];
    end
    else
      path := FormatUtf8('%[%]', [aPrefix, i]);
    sub := _Safe(aObj^.Values[i]);
    if sub^.Kind <> dvUndefined then
      CollectUnrated(sub, path, aMapped, aUnrated)
    else if NumberOf(aObj^.Values[i], n, isInt) and not IsMapped(path, aMapped) then
      if (isInt and (n <> 0)) or
         (not isInt and (double(aObj^.Values[i]) <> 0)) then
        aUnrated.AddValue(path, aObj^.Values[i]);
  end;
end;

function MapOpenAI(var aUsage: TLlmUsageDetail; aUsageObj: PDocVariantData;
  const aInput, aCached, aOutput, aReasoning: RawUtf8;
  var aError: RawUtf8): boolean;
var
  hasWhole, hasPart: boolean;
  whole, part: Int64;
begin
  hasWhole := GetCount(aUsageObj, aInput, whole, aError);
  hasPart := GetCount(Sub(aUsageObj, aInput + '_details'), aCached, part, aError);
  result := Split(aUsage, hasWhole, whole, hasPart, part, lupInputUncached,
    lupInputCacheRead, aCached, aError);
  if not result then
    exit;
  hasWhole := GetCount(aUsageObj, aOutput, whole, aError);
  hasPart := GetCount(Sub(aUsageObj, aOutput + '_details'), aReasoning, part,
    aError);
  result := Split(aUsage, hasWhole, whole, hasPart, part, lupOutput,
    lupOutputReasoning, aReasoning, aError);
end;

function MapAnthropic(var aUsage: TLlmUsageDetail; aUsageObj: PDocVariantData;
  var aError: RawUtf8): boolean;
var
  cache: PDocVariantData;
  hasWhole, hasPart, has5m, has1h: boolean;
  whole, part, n5m, n1h: Int64;
begin
  result := false;
  if GetCount(aUsageObj, 'input_tokens', whole, aError) then
    SetCount(aUsage, lupInputUncached, whole);
  if GetCount(aUsageObj, 'cache_read_input_tokens', whole, aError) then
    SetCount(aUsage, lupInputCacheRead, whole);
  // the writes by lifetime (msg-cache-1: cache_creation_input_tokens 10444 =
  // ephemeral_5m_input_tokens 10444); without them only the sum is known
  hasWhole := GetCount(aUsageObj, 'cache_creation_input_tokens', whole, aError);
  cache := Sub(aUsageObj, 'cache_creation');
  has5m := GetCount(cache, 'ephemeral_5m_input_tokens', n5m, aError);
  has1h := GetCount(cache, 'ephemeral_1h_input_tokens', n1h, aError);
  if has5m or has1h then
  begin
    if has5m then
      SetCount(aUsage, lupInputCacheWrite5m, n5m);
    if has1h then
      SetCount(aUsage, lupInputCacheWrite1h, n1h);
    if hasWhole then
      if n5m + n1h > whole then
      begin
        if aError = '' then
          aError := FormatUtf8('cache_creation % is larger than its whole %',
            [n5m + n1h, whole]);
        exit;
      end
      else
        SetCount(aUsage, lupInputCacheWrite, whole - n5m - n1h);
  end
  else if hasWhole then
    SetCount(aUsage, lupInputCacheWrite, whole);
  hasWhole := GetCount(aUsageObj, 'output_tokens', whole, aError);
  hasPart := GetCount(Sub(aUsageObj, 'output_tokens_details'),
    'thinking_tokens', part, aError);
  if not Split(aUsage, hasWhole, whole, hasPart, part, lupOutput,
     lupOutputReasoning, 'thinking_tokens', aError) then
    exit;
  cache := Sub(aUsageObj, 'server_tool_use');
  if GetCount(cache, 'web_search_requests', whole, aError) then
    SetCount(aUsage, lupToolWebSearch, whole);
  if GetCount(cache, 'web_fetch_requests', whole, aError) then
    SetCount(aUsage, lupToolWebFetch, whole);
  aUsage.ServiceTier := aUsageObj^.U['service_tier'];
  aUsage.InferenceGeo := aUsageObj^.U['inference_geo'];
  aUsage.Speed := aUsageObj^.U['speed'];
  result := true;
end;

function LlmUsageFromResponse(aWire: TLlmWire; const aResponseJson: RawUtf8;
  out aUsage: TLlmUsageDetail; aError: PRawUtf8): boolean;
var
  doc, unrated: TDocVariantData;
  usage: PDocVariantData;
  p, e: PUtf8Char;
  n: integer;
  requests: Int64;
  raw, err: RawUtf8;
  ok: boolean;
begin
  result := false;
  Finalize(aUsage);
  FillCharFast(aUsage, SizeOf(aUsage), 0);
  err := '';
  if not LlmJsonIsOneValue(aResponseJson) then
    err := 'the response is no strict JSON value'
  else
  begin
    n := LlmJsonMember(pointer(aResponseJson), 'usage', p, e);
    if n < 0 then
      err := 'the response is no JSON object'
    else if n > 1 then
      err := 'usage is given twice'
    else if n = 1 then
    begin
      while (e > p) and (e[-1] <= ' ') do
        dec(e);
      FastSetString(raw, p, e - p);
      if raw = 'null' then
        raw := ''
      else if p^ <> '{' then
        err := 'usage is no JSON object';
    end;
  end;
  aUsage.Raw := raw;
  if err = '' then
  begin
    doc.InitJson(aResponseJson, JSON_FAST_FLOAT);
    usage := Sub(@doc, 'usage');
    case aWire of
      lwOpenAIChat:
        ok := MapOpenAI(aUsage, usage, 'prompt_tokens', 'cached_tokens',
          'completion_tokens', 'reasoning_tokens', err);
      lwOpenAIResponses:
        begin
          ok := MapOpenAI(aUsage, usage, 'input_tokens', 'cached_tokens',
            'output_tokens', 'reasoning_tokens', err);
          // the tool counts lie beside usage on this wire (responses-basic)
          if ok and GetCount(Sub(Sub(@doc, 'tool_usage'), 'web_search'),
             'num_requests', requests, err) then
            SetCount(aUsage, lupToolWebSearch, requests);
        end;
    else
      ok := MapAnthropic(aUsage, usage, err);
    end;
    if ok and (err = '') then
    begin
      if aWire <> lwAnthropicMessages then
        aUsage.ServiceTier := doc.U['service_tier'];
      unrated.InitFast;
      case aWire of
        lwOpenAIChat:
          CollectUnrated(usage, '', MAPPED_OPENAI_CHAT, unrated);
        lwOpenAIResponses:
          begin
            CollectUnrated(usage, '', MAPPED_OPENAI_RESPONSES, unrated);
            CollectUnrated(Sub(@doc, 'tool_usage'), 'tool_usage',
              MAPPED_OPENAI_RESPONSES, unrated);
          end;
      else
        CollectUnrated(usage, '', MAPPED_ANTHROPIC, unrated);
      end;
      if unrated.Count > 0 then
        aUsage.Unrated := unrated.ToJson;
      result := true;
      exit;
    end;
  end;
  // the numbers contradict each other: keep only what the provider wrote
  Finalize(aUsage);
  FillCharFast(aUsage, SizeOf(aUsage), 0);
  aUsage.Raw := raw;
  if aError <> nil then
    aError^ := err;
end;

function LlmUsageInput(const aUsage: TLlmUsageDetail): Int64;
var
  p: TLlmUsagePart;
begin
  result := 0;
  for p := low(p) to high(p) do
    if (p in INPUT_PARTS) and (p in aUsage.Known) then
      inc(result, aUsage.Count[p]);
end;

function LlmUsageOutput(const aUsage: TLlmUsageDetail): Int64;
var
  p: TLlmUsagePart;
begin
  result := 0;
  for p := low(p) to high(p) do
    if (p in OUTPUT_PARTS) and (p in aUsage.Known) then
      inc(result, aUsage.Count[p]);
end;

function LlmUsageMergeAnthropic(const aStartUsage, aDeltaUsage: RawUtf8): RawUtf8;
var
  start, delta: TDocVariantData;
  i: PtrInt;
begin
  if aDeltaUsage = '' then
    result := aStartUsage
  else if aStartUsage = '' then
    result := aDeltaUsage
  else if not start.InitJson(aStartUsage, JSON_FAST_FLOAT) or
          not start.IsObject or
          not delta.InitJson(aDeltaUsage, JSON_FAST_FLOAT) or
          not delta.IsObject then
    result := aDeltaUsage // the final counts are in the delta
  else
  begin
    for i := 0 to delta.Count - 1 do
      start.AddOrUpdateValue(delta.Names[i], delta.Values[i]);
    result := start.ToJson;
  end;
end;

end.
