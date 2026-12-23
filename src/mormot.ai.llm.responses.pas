/// LandrixAI LLM Client - OpenAI Responses API driver
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - clean-room from the public OpenAI API docs (Responses: create, function
//   calling, structured outputs, reasoning, streaming) as read on 2026-12-23
//   and from the recorded responses of tests/data/llm/openai; no third-party code
unit mormot.ai.llm.responses;

{
  *****************************************************************************

    The Responses wire (POST /responses), used stateless: every request sets
    store:false and carries the whole conversation; nothing is referenced by
    an id the provider keeps.

    - ResponsesRequestJson: a neutral TLlmChatRequest as a Responses request
    - ParseResponsesResponse: a Responses response as a TLlmChatResponse
    - TResponsesSseStream: the events of a streamed response as deltas
    - TResponsesClient: ILlmClient over these, plus the raw path (CreateRaw,
      StreamRaw) that sends and returns bodies unchanged

    Differences to the Chat Completions wire handled here:
    - the conversation is `input`, a list of items: messages, function_call
      and function_call_output items next to each other, not inside a message
    - a tool is flat (type, name, description, parameters); a call is
      answered by its call_id
    - response_format is text.format, with the members of json_schema flat
    - the answer is `output`, a list of items again; a reasoning item carries
      encrypted_content, opaque to the client: the output is kept as written
      (ProviderRaw) and sent back in place of the neutral fields

    What the recordings show, and what rests on the docs alone:
    - recorded: the item shapes of a response, the second turn with the items
      of the first sent back (responses-tool-1/-2), a history written without
      the provider's items (responses-history), status incomplete with its
      reason, the error body; of a stream: text, a reasoning summary,
      function calls, response.completed and response.incomplete as the
      last event (no [DONE] line follows), a refused request answered with
      a JSON error body instead of a stream
    - docs only: a refusal content part, status failed, response.failed
      and an error event inside a stream; a request with content parts
      (input_text, input_image) is not recorded in this repository either

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.text,
  mormot.core.unicode,
  mormot.core.variants,
  mormot.core.json,
  mormot.ai.llm.types,
  mormot.ai.llm.sse,
  mormot.ai.llm;

const
  /// the include value every request carries: the reasoning items come back
  // with their encrypted_content, so a turn can be sent back at store:false
  RESPONSES_INCLUDE_REASONING = 'reasoning.encrypted_content';

/// build a stateless OpenAI Responses request from a neutral request
// - always sets store:false and include:["reasoning.encrypted_content"]
// - an assistant message with ProviderRawKind = lprOpenAIResponsesOutput sends
//   the items of its ProviderRaw byte for byte, in place of Content and
//   ToolCalls, when it is one strict JSON array
// - a system message stays where it is, as a message item of role system
// - Extra is merged last; it cannot replace input, store or the stream mode,
//   and an include of its own gets RESPONSES_INCLUDE_REASONING added
function ResponsesRequestJson(const aRequest: TLlmChatRequest;
  aStream: boolean): RawUtf8;

/// parse a (non-streamed) OpenAI Responses response into the neutral record
// - the output_text parts go to Content, function_call items to ToolCalls
//   (Id = call_id), the reasoning summaries to Reasoning, the output array as
//   written to ProviderRaw
// - raises ELlmClient: lekProtocol when aJson is no response object,
//   lekProvider when it reports an error or status failed
function ParseResponsesResponse(const aJson: RawUtf8): TLlmChatResponse;

/// the OpenAI finish_reason word of a Responses status
// - completed: tool_calls when the output holds a function call, else stop
// - incomplete: length for max_output_tokens, content_filter for
//   content_filter, else stop
// - aRefused (a refusal content part) is content_filter in any case
// - '' for every other status (in_progress, queued, unknown)
function ResponsesFinishWord(const aStatus, aIncompleteReason: RawUtf8;
  aHasToolCalls, aRefused: boolean): RawUtf8;

/// the provider's own stop word of a Responses status: the reason of an
// incomplete response, refusal for a refused one, else the status
function ResponsesStopWord(const aStatus, aIncompleteReason: RawUtf8;
  aRefused: boolean): RawUtf8;

/// what the neutral fields take from the output array of a response
// - used by the parser and by the stream decoder (the output of its terminal
//   event); aToolCalls is trimmed to the function calls found
procedure ResponsesReadOutput(aOutput: PDocVariantData; out aContent,
  aReasoning: RawUtf8; out aToolCalls: TLlmToolCallDynArray;
  out aRefused: boolean);

type
  /// write-only TStream decoding the OpenAI Responses SSE wire
  // - response.output_text.delta -> ContentDelta,
  //   response.reasoning_summary_text.delta -> ReasoningDelta,
  //   response.output_item.added of a function_call -> the start of a tool
  //   call slot, response.function_call_arguments.delta -> its arguments
  // - response.completed and response.incomplete are terminal: the response
  //   object they carry gives the finish reason, the usage and ProviderRaw
  //   (one chunk), then the Done chunk follows
  // - response.failed and an error event end the stream with its StreamError
  //   (docs only: neither could be recorded)
  // - every other event has no neutral field: it reaches OnRawEvent only
  TResponsesSseStream = class(TLlmSseStreamBase)
  protected
    // the output_index of each tool call slot, in the order the calls came
    fCallOutputIndex: TIntegerDynArray;
    // summary parts started so far: a later one is set off by a line feed
    fSummaryParts: integer;
    function CallSlot(aOutputIndex: integer): integer;
    procedure ProcessData(const aEvent, aData: RawUtf8); override;
  end;

  /// OpenAI Responses API client (ILlmClient), stateless
  // - ChatComplete and ChatStream translate the neutral records
  //   (ResponsesRequestJson, ParseResponsesResponse, TResponsesSseStream)
  // - CreateRaw and StreamRaw send a body as it is and give the answer back
  //   as it came, for everything the neutral records do not carry
  TResponsesClient = class(TInterfacedObject, ILlmClient)
  protected
    fConfig: TLlmProviderConfig;
    // a call connected to BaseUrl + '/responses'; returns the request path;
    // sets the bearer header when configured
    function NewCall(const aCancel: ILlmCancel; aStream: boolean;
      const aWhat: RawUtf8; out aPath: RawUtf8): TLlmCall;
  public
    /// create the client for a given provider configuration
    constructor Create(const aConfig: TLlmProviderConfig); reintroduce;
    function ChatComplete(const aRequest: TLlmChatRequest): TLlmChatResponse;
    procedure ChatStream(const aRequest: TLlmChatRequest;
      const aOnDelta: TLlmStreamDeltaEvent);
    function Config: TLlmProviderConfig;
    /// POST aBody unchanged and return the body of the 2xx answer unchanged
    // - nothing is added: the caller writes store, stream and the rest
    // - raises ELlmClient as ChatComplete does (lekHttpStatus for a status
    //   other than 2xx, with the start of the body)
    // - aIdempotencyKey as TLlmChatRequest.IdempotencyKey
    function CreateRaw(const aBody: RawUtf8; const aCancel: ILlmCancel = nil;
      const aIdempotencyKey: RawUtf8 = ''): RawUtf8;
    /// POST aBody unchanged (it must ask for a stream) and hand each SSE event
    // to aOnEvent as it arrives, name and data unchanged
    // - raises ELlmClient as ChatStream does: lekProtocol when the stream
    //   ends without response.completed or response.incomplete, lekProvider
    //   for response.failed or an error event
    procedure StreamRaw(const aBody: RawUtf8; const aOnEvent: TLlmSseRawEvent;
      const aCancel: ILlmCancel = nil; const aIdempotencyKey: RawUtf8 = '');
  end;


implementation

uses
  mormot.core.os, // Random32: the stand-in of the input
  mormot.ai.llm.usage;

{ ************ Request building }

// true when aMsg carries Responses output items to send as they are
function ResponsesRawItems(const aMsg: TLlmMessage): boolean;
begin
  // only one strict JSON array is spliced into the body unparsed: anything
  // else would break the request (or smuggle members into it)
  result := (aMsg.Role = lrAssistant) and
            (aMsg.ProviderRawKind = lprOpenAIResponsesOutput) and
            LlmJsonIsOneValue(aMsg.ProviderRaw) and
            (GotoNextNotSpace(pointer(aMsg.ProviderRaw))^ = '[');
end;

// the items of a strict JSON array as text, without its brackets ('' for [])
function ResponsesArrayInner(const aArray: RawUtf8): RawUtf8;
var
  b, e: PUtf8Char;
begin
  b := GotoNextNotSpace(pointer(aArray));
  e := PUtf8Char(pointer(aArray)) + length(aArray);
  while (e > b) and (e[-1] <= ' ') do
    dec(e);
  // b is at '[' and e just after ']' (ResponsesRawItems checked the array)
  inc(b);
  dec(e);
  while (b < e) and (b^ <= ' ') do
    inc(b);
  while (e > b) and (e[-1] <= ' ') do
    dec(e);
  FastSetString(result, b, e - b);
end;

// append aItem to the comma-separated item list aList
procedure ResponsesAddItem(var aList: RawUtf8; const aItem: RawUtf8);
begin
  if aItem = '' then
    exit;
  if aList <> '' then
    aList := aList + ',';
  aList := aList + aItem;
end;

// the items of one neutral message, as JSON text
function ResponsesMessageItems(const aMsg: TLlmMessage): RawUtf8;
var
  content: variant;
  args: RawUtf8;
  i: PtrInt;
begin
  result := '';
  case aMsg.Role of
    lrSystem:
      ResponsesAddItem(result, _Safe(_ObjFast([
        'role', 'system', 'content', aMsg.Content]))^.ToJson);
    lrUser:
      if length(aMsg.Images) > 0 then
      begin
        // text part (if any), then one input_image per image
        content := _Arr([]);
        if aMsg.Content <> '' then
          _Safe(content)^.AddItem(
            _ObjFast(['type', 'input_text', 'text', aMsg.Content]));
        for i := 0 to high(aMsg.Images) do
          _Safe(content)^.AddItem(_ObjFast([
            'type', 'input_image',
            'image_url', LlmImageDataUri(aMsg.Images[i])]));
        ResponsesAddItem(result, _Safe(_ObjFast([
          'role', 'user', 'content', content]))^.ToJson);
      end
      else
        ResponsesAddItem(result, _Safe(_ObjFast([
          'role', 'user', 'content', aMsg.Content]))^.ToJson);
    lrAssistant:
      if ResponsesRawItems(aMsg) then
        ResponsesAddItem(result, ResponsesArrayInner(aMsg.ProviderRaw))
      else
      begin
        // the text as a message, each call as an item of its own; a call
        // without an id of the provider is accepted (responses-history)
        if (aMsg.Content <> '') or (length(aMsg.ToolCalls) = 0) then
          ResponsesAddItem(result, _Safe(_ObjFast([
            'role', 'assistant', 'content', aMsg.Content]))^.ToJson);
        for i := 0 to high(aMsg.ToolCalls) do
        begin
          // arguments is a string holding JSON on this wire
          args := aMsg.ToolCalls[i].ArgumentsJson;
          if args = '' then
            args := '{}';
          ResponsesAddItem(result, _Safe(_ObjFast([
            'type', 'function_call',
            'call_id', aMsg.ToolCalls[i].Id,
            'name', aMsg.ToolCalls[i].Name,
            'arguments', args]))^.ToJson);
        end;
      end;
    lrTool:
      ResponsesAddItem(result, _Safe(_ObjFast([
        'type', 'function_call_output',
        'call_id', aMsg.ToolCallId,
        'output', aMsg.Content]))^.ToJson);
  end;
end;

// the text.format value of a neutral ResponseFormat (the Chat Completions
// form): the members of json_schema move up beside type; every other object
// (json_object, an already flat json_schema) stays as it is
// - false when aResponseFormat holds no object
function ResponsesTextFormat(const aResponseFormat: RawUtf8;
  out aFormat: variant): boolean;
var
  rfv: variant; // keeps the parsed value alive: rf and js point into it
  rf, js: PDocVariantData;
  i: PtrInt;
begin
  result := false;
  if aResponseFormat = '' then
    exit;
  // a schema is written again below: its floats must stay numbers
  rfv := _JsonFastFloat(aResponseFormat);
  rf := _Safe(rfv);
  if not rf^.IsObject then
    exit;
  js := rf^.O['json_schema'];
  if (rf^.U['type'] = 'json_schema') and js^.IsObject then
  begin
    aFormat := _ObjFast(['type', 'json_schema']);
    for i := 0 to js^.Count - 1 do
      _Safe(aFormat)^.AddValue(js^.Names[i], js^.Values[i]);
  end
  else
    aFormat := rfv;
  result := true;
end;

function ResponsesRequestJson(const aRequest: TLlmChatRequest;
  aStream: boolean): RawUtf8;
var
  body, tools, tool, format: variant;
  incl: PDocVariantData;
  marker, list: RawUtf8;
  i, p: integer;
begin
  list := '';
  for i := 0 to high(aRequest.Messages) do
    ResponsesAddItem(list, ResponsesMessageItems(aRequest.Messages[i]));
  body := _ObjFast(['model', aRequest.Model, 'store', false]);
  if aStream then
    _Safe(body)^.AddValue('stream', true);
  // the reasoning items are sent back with their encrypted_content (the
  // recorded second turn, responses-tool-2); asked for by name, so the client
  // does not depend on what store:false implies
  _Safe(body)^.AddValue('include', _ArrFast([RESPONSES_INCLUDE_REASONING]));
  // a stand-in, replaced by the items written as text: a variant would parse
  // and write the raw items anew, not as the provider wrote them
  marker := FormatUtf8('landrixai-input-%-%', [Random32, Random32]);
  _Safe(body)^.AddValue('input', marker);
  if aRequest.MaxTokens > 0 then
    _Safe(body)^.AddValue('max_output_tokens', aRequest.MaxTokens);
  if aRequest.Temperature >= 0 then
    _Safe(body)^.AddValue('temperature', aRequest.Temperature);
  if length(aRequest.Tools) > 0 then
  begin
    tools := _Arr([]);
    for i := 0 to high(aRequest.Tools) do
    begin
      tool := _ObjFast([
        'type', 'function',
        'name', aRequest.Tools[i].Name,
        'description', aRequest.Tools[i].Description]);
      if aRequest.Tools[i].ParametersJson <> '' then
        // float constants of a schema must stay numbers on the wire
        _Safe(tool)^.AddValue('parameters',
          _JsonFastFloat(aRequest.Tools[i].ParametersJson))
      else
        _Safe(tool)^.AddValue('parameters',
          _ObjFast(['type', 'object', 'properties', _Obj([])]));
      _Safe(tools)^.AddItem(tool);
    end;
    _Safe(body)^.AddValue('tools', tools);
  end;
  if ResponsesTextFormat(aRequest.ResponseFormat, format) then
    _Safe(body)^.AddValue('text', _ObjFast(['format', format]));
  // provider-specific fields (reasoning, tool_choice, ...): AddOrUpdateFrom
  // overwrites a key rather than giving it twice
  if _Safe(aRequest.Extra)^.Count > 0 then
  begin
    _Safe(body)^.AddOrUpdateFrom(aRequest.Extra);
    // not passthrough fields: the transport mode (omitted unless streaming,
    // as without Extra), the stateless use, and the input with its raw items
    if aStream then
      _Safe(body)^.AddOrUpdateValue('stream', true)
    else
      _Safe(body)^.Delete('stream');
    _Safe(body)^.AddOrUpdateValue('store', false);
    _Safe(body)^.AddOrUpdateValue('input', marker);
    // Extra may ask for more in include, but the reasoning items stay in it:
    // without them a turn cannot be sent back
    incl := _Safe(body)^.A['include'];
    if not incl^.IsArray then
      _Safe(body)^.AddOrUpdateValue('include',
        _ArrFast([RESPONSES_INCLUDE_REASONING]))
    else if incl^.SearchItemByValue(
              RawUtf8ToVariant(RESPONSES_INCLUDE_REASONING)) < 0 then
      incl^.AddItem(RawUtf8ToVariant(RESPONSES_INCLUDE_REASONING));
  end;
  result := _Safe(body)^.ToJson;
  marker := '"' + marker + '"';
  p := PosEx(marker, result);
  if (p = 0) or (PosEx(marker, result, p + 1) <> 0) then
    ELlmClient.RaiseKind(lekUnknown, 0, '', true,
      'ResponsesRequestJson: the input could not be placed', []);
  result := copy(result, 1, p - 1) + '[' + list + ']' +
    copy(result, p + length(marker), maxInt);
end;


{ ************ Response parsing }

function ResponsesFinishWord(const aStatus, aIncompleteReason: RawUtf8;
  aHasToolCalls, aRefused: boolean): RawUtf8;
begin
  if aRefused then
    result := 'content_filter'
  else if aStatus = 'completed' then
    if aHasToolCalls then
      result := 'tool_calls'
    else
      result := 'stop'
  else if aStatus = 'incomplete' then
    if aIncompleteReason = 'max_output_tokens' then
      result := 'length'
    else if aIncompleteReason = 'content_filter' then
      result := 'content_filter'
    else
      result := 'stop'
  else
    result := '';
end;

function ResponsesStopWord(const aStatus, aIncompleteReason: RawUtf8;
  aRefused: boolean): RawUtf8;
begin
  if aRefused then
    result := 'refusal'
  else if (aStatus = 'incomplete') and (aIncompleteReason <> '') then
    result := aIncompleteReason
  else
    result := aStatus;
end;

procedure ResponsesReadOutput(aOutput: PDocVariantData; out aContent,
  aReasoning: RawUtf8; out aToolCalls: TLlmToolCallDynArray;
  out aRefused: boolean);
var
  item, parts, part: PDocVariantData;
  it, pt: RawUtf8;
  i, j, n: PtrInt;
begin
  aContent := '';
  aReasoning := '';
  aToolCalls := nil;
  aRefused := false;
  if not aOutput^.IsArray then
    exit;
  // upper bound, trimmed to the calls found
  SetLength(aToolCalls, aOutput^.Count);
  n := 0;
  for i := 0 to aOutput^.Count - 1 do
  begin
    item := aOutput^._[i];
    it := item^.U['type'];
    if it = 'message' then
    begin
      parts := item^.A['content'];
      for j := 0 to parts^.Count - 1 do
      begin
        part := parts^._[j];
        pt := part^.U['type'];
        if pt = 'output_text' then
          aContent := aContent + part^.U['text']
        else if pt = 'refusal' then
          aRefused := true; // docs only; its text stays in Raw
      end;
    end
    else if it = 'function_call' then
    begin
      // the call is answered by its call_id; id names the item itself
      aToolCalls[n].Id := item^.U['call_id'];
      aToolCalls[n].Name := item^.U['name'];
      aToolCalls[n].ArgumentsJson := item^.U['arguments'];
      if aToolCalls[n].ArgumentsJson = '' then
        aToolCalls[n].ArgumentsJson := '{}';
      inc(n);
    end
    else if it = 'reasoning' then
    begin
      // the summary is what there is to read; the reasoning itself is in
      // encrypted_content and only goes back with the item
      parts := item^.A['summary'];
      for j := 0 to parts^.Count - 1 do
      begin
        pt := parts^._[j]^.U['text'];
        if pt <> '' then
          if aReasoning = '' then
            aReasoning := pt
          else
            aReasoning := aReasoning + #10 + pt;
      end;
    end;
    // every other item type (hosted tools) is only in ProviderRaw
  end;
  SetLength(aToolCalls, n);
end;

function ParseResponsesResponse(const aJson: RawUtf8): TLlmChatResponse;
var
  v: variant;
  d, usage: PDocVariantData;
  status, reason, err: RawUtf8;
  refused: boolean;
  rawStart, rawEnd: PUtf8Char;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  // _JsonFastFloat as in the other parsers: nothing of the answer may change
  // its number form on the way into Raw
  v := _JsonFastFloat(aJson);
  d := _Safe(v);
  if not d^.IsObject then
    ELlmClient.RaiseKind(lekProtocol, 0, '', false,
      'ParseResponsesResponse: not a JSON object: %', [LlmEllipsize(aJson)]);
  // a 2xx body can carry an error: the response object has an error member
  // (null on success, so only a populated one counts), status failed too
  err := LlmProviderError(d);
  status := d^.U['status'];
  if (err <> '') or (status = 'failed') then
    ELlmClient.RaiseKind(lekProvider, 0, '', false,
      'ParseResponsesResponse: provider error: % (status %)',
      [LlmEllipsize(err), status]);
  // an ARRAY, not merely a present key: "output":null would leave an empty
  // response behind
  if not d^.A['output']^.IsArray then
    ELlmClient.RaiseKind(lekProtocol, 0, '', false,
      'ParseResponsesResponse: no output array: %', [LlmEllipsize(aJson)]);
  result.Raw := v;
  result.Model := d^.U['model'];
  ResponsesReadOutput(d^.A['output'], result.Content, result.Reasoning,
    result.ToolCalls, refused);
  reason := d^.O['incomplete_details']^.U['reason'];
  result.StopReason := ResponsesStopWord(status, reason, refused);
  result.FinishReason := ToLlmFinishReason(ResponsesFinishWord(status, reason,
    length(result.ToolCalls) > 0, refused));
  // the output array as written, sent back unchanged with the turn: the
  // provider accepts its own items back (responses-tool-2)
  if LlmJsonIsOneValue(aJson) and
     (LlmJsonMember(pointer(aJson), 'output', rawStart, rawEnd) = 1) then
  begin
    while (rawEnd > rawStart) and (rawEnd[-1] <= ' ') do
      dec(rawEnd);
    FastSetString(result.ProviderRaw, rawStart, rawEnd - rawStart);
    result.ProviderRawKind := lprOpenAIResponsesOutput;
  end;
  usage := d^.O['usage'];
  if usage^.Count > 0 then
  begin
    // input_tokens holds the cached part here (responses-cache-2), so it is
    // the OpenAI meaning of PromptTokens already
    LlmUsageFromResponse(lwOpenAIResponses, aJson, result.UsageDetail);
    result.Usage.PromptTokens := usage^.I['input_tokens'];
    result.Usage.CompletionTokens := usage^.I['output_tokens'];
    result.Usage.TotalTokens := usage^.I['total_tokens'];
  end;
end;

{ ************ TResponsesSseStream }

function TResponsesSseStream.CallSlot(aOutputIndex: integer): integer;
var
  i: integer;
begin
  result := -1;
  for i := 0 to high(fCallOutputIndex) do
    if fCallOutputIndex[i] = aOutputIndex then
    begin
      result := i;
      break;
    end;
end;

procedure TResponsesSseStream.ProcessData(const aEvent, aData: RawUtf8);
var
  delta: TLlmStreamDelta;
  v: variant;
  d, item: PDocVariantData;
  etype, respJson: RawUtf8;
  resp: TLlmChatResponse;
  rawStart, rawEnd: PUtf8Char;
  slot: integer;
begin
  Finalize(delta);
  FillCharFast(delta, SizeOf(delta), 0);
  // the JSON "type" decides, not the "event:" line: both carry the same name
  // on this wire, and the type travels with the data it describes
  v := _JsonFastFloat(aData);
  d := _Safe(v);
  if (d^.Count = 0) or (fStreamError <> '') then
    exit; // nothing is reported after the error of the provider
  delta.Raw := v;
  etype := d^.U['type'];
  if etype = 'response.output_text.delta' then
    delta.ContentDelta := d^.U['delta']
  else if etype = 'response.reasoning_summary_part.added' then
  begin
    // the parser joins the summary parts with a line feed: so does the stream
    inc(fSummaryParts);
    if fSummaryParts = 1 then
      exit;
    delta.ReasoningDelta := #10;
  end
  else if etype = 'response.reasoning_summary_text.delta' then
    delta.ReasoningDelta := d^.U['delta']
  else if etype = 'response.output_item.added' then
  begin
    item := d^.O['item'];
    if item^.U['type'] <> 'function_call' then
      exit;
    // the start of a tool call slot: call_id and name are here already
    // (responses-stream-tool), the arguments follow as deltas
    slot := length(fCallOutputIndex);
    SetLength(fCallOutputIndex, slot + 1);
    fCallOutputIndex[slot] := d^.I['output_index'];
    delta.HasToolCall := true;
    delta.ToolCallIndex := slot;
    delta.ToolCallId := item^.U['call_id'];
    delta.ToolCallName := item^.U['name'];
  end
  else if etype = 'response.function_call_arguments.delta' then
  begin
    slot := CallSlot(d^.I['output_index']);
    if slot < 0 then
      exit; // arguments of an item that never started: nothing to add them to
    delta.HasToolCall := true;
    delta.ToolCallIndex := slot;
    delta.ToolCallArgsDelta := d^.U['delta'];
  end
  else if (etype = 'response.completed') or (etype = 'response.incomplete') or
          (etype = 'response.failed') then
  begin
    // the response object as written: its output goes into ProviderRaw
    // byte for byte, which a variant written again would not give
    respJson := '';
    if LlmJsonIsOneValue(aData) and
       (LlmJsonMember(pointer(aData), 'response', rawStart, rawEnd) = 1) then
      FastSetString(respJson, rawStart, rawEnd - rawStart);
    try
      resp := ParseResponsesResponse(respJson);
    except
      on E: ELlmClient do
      begin
        // failed, an error inside it, or no response object at all: the
        // stream ends as an error of the provider, with what it said
        fStreamError := StringToUtf8(E.Message);
        exit;
      end;
    end;
    fDone := true;
    // the outcome first (finish reason and usage, as the last content chunk
    // of the other wires), then the terminal chunk with the turn
    delta.FinishReason := ResponsesFinishWord(d^.O['response']^.U['status'],
      d^.O['response']^.O['incomplete_details']^.U['reason'],
      length(resp.ToolCalls) > 0, resp.StopReason = 'refusal');
    delta.StopReason := resp.StopReason;
    delta.HasUsage := resp.Usage.TotalTokens > 0;
    delta.Usage := resp.Usage;
    delta.UsageDetail := resp.UsageDetail;
    fFinishReason := delta.FinishReason;
    if Assigned(fOnDelta) then
      fOnDelta(delta);
    if Assigned(fOnHalt) and fOnHalt then
      exit; // a cancel in the callback before: nothing more is reported
    Finalize(delta);
    FillCharFast(delta, SizeOf(delta), 0);
    delta.Raw := v;
    delta.Done := true;
    delta.ProviderRaw := resp.ProviderRaw;
    delta.ProviderRawKind := resp.ProviderRawKind;
    if Assigned(fOnDelta) then
      fOnDelta(delta);
    exit;
  end
  else if etype = 'error' then
  begin
    // docs only: {"type":"error","code":..,"message":..}
    fStreamError := d^.U['message'];
    if fStreamError = '' then
      fStreamError := LlmProviderError(d);
    if fStreamError = '' then
      fStreamError := 'error event';
    exit;
  end
  else
    exit; // no neutral field: OnRawEvent has seen it
  fText := fText + delta.ContentDelta;
  if Assigned(fOnDelta) then
    fOnDelta(delta);
end;


{ ************ TResponsesClient }

const
  RESPONSES_JSON_HEADERS: RawUtf8 =
    'Accept: application/json'#13#10'Accept-Encoding: identity';
  // no compression: the body is handed to the decoder chunk by chunk, which
  // a Content-Encoding would not allow
  RESPONSES_SSE_HEADERS: RawUtf8 =
    'Accept: text/event-stream'#13#10'Accept-Encoding: identity';

constructor TResponsesClient.Create(const aConfig: TLlmProviderConfig);
begin
  inherited Create;
  fConfig := aConfig;
end;

function TResponsesClient.Config: TLlmProviderConfig;
begin
  result := fConfig;
end;

function TResponsesClient.NewCall(const aCancel: ILlmCancel; aStream: boolean;
  const aWhat: RawUtf8; out aPath: RawUtf8): TLlmCall;
begin
  result := TLlmCall.Create(fConfig, aCancel, aStream, aWhat);
  try
    result.Connect(LlmUrl(fConfig.BaseUrl, '/responses'), aPath);
    // trim defensively: a stray CR/space in the key (e.g. from a CRLF .env)
    // would inject a bad byte into the Authorization header
    if (fConfig.AuthScheme = lasBearer) and (fConfig.ApiKey <> '') then
      result.Socket.AuthBearer := TrimU(fConfig.ApiKey);
  except
    result.Free; // do not leak the open socket
    raise;
  end;
end;

function TResponsesClient.CreateRaw(const aBody: RawUtf8;
  const aCancel: ILlmCancel; const aIdempotencyKey: RawUtf8): RawUtf8;
var
  call: TLlmCall;
  path, headers: RawUtf8;
begin
  // before connecting: a refused key leaves no socket open
  headers := LlmIdempotencyHeaders(RESPONSES_JSON_HEADERS, fConfig,
    aIdempotencyKey, 'CreateRaw');
  LlmCheckRequestBytes(fConfig, aBody, 'CreateRaw');
  call := NewCall(aCancel, false, 'CreateRaw', path);
  try
    result := LlmCallJson(call, path, headers, aBody);
  finally
    call.Free;
  end;
end;

procedure TResponsesClient.StreamRaw(const aBody: RawUtf8;
  const aOnEvent: TLlmSseRawEvent; const aCancel: ILlmCancel;
  const aIdempotencyKey: RawUtf8);
var
  call: TLlmCall;
  path, headers: RawUtf8;
  sse: TResponsesSseStream;
begin
  headers := LlmIdempotencyHeaders(RESPONSES_SSE_HEADERS, fConfig,
    aIdempotencyKey, 'StreamRaw');
  LlmCheckRequestBytes(fConfig, aBody, 'StreamRaw');
  call := NewCall(aCancel, true, 'StreamRaw', path);
  try
    // the decoder runs without a delta callback: it only watches for the
    // terminal event, the caller gets the events themselves
    sse := TResponsesSseStream.Create(nil);
    sse.OnRawEvent := aOnEvent;
    LlmCallSse(call, path, headers, aBody, sse);
  finally
    call.Free;
  end;
end;

function TResponsesClient.ChatComplete(
  const aRequest: TLlmChatRequest): TLlmChatResponse;
var
  call: TLlmCall;
  path, body, headers: RawUtf8;
begin
  body := ResponsesRequestJson(aRequest, {stream=}false);
  headers := LlmIdempotencyHeaders(RESPONSES_JSON_HEADERS, fConfig,
    aRequest.IdempotencyKey, 'ChatComplete');
  LlmCheckRequestBytes(fConfig, body, 'ChatComplete');
  call := NewCall(aRequest.Cancel, false, 'ChatComplete', path);
  try
    body := LlmCallJson(call, path, headers, body);
  finally
    call.Free;
  end;
  result := ParseResponsesResponse(body);
end;

procedure TResponsesClient.ChatStream(const aRequest: TLlmChatRequest;
  const aOnDelta: TLlmStreamDeltaEvent);
var
  call: TLlmCall;
  path, body, headers: RawUtf8;
begin
  body := ResponsesRequestJson(aRequest, {stream=}true);
  headers := LlmIdempotencyHeaders(RESPONSES_SSE_HEADERS, fConfig,
    aRequest.IdempotencyKey, 'ChatStream');
  LlmCheckRequestBytes(fConfig, body, 'ChatStream');
  call := NewCall(aRequest.Cancel, true, 'ChatStream', path);
  try
    LlmCallSse(call, path, headers, body,
      TResponsesSseStream.Create(aOnDelta));
  finally
    call.Free;
  end;
end;

end.
