/// LandrixAI LLM Client - native Anthropic Messages API driver
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - the OpenAI Chat Completions wire is the suite's lingua franca (mormot.ai.llm);
//   Anthropic speaks a genuinely different wire (Messages API), so it gets a
//   native adapter instead of an OpenAI-compatible shim
// - clean-room from the public Anthropic Messages API docs; no third-party code
unit mormot.ai.llm.anthropic;

{
  *****************************************************************************

    Wire differences handled here vs. the OpenAI driver:
    - `system` is a top-level field, not a message with role=system
    - `max_tokens` is REQUIRED (a default is supplied when the request omits it)
    - tools carry `input_schema` (not function/parameters); the assistant emits
      `tool_use` content blocks and tool results come back as `tool_result`
      blocks inside a user message
    - auth is `x-api-key` + `anthropic-version` headers; a Bearer token only
      when the configuration asks for it (AuthScheme = lasBearer), for an
      endpoint in front of the provider that takes its own key that way
    - streaming SSE is event-typed (message_start / content_block_delta / ...)
      rather than self-contained OpenAI chunks

    TAnthropicClient implements the same ILlmClient contract as TLlmClient, so an
    agent, RAG pipeline or structured-output caller is provider-agnostic. The
    neutral TLlmChatRequest/TLlmChatResponse records are reused unchanged.

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.text,
  mormot.core.buffers,
  mormot.core.variants,
  mormot.core.json,
  mormot.net.sock,
  mormot.net.client,
  mormot.ai.llm.types,
  mormot.ai.llm.sse,
  mormot.ai.llm;

const
  /// Anthropic API version pinned in the `anthropic-version` header
  ANTHROPIC_VERSION = '2023-06-01';

  /// the API version from which this client leaves temperature out
  // - the recording msg-temperature-v2026 shows the 400 under this version;
  //   whether an earlier date refuses it too is not recorded
  ANTHROPIC_VERSION_NO_SAMPLING = '2026-10-21';
  /// `max_tokens` is required by the Messages API; used when the request omits it
  ANTHROPIC_DEFAULT_MAX_TOKENS = 4096;


/// configuration for the Anthropic Messages API (api.anthropic.com)
// - AuthScheme stays lasNone: TAnthropicClient then sends the key as x-api-key;
//   set lasBearer to send it as Authorization: Bearer instead (x-api-key is
//   left out then)
function AnthropicConfig(const aApiKey: RawUtf8;
  const aModel: RawUtf8 = 'claude-opus-4-8'): TLlmProviderConfig;

/// build an Anthropic-wire Messages request from a neutral request
// - system messages are hoisted into the top-level `system` field; tool calls /
//   results are translated into tool_use / tool_result content blocks
// - an assistant message with ProviderRawKind = lprAnthropicContent sends its
//   ProviderRaw as its content, byte for byte (thinking with its signature,
//   server tool blocks), when it is one strict JSON array
// - Extra cannot replace `messages`
// - aApiVersion is the anthropic-version the request goes out with, '' =
//   ANTHROPIC_VERSION: from ANTHROPIC_VERSION_NO_SAMPLING on, temperature is
//   left out, set by the request or by Extra (AnthropicVersionTakesTemperature)
function AnthropicChatRequestJson(const aRequest: TLlmChatRequest;
  aStream: boolean; const aApiVersion: RawUtf8 = ''): RawUtf8;

/// false when this client leaves temperature out for the API version
// - a decision of the client: msg-temperature-v2026 shows the 400 under
//   ANTHROPIC_VERSION_NO_SAMPLING; a later date is taken to refuse it too, an
//   earlier one and anything that is no date keeps the field; '' is
//   ANTHROPIC_VERSION
function AnthropicVersionTakesTemperature(const aApiVersion: RawUtf8): boolean;

/// parse a (non-streamed) Anthropic Messages response into the neutral record
// - concatenates text blocks; maps tool_use blocks to ToolCalls; maps
//   stop_reason to the neutral finish reason (the word itself to StopReason)
// - the thinking text goes to Reasoning, the content array as written to
//   ProviderRaw, container.id to ContainerId
function ParseAnthropicChatResponse(const aJson: RawUtf8): TLlmChatResponse;

/// map an Anthropic stop_reason to the canonical OpenAI finish_reason string
// - so downstream ToLlmFinishReason and string consumers behave identically
function AnthropicStopToOpenAI(const aStop: RawUtf8): RawUtf8;


type
  /// write-only TStream decoding the Anthropic Messages SSE wire
  // - message_start (role; its usage is kept), content_block_start (tool_use
  //   id/name), content_block_delta (text_delta / input_json_delta),
  //   message_delta (stop_reason; the usage, merged with that of
  //   message_start), message_stop (terminal) -> neutral TLlmStreamDelta
  TAnthropicSseStream = class(TLlmSseStreamBase)
  protected
    // fStreamError now lives on the base class: both wires can carry an inband
    // error, and the OpenAI side needed the same treatment
    // the usage object of message_start: message_delta carries the final
    // counts, but not the cache lifetimes nor the service tier
    fStreamStartUsage: RawUtf8;
    // the content blocks of the turn, put together for ProviderRaw
    fBlocks: TDocVariantData;
    // the partial_json of each tool_use block, by block index
    fBlockArgs: TRawUtf8DynArray;
    // a block event this decoder does not know: no ProviderRaw at the end
    fBlocksBroken: boolean;
    fContainerId: RawUtf8;
    // the block at aIndex, nil (and fBlocksBroken) when there is none
    function Block(aIndex: integer): PDocVariantData;
    procedure ProcessData(const aEvent, aData: RawUtf8); override;
  end;

  /// native Anthropic Messages API client (ILlmClient)
  TAnthropicClient = class(TInterfacedObject, ILlmClient)
  protected
    fConfig: TLlmProviderConfig;
    // a call connected to BaseUrl + '/messages'; returns the request path
    function NewCall(const aCancel: ILlmCancel; aStream: boolean;
      const aWhat: RawUtf8; out aPath: RawUtf8): TLlmCall;
    // the key, anthropic-version and Accept header block for a request: the
    // key as x-api-key, with AuthScheme = lasBearer as Authorization: Bearer
    function Headers(aStream: boolean): RawUtf8;
  public
    /// create the client for a given provider configuration
    constructor Create(const aConfig: TLlmProviderConfig); reintroduce;
    function ChatComplete(const aRequest: TLlmChatRequest): TLlmChatResponse;
    procedure ChatStream(const aRequest: TLlmChatRequest;
      const aOnDelta: TLlmStreamDeltaEvent);
    function Config: TLlmProviderConfig;
  end;


implementation

uses
  mormot.core.os,      // Random32: the stand-in of the messages
  mormot.core.unicode, // GotoNextNotSpace
  mormot.ai.llm.usage;

{ ************ Configuration }

function AnthropicConfig(const aApiKey, aModel: RawUtf8): TLlmProviderConfig;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.BaseUrl := 'https://api.anthropic.com/v1';
  result.ApiKey := aApiKey;
  result.AuthScheme := lasNone; // headers are sent explicitly, not as Bearer
  result.DefaultModel := aModel;
end;


{ ************ Request building }

function AnthropicStopToOpenAI(const aStop: RawUtf8): RawUtf8;
begin
  // normalise to the OpenAI vocabulary the neutral types already speak
  if (aStop = 'end_turn') or (aStop = 'stop_sequence') then
    result := 'stop'
  else if aStop = 'max_tokens' then
    result := 'length'
  else if aStop = 'tool_use' then
    result := 'tool_calls'
  else if aStop = 'refusal' then
    result := 'content_filter'
  else if aStop = 'pause_turn' then
    result := 'pause_turn' // ToLlmFinishReason: lfrPauseTurn
  else
    result := ''; // unknown -> not finished; the word stays in StopReason
end;

// one Anthropic image content block from a neutral image attachment
function AnthropicImageBlock(const aImage: TLlmImage): variant;
begin
  // Anthropic wraps the image in a typed `source` (base64 vs url), unlike
  // OpenAI's single image_url field
  if aImage.Source = lisBase64 then
    result := _ObjFast([
      'type', 'image',
      'source', _ObjFast([
        'type', 'base64',
        'media_type', LlmImageMediaType(aImage),
        'data', aImage.Data])])
  else
    result := _ObjFast([
      'type', 'image',
      'source', _ObjFast(['type', 'url', 'url', aImage.Data])]);
end;

// one Anthropic tool_result content block from a neutral lrTool message
function AnthropicToolResultBlock(const aMsg: TLlmMessage): variant;
begin
  result := _ObjFast([
    'type', 'tool_result',
    'tool_use_id', aMsg.ToolCallId,
    'content', aMsg.Content]);
end;

// true when aMsg carries an Anthropic content array to send as it is
function AnthropicRawContent(const aMsg: TLlmMessage): boolean;
begin
  // only one strict JSON array goes into the body unparsed: anything else
  // would break the request (or smuggle members into it)
  result := (aMsg.Role = lrAssistant) and
            (aMsg.ProviderRawKind = lprAnthropicContent) and
            LlmJsonIsOneValue(aMsg.ProviderRaw) and
            (GotoNextNotSpace(pointer(aMsg.ProviderRaw))^ = '[');
end;

// translate one neutral message; system text is hoisted into aSystem, every
// other message is appended to aMessages as an Anthropic message object
// - lrTool is NOT handled here: the caller bundles consecutive tool results
//   into a single user message (see AnthropicChatRequestJson)
procedure AddAnthropicMessage(const aMessages: variant; var aSystem: RawUtf8;
  const aMsg: TLlmMessage);
var
  content, input: variant;
  i: PtrInt;
begin
  case aMsg.Role of
    lrSystem:
      // multiple system turns are concatenated; Anthropic has one `system` field
      if aSystem = '' then
        aSystem := aMsg.Content
      else
        aSystem := aSystem + #10 + aMsg.Content;
    lrUser:
      if length(aMsg.Images) > 0 then
      begin
        // multimodal user turn: text part (if any) + one image block per image
        content := _Arr([]);
        if aMsg.Content <> '' then
          _Safe(content)^.AddItem(
            _ObjFast(['type', 'text', 'text', aMsg.Content]));
        for i := 0 to high(aMsg.Images) do
          _Safe(content)^.AddItem(AnthropicImageBlock(aMsg.Images[i]));
        _Safe(aMessages)^.AddItem(
          _ObjFast(['role', 'user', 'content', content]));
      end
      else
        _Safe(aMessages)^.AddItem(
          _ObjFast(['role', 'user', 'content', aMsg.Content]));
    lrAssistant:
      if length(aMsg.ToolCalls) > 0 then
      begin
        // assistant turn requesting tools: text (if any) + one tool_use per call
        content := _Arr([]);
        if aMsg.Content <> '' then
          _Safe(content)^.AddItem(
            _ObjFast(['type', 'text', 'text', aMsg.Content]));
        for i := 0 to high(aMsg.ToolCalls) do
        begin
          // the model's arguments are a raw JSON object; embed as a real object
          if (aMsg.ToolCalls[i].ArgumentsJson <> '') and
             IsValidJson(aMsg.ToolCalls[i].ArgumentsJson) then
            // _JsonFastFloat: these are the model's OWN arguments going back
            // into the conversation. Parsed with the default, a float it chose
            // returns to it as a string - we would be misquoting the model.
            input := _JsonFastFloat(aMsg.ToolCalls[i].ArgumentsJson)
          else
            input := _Obj([]);
          _Safe(content)^.AddItem(_ObjFast([
            'type', 'tool_use',
            'id', aMsg.ToolCalls[i].Id,
            'name', aMsg.ToolCalls[i].Name,
            'input', input]));
        end;
        _Safe(aMessages)^.AddItem(
          _ObjFast(['role', 'assistant', 'content', content]));
      end
      else
        _Safe(aMessages)^.AddItem(
          _ObjFast(['role', 'assistant', 'content', aMsg.Content]));
  end;
end;

// recursively set additionalProperties:false on every object node of a JSON
// schema (in place). Anthropic requires it on ALL objects - not just the root -
// or it rejects the request with a 400 (stricter than OpenAI, where it is only a
// strict-mode requirement). Walks into each property's schema and into array items.
procedure AnthropicForceClosedObjects(aSchema: PDocVariantData);
var
  i: PtrInt;
  props: PDocVariantData;
begin
  if aSchema = nil then
    exit;
  // detect an object node even when "type" is omitted: a JSON-Schema object may
  // be implied by "properties" alone, so fall back to that marker
  if (aSchema^.U['type'] = 'object') or (aSchema^.GetValueIndex('properties') >= 0) then
  begin
    // FORCE (not just default) additionalProperties:false - a caller-supplied
    // schema with additionalProperties:true would otherwise stay open and be
    // rejected by Anthropic; normalize it instead of failing the request
    aSchema^.AddOrUpdateValue('additionalProperties', false);
    props := aSchema^.O['properties'];
    if props^.IsObject then
      for i := 0 to props^.Count - 1 do
        AnthropicForceClosedObjects(_Safe(props^.Values[i]));
  end
  // likewise treat a node with "items" as an array even without "type":"array"
  else if (aSchema^.U['type'] = 'array') or (aSchema^.GetValueIndex('items') >= 0) then
    // a missing items yields mORMot's fake-void doc (type=''), so this no-ops
    AnthropicForceClosedObjects(aSchema^.O['items']);
end;

// translate the OpenAI-shaped neutral ResponseFormat into Anthropic's
// output_config.format (structured outputs). Anthropic differs from OpenAI here:
// the schema sits DIRECTLY under output_config.format (no name/strict wrapper),
// and there is no json_object mode - so an OpenAI json_schema response_format maps
// to {format:{type:'json_schema',schema:<schema>}}, while a json_object one has no
// wire equivalent and is dropped (the prompt still guides the model). Returns
// false when there is nothing to emit.
// NOTE: a nested-record schema must already be fully expanded by the caller - the
// RTTI generator (mormot.ai.llm.structured) currently emits only flat schemas, the
// same limitation OpenAI strict mode has; this function closes whatever objects it
// is given but does not synthesize missing nested schemas.
function AnthropicOutputConfig(const aResponseFormat: RawUtf8;
  out aOutputConfig: variant): boolean;
var
  rfv, schema: variant; // named locals keep the parsed temporaries alive: rf/js
  rf, js: PDocVariantData; // point INTO rfv, so rfv must outlive their use
begin
  result := false;
  if aResponseFormat = '' then
    exit;
  rfv := _JsonFastFloat(aResponseFormat); // a schema is re-serialized: see below
  rf := _Safe(rfv);
  // only the OpenAI json_schema shape carries a schema Anthropic can enforce
  if rf^.U['type'] <> 'json_schema' then
    exit;
  js := rf^.O['json_schema'];
  if js^.GetValueIndex('schema') < 0 then
    exit;
  // GetValueOrNull copies an independent variant out, so it survives rfv's scope
  schema := js^.GetValueOrNull('schema');
  // Anthropic requires additionalProperties:false on every object of the schema
  AnthropicForceClosedObjects(_Safe(schema));
  aOutputConfig := _ObjFast(['format', _ObjFast([
    'type', 'json_schema',
    'schema', schema])]);
  result := true;
end;

function AnthropicVersionTakesTemperature(const aApiVersion: RawUtf8): boolean;
var
  version: RawUtf8;
begin
  version := TrimU(aApiVersion);
  if version = '' then
    version := ANTHROPIC_VERSION;
  // dates of one length compare as text; anything else is no known version
  result := (length(version) <> length(ANTHROPIC_VERSION_NO_SAMPLING)) or
            (version < ANTHROPIC_VERSION_NO_SAMPLING);
end;

function AnthropicChatRequestJson(const aRequest: TLlmChatRequest;
  aStream: boolean; const aApiVersion: RawUtf8): RawUtf8;
var
  body, messages, tools, tool, content, outputCfg: variant;
  system, marker, list: RawUtf8;
  raws: TRawUtf8DynArray; // per item of messages: its raw content, or ''
  maxTokens, i, p: integer;
begin
  system := '';
  messages := _Arr([]);
  raws := nil;
  i := 0;
  while i <= high(aRequest.Messages) do
    if aRequest.Messages[i].Role = lrTool then
    begin
      // the agent appends one lrTool message per parallel tool call; Anthropic
      // requires ALL tool_result blocks of one turn in a SINGLE user message
      // (separate user messages are rejected) - so coalesce the consecutive run
      content := _Arr([]);
      repeat
        _Safe(content)^.AddItem(AnthropicToolResultBlock(aRequest.Messages[i]));
        inc(i);
      until (i > high(aRequest.Messages)) or
            (aRequest.Messages[i].Role <> lrTool);
      _Safe(messages)^.AddItem(_ObjFast(['role', 'user', 'content', content]));
      SetLength(raws, _Safe(messages)^.Count);
    end
    else
    begin
      if AnthropicRawContent(aRequest.Messages[i]) then
      begin
        // the item stands in for the turn; its content is put in as text below
        _Safe(messages)^.AddItem(_ObjFast(['role', 'assistant']));
        SetLength(raws, _Safe(messages)^.Count);
        raws[high(raws)] := aRequest.Messages[i].ProviderRaw;
      end
      else
      begin
        AddAnthropicMessage(messages, system, aRequest.Messages[i]);
        SetLength(raws, _Safe(messages)^.Count);
      end;
      inc(i);
    end;
  // max_tokens is mandatory on the Messages API
  if aRequest.MaxTokens > 0 then
    maxTokens := aRequest.MaxTokens
  else
    maxTokens := ANTHROPIC_DEFAULT_MAX_TOKENS;
  body := _ObjFast(['model', aRequest.Model, 'max_tokens', maxTokens]);
  if aStream then
    _Safe(body)^.AddValue('stream', true);
  if system <> '' then
    _Safe(body)^.AddValue('system', system);
  // a stand-in, replaced by the messages written as text: a variant would
  // parse and write the raw content anew, not as the provider wrote it
  marker := FormatUtf8('landrixai-messages-%-%', [Random32, Random32]);
  _Safe(body)^.AddValue('messages', marker);
  // the container of an earlier answer (ContainerId): a string is accepted
  // (msg-container-followup)
  if aRequest.ContainerId <> '' then
    _Safe(body)^.AddValue('container', aRequest.ContainerId);
  if aRequest.Temperature >= 0 then
    _Safe(body)^.AddValue('temperature', aRequest.Temperature);
  if length(aRequest.Tools) > 0 then
  begin
    tools := _Arr([]);
    for i := 0 to high(aRequest.Tools) do
    begin
      tool := _ObjFast([
        'name', aRequest.Tools[i].Name,
        'description', aRequest.Tools[i].Description]);
      // Anthropic names the parameter schema `input_schema`; default to an empty
      // object schema so a tool without parameters still validates
      if aRequest.Tools[i].ParametersJson <> '' then
        // float constants in a schema must stay numbers on the wire - the
        // default parser turns the ones it cannot hold into strings
        _Safe(tool)^.AddValue('input_schema',
          _JsonFastFloat(aRequest.Tools[i].ParametersJson))
      else
        _Safe(tool)^.AddValue('input_schema',
          _ObjFast(['type', 'object', 'properties', _Obj([])]));
      _Safe(tools)^.AddItem(tool);
    end;
    _Safe(body)^.AddValue('tools', tools);
  end;
  // structured outputs: a json_schema ResponseFormat becomes output_config.format
  // (Extra may still override the whole output_config below, e.g. to add effort)
  if AnthropicOutputConfig(aRequest.ResponseFormat, outputCfg) then
    _Safe(body)^.AddValue('output_config', outputCfg);
  // merge any provider-specific passthrough (e.g. thinking, tool_choice);
  // AddOrUpdateFrom overwrites rather than duplicating a key
  if _Safe(aRequest.Extra)^.Count > 0 then
  begin
    _Safe(body)^.AddOrUpdateFrom(aRequest.Extra);
    // the transport mode is not a passthrough field - see the OpenAI builder.
    // Here it has to be DELETED for a non-streaming call, not set to false:
    // this wire omits `stream` entirely unless streaming, so writing false
    // would be a second, gratuitous difference from what we send otherwise.
    if aStream then
      _Safe(body)^.AddOrUpdateValue('stream', true)
    else
      _Safe(body)^.Delete('stream');
    // nor are the messages: they carry the raw turns
    _Safe(body)^.AddOrUpdateValue('messages', marker);
  end;
  // after Extra: a temperature from there is refused by the version as well
  if not AnthropicVersionTakesTemperature(aApiVersion) then
    _Safe(body)^.Delete('temperature');
  list := '[';
  for i := 0 to _Safe(messages)^.Count - 1 do
  begin
    if i > 0 then
      list := list + ',';
    if raws[i] <> '' then
      list := list + '{"role":"assistant","content":' + raws[i] + '}'
    else
      list := list + _Safe(_Safe(messages)^.Values[i])^.ToJson;
  end;
  list := list + ']';
  result := _Safe(body)^.ToJson;
  marker := '"' + marker + '"';
  p := PosEx(marker, result);
  if (p = 0) or (PosEx(marker, result, p + 1) <> 0) then
    ELlmClient.RaiseKind(lekUnknown, 0, '', true,
      'AnthropicChatRequestJson: the messages could not be placed', []);
  result := copy(result, 1, p - 1) + list +
    copy(result, p + length(marker), maxInt);
end;


{ ************ Response parsing }

function ParseAnthropicChatResponse(const aJson: RawUtf8): TLlmChatResponse;
var
  v: variant;
  d, content, block, usage: PDocVariantData;
  text, bt, reasoning: RawUtf8;
  i, n: PtrInt;
  rawStart, rawEnd: PUtf8Char;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  // _JsonFastFloat: tool_use blocks are re-serialized below (block^.O['input']
  // -> ArgumentsJson), so a float the model passed would reach the tool as a
  // string if this parsed with the default options
  v := _JsonFastFloat(aJson);
  d := _Safe(v);
  // see ParseOpenAIChatResponse: a 2xx body that is not a message parsed into
  // an empty response and stopped the agent loop silently. Anthropic marks its
  // own error envelope with type:"error", which can arrive with a 2xx from a
  // proxy in front of it.
  if not d^.IsObject then
    ELlmClient.RaiseKind(lekProtocol, 0, '', false,
      'ParseAnthropicChatResponse: not a JSON object: %',
      [LlmEllipsize(aJson)]);
  // this wire marks its error envelope with type:"error"; the payload is read
  // through the shared helper, which judges by value rather than by the mere
  // presence of the key
  if d^.U['type'] = 'error' then
    ELlmClient.RaiseKind(lekProvider, 0, '', false,
      'ParseAnthropicChatResponse: provider error: %',
      [LlmEllipsize(LlmProviderError(d))]);
  // an ARRAY, not merely a present key: `"content":null` passes a presence
  // check and leaves an empty response behind
  if not d^.A['content']^.IsArray then
    ELlmClient.RaiseKind(lekProtocol, 0, '', false,
      'ParseAnthropicChatResponse: no content array: %',
      [LlmEllipsize(aJson)]);
  result.Raw := v;
  result.Model := d^.U['model'];
  content := d^.A['content'];
  // upper-bound the tool-call array to the block count, then trim to the actual
  SetLength(result.ToolCalls, content^.Count);
  text := '';
  reasoning := '';
  n := 0;
  for i := 0 to content^.Count - 1 do
  begin
    block := content^._[i];
    bt := block^.U['type'];
    if bt = 'text' then
      text := text + block^.U['text']
    else if bt = 'thinking' then
      reasoning := reasoning + block^.U['thinking']
    else if bt = 'tool_use' then
    begin
      result.ToolCalls[n].Id := block^.U['id'];
      result.ToolCalls[n].Name := block^.U['name'];
      // re-serialize the input object into the raw JSON the neutral record holds;
      // a missing `input` yields mORMot's void doc whose ToJson is 'null', so
      // fall back to an empty object rather than the literal null
      if block^.O['input']^.IsObject then
        result.ToolCalls[n].ArgumentsJson := block^.O['input']^.ToJson
      else
        result.ToolCalls[n].ArgumentsJson := '{}';
      inc(n);
    end;
    // other block types (redacted thinking, server tools) are only in
    // ProviderRaw
  end;
  SetLength(result.ToolCalls, n);
  result.Content := text;
  result.Reasoning := reasoning;
  result.StopReason := d^.U['stop_reason'];
  result.FinishReason := ToLlmFinishReason(AnthropicStopToOpenAI(result.StopReason));
  // the content array as written, sent back unchanged with the turn: the
  // same content with its thinking signature was accepted back
  // (msg-thinking-tool-followup, sent re-serialized by its recorder)
  if LlmJsonIsOneValue(aJson) and
     (LlmJsonMember(pointer(aJson), 'content', rawStart, rawEnd) = 1) then
  begin
    while (rawEnd > rawStart) and (rawEnd[-1] <= ' ') do
      dec(rawEnd);
    FastSetString(result.ProviderRaw, rawStart, rawEnd - rawStart);
    result.ProviderRawKind := lprAnthropicContent;
  end;
  result.ContainerId := d^.O['container']^.U['id'];
  usage := d^.O['usage'];
  if usage^.Count > 0 then
  begin
    // input_tokens leaves the cache out (msg-cache-2: 12 beside 10444 read
    // from it): the OpenAI meaning of PromptTokens is all the input parts
    if LlmUsageFromResponse(lwAnthropicMessages, aJson, result.UsageDetail) then
      result.Usage.PromptTokens := LlmUsageInput(result.UsageDetail)
    else
      result.Usage.PromptTokens := usage^.I['input_tokens'];
    result.Usage.CompletionTokens := usage^.I['output_tokens'];
    result.Usage.TotalTokens :=
      result.Usage.PromptTokens + result.Usage.CompletionTokens;
  end;
end;


{ ************ TAnthropicSseStream }

function TAnthropicSseStream.Block(aIndex: integer): PDocVariantData;
begin
  if (aIndex >= 0) and (aIndex < fBlocks.Count) then
    result := _Safe(fBlocks.Values[aIndex])
  else
  begin
    result := nil;
    fBlocksBroken := true;
  end;
end;

procedure TAnthropicSseStream.ProcessData(const aEvent, aData: RawUtf8);
var
  delta: TLlmStreamDelta;
  v, mergedDoc: variant;
  d, msg, cb, dd, usage, blk: PDocVariantData;
  etype, dtype, merged: RawUtf8;
  idx: integer;
  emit: boolean;
begin
  Finalize(delta);
  FillCharFast(delta, SizeOf(delta), 0);
  // the JSON "type" decides, not the "event:" line: both carry the same
  // name on this wire, and the type travels with the data it describes
  v := _JsonFastFloat(aData); // foreign JSON: see ParseAnthropicChatResponse
  d := _Safe(v);
  if d^.Count = 0 then
    exit;
  delta.Raw := v;
  etype := d^.U['type'];
  emit := true;
  if etype = 'message_start' then
  begin
    msg := d^.O['message'];
    delta.Role := msg^.U['role'];
    fContainerId := msg^.O['container']^.U['id'];
    // kept for message_delta: its output_tokens here is an early count, the
    // usage is reported once, with the final counts
    usage := msg^.O['usage'];
    if usage^.Count > 0 then
      fStreamStartUsage := usage^.ToJson;
  end
  else if etype = 'content_block_start' then
  begin
    cb := d^.O['content_block'];
    // kept for ProviderRaw: a copy of its own, the deltas complete it
    if d^.I['index'] = fBlocks.Count then
    begin
      if fBlocks.Count = 0 then
        fBlocks.InitArray([], JSON_FAST_FLOAT);
      fBlocks.AddItem(_JsonFastFloat(cb^.ToJson));
      SetLength(fBlockArgs, fBlocks.Count);
    end
    else
      fBlocksBroken := true;
    if cb^.U['type'] = 'tool_use' then
    begin
      // start of a tool-call slot: id + name arrive here, args stream as deltas
      delta.HasToolCall := true;
      delta.ToolCallIndex := d^.I['index'];
      delta.ToolCallId := cb^.U['id'];
      delta.ToolCallName := cb^.U['name'];
    end
    else
      emit := false; // text block start carries nothing incremental
  end
  else if etype = 'content_block_delta' then
  begin
    dd := d^.O['delta'];
    dtype := dd^.U['type'];
    idx := d^.I['index'];
    blk := Block(idx);
    if dtype = 'text_delta' then
    begin
      delta.ContentDelta := dd^.U['text'];
      if blk <> nil then
        blk^.U['text'] := blk^.U['text'] + delta.ContentDelta;
    end
    else if dtype = 'thinking_delta' then
    begin
      delta.ReasoningDelta := dd^.U['thinking'];
      if blk <> nil then
        blk^.U['thinking'] := blk^.U['thinking'] + delta.ReasoningDelta;
    end
    else if dtype = 'signature_delta' then
    begin
      emit := false;
      if blk <> nil then
        blk^.U['signature'] := blk^.U['signature'] + dd^.U['signature'];
    end
    else if dtype = 'input_json_delta' then
    begin
      // the input of a server tool streams the same way (server_tool_use in
      // msg-stream-web-search): only a tool_use block is a call for the client
      if (blk <> nil) and (blk^.U['type'] = 'tool_use') then
      begin
        delta.HasToolCall := true;
        delta.ToolCallIndex := idx;
        delta.ToolCallArgsDelta := dd^.U['partial_json'];
      end
      else
        emit := false;
      if blk <> nil then
        fBlockArgs[idx] := fBlockArgs[idx] + dd^.U['partial_json'];
    end
    else
    begin
      emit := false;
      fBlocksBroken := true; // a block this decoder cannot put together
    end;
  end
  else if etype = 'content_block_stop' then
  begin
    emit := false;
    idx := d^.I['index'];
    blk := Block(idx);
    if (blk <> nil) and (fBlockArgs[idx] <> '') then
      if LlmJsonIsOneValue(fBlockArgs[idx]) then
        blk^.AddOrUpdateValue('input',
          _JsonFastFloat(fBlockArgs[idx]))
      else
        fBlocksBroken := true;
  end
  else if etype = 'message_delta' then
  begin
    dd := d^.O['delta'];
    delta.StopReason := dd^.U['stop_reason'];
    delta.FinishReason := AnthropicStopToOpenAI(delta.StopReason);
    if dd^.O['container']^.U['id'] <> '' then
      fContainerId := dd^.O['container']^.U['id'];
    delta.ContainerId := fContainerId;
    usage := d^.O['usage'];
    if usage^.Count > 0 then
    begin
      // the delta's counts over those of message_start, name by name
      merged := LlmUsageMergeAnthropic(fStreamStartUsage, usage^.ToJson);
      delta.HasUsage := true;
      if LlmUsageFromResponse(lwAnthropicMessages,
           '{"usage":' + merged + '}', delta.UsageDetail) then
        delta.Usage.PromptTokens := LlmUsageInput(delta.UsageDetail)
      else
      begin
        mergedDoc := _JsonFast(merged);
        delta.Usage.PromptTokens := _Safe(mergedDoc)^.I['input_tokens'];
      end;
      delta.Usage.CompletionTokens := usage^.I['output_tokens'];
      delta.Usage.TotalTokens :=
        delta.Usage.PromptTokens + delta.Usage.CompletionTokens;
    end;
  end
  else if etype = 'message_stop' then
  begin
    fDone := true;
    delta.Done := true;
    if not fBlocksBroken and (fBlocks.Count > 0) then
    begin
      delta.ProviderRaw := fBlocks.ToJson;
      delta.ProviderRawKind := lprAnthropicContent;
    end;
  end
  else if etype = 'error' then
  begin
    // Anthropic streams a server-side error inband (HTTP 200, e.g.
    // overloaded_error) - capture it and end the stream so ChatStream can raise
    // rather than hand back a silently truncated answer
    fStreamError := d^.O['error']^.U['message'];
    if fStreamError = '' then
      fStreamError := aData;
    fDone := true;
    delta.Done := true;
  end
  else
    emit := false; // ping / content_block_stop: nothing to project

  if not emit then
    exit;
  fText := fText + delta.ContentDelta;
  if delta.FinishReason <> '' then
    fFinishReason := delta.FinishReason;
  if Assigned(fOnDelta) then
    fOnDelta(delta);
end;


{ ************ TAnthropicClient }

constructor TAnthropicClient.Create(const aConfig: TLlmProviderConfig);
begin
  inherited Create;
  fConfig := aConfig;
end;

function TAnthropicClient.Config: TLlmProviderConfig;
begin
  result := fConfig;
end;

function TAnthropicClient.NewCall(const aCancel: ILlmCancel; aStream: boolean;
  const aWhat: RawUtf8; out aPath: RawUtf8): TLlmCall;
begin
  result := TLlmCall.Create(fConfig, aCancel, aStream, aWhat);
  try
    result.Connect(LlmUrl(fConfig.BaseUrl, '/messages'), aPath);
  except
    result.Free; // do not leak the open socket
    raise;
  end;
end;

function TAnthropicClient.Headers(aStream: boolean): RawUtf8;
var
  accept, version: RawUtf8;
begin
  version := TrimU(fConfig.ApiVersion);
  if version = '' then
    version := ANTHROPIC_VERSION;
  if aStream then
    accept := 'Accept: text/event-stream'
  else
    accept := 'Accept: application/json';
  // trim the key defensively: a stray CR (e.g. from a CRLF .env) would inject a
  // bad byte into the header
  result := accept + #13#10 +
    'Accept-Encoding: identity'#13#10 +
    'anthropic-version: ' + version + #13#10;
  if fConfig.AuthScheme = lasBearer then
    result := result + 'Authorization: Bearer ' + TrimU(fConfig.ApiKey)
  else
    result := result + 'x-api-key: ' + TrimU(fConfig.ApiKey);
end;

function TAnthropicClient.ChatComplete(
  const aRequest: TLlmChatRequest): TLlmChatResponse;
var
  call: TLlmCall;
  path, body, head: RawUtf8;
begin
  body := AnthropicChatRequestJson(aRequest, {stream=}false, fConfig.ApiVersion);
  // before connecting: a refused key leaves no socket open
  head := LlmIdempotencyHeaders(Headers({stream=}false), fConfig,
    aRequest.IdempotencyKey, 'ChatComplete');
  call := NewCall(aRequest.Cancel, false, 'ChatComplete', path);
  try
    body := LlmCallJson(call, path, head, body);
  finally
    call.Free;
  end;
  result := ParseAnthropicChatResponse(body);
end;

procedure TAnthropicClient.ChatStream(const aRequest: TLlmChatRequest;
  const aOnDelta: TLlmStreamDeltaEvent);
var
  call: TLlmCall;
  path, body, head: RawUtf8;
begin
  body := AnthropicChatRequestJson(aRequest, {stream=}true, fConfig.ApiVersion);
  head := LlmIdempotencyHeaders(Headers({stream=}true), fConfig,
    aRequest.IdempotencyKey, 'ChatStream');
  call := NewCall(aRequest.Cancel, true, 'ChatStream', path);
  try
    LlmCallSse(call, path, head, body,
      TAnthropicSseStream.Create(aOnDelta));
  finally
    call.Free;
  end;
end;

end.
