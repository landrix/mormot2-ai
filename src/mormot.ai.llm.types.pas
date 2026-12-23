/// LandrixAI LLM Client - provider-neutral domain types
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - clean-room implementation from public provider API docs (OpenAI/Ollama);
//   no third-party code
// - the OpenAI Chat Completions schema is the canonical wire format: LiteLLM and
//   Ollama expose an OpenAI-compatible endpoint, so one mapping covers all three
unit mormot.ai.llm.types;

{
  *****************************************************************************

    - Roles, finish reasons, usage accounting (summed and per part)
    - Messages, tool definitions and tool calls
    - ILlmCancel: the cancellation token of a request
    - Chat request / response and the streaming delta record

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  mormot.core.base,
  mormot.core.os,
  mormot.core.variants;


{ ************ Core Enumerations }

type
  /// the author of a chat message (OpenAI roles)
  TLlmRole = (
    lrSystem,
    lrUser,
    lrAssistant,
    lrTool);

  /// why the model stopped generating (OpenAI finish_reason)
  // - lfrNone = not finished yet (e.g. mid-stream) or unknown; the
  //   provider's own word is in StopReason
  // - lfrPauseTurn: Anthropic pause_turn; TLlmAgent sends the turn back and
  //   asks again
  TLlmFinishReason = (
    lfrNone,
    lfrStop,
    lfrLength,
    lfrToolCalls,
    lfrContentFilter,
    lfrPauseTurn);

  /// what a ProviderRaw field holds
  TLlmProviderRawKind = (
    /// nothing
    lprNone,
    /// the content array of an Anthropic Messages response
    lprAnthropicContent,
    /// the output array of an OpenAI Responses response
    lprOpenAIResponsesOutput);


{ ************ Token Usage }

  /// token accounting reported by the provider
  TLlmUsage = record
    PromptTokens: integer;
    CompletionTokens: integer;
    TotalTokens: integer;
  end;

  /// the disjoint parts of the usage of one call: their sum is all it counted
  // - input and output tokens, except the two tool parts, which count requests
  TLlmUsagePart = (
    /// input not reported as read from a cache or written to one - all of
    // it when the provider reports no cache counts
    lupInputUncached,
    /// input read from the provider's prompt cache
    lupInputCacheRead,
    /// input written to the cache, its lifetime not reported
    lupInputCacheWrite,
    /// input written to the cache for five minutes (Anthropic)
    lupInputCacheWrite5m,
    /// input written to the cache for one hour (Anthropic)
    lupInputCacheWrite1h,
    /// output not reported as reasoning - all of it when the provider
    // reports no reasoning count
    lupOutput,
    /// the reasoning (thinking) part of the output
    lupOutputReasoning,
    /// web search requests of a server tool (not tokens)
    lupToolWebSearch,
    /// web fetch requests of a server tool (not tokens)
    lupToolWebFetch);
  TLlmUsageParts = set of TLlmUsagePart;

  /// the wire format of a provider response, for LlmUsageFromResponse
  TLlmWire = (
    lwOpenAIChat,
    lwOpenAIResponses,
    lwAnthropicMessages);

  /// the usage of one call, per part and as the provider reported it
  // - filled by LlmUsageFromResponse (mormot.ai.llm.usage)
  TLlmUsageDetail = record
    /// the count of each part; only meaningful for the parts in Known
    Count: array[TLlmUsagePart] of Int64;
    /// the parts the provider reported: a reported 0 is known, a part the
    // response does not mention is not (e.g. no cache details from a shim)
    Known: TLlmUsageParts;
    /// as reported, '' when absent
    ServiceTier: RawUtf8;
    InferenceGeo: RawUtf8;
    Speed: RawUtf8;
    /// the non-zero counts this record does not map, as a JSON object of
    // their paths ('' when there are none): look at them before pricing
    Unrated: RawUtf8;
    /// the provider's usage object as it was written ('' when absent); on the
    // Anthropic stream the start and delta usage merged (LlmUsageMergeAnthropic),
    // written anew
    Raw: RawUtf8;
  end;

  /// a single embedding vector (float32, as returned by the provider/model)
  TLlmEmbedding = TSingleDynArray;
  /// one embedding vector per input text
  TLlmEmbeddingDynArray = array of TLlmEmbedding;


{ ************ Tools and Messages }

  /// a single function/tool call requested by the assistant
  TLlmToolCall = record
    /// provider-assigned id, echoed back when answering with role=tool
    Id: RawUtf8;
    /// the function name to invoke
    Name: RawUtf8;
    /// the call arguments, as a raw JSON object string
    ArgumentsJson: RawUtf8;
  end;
  TLlmToolCallDynArray = array of TLlmToolCall;

  /// how an image attachment is supplied to the model
  TLlmImageSource = (
    lisBase64,
    lisUrl);

  /// one image attachment for a multimodal (vision) message
  TLlmImage = record
    /// base64 inline data, or a URL the provider fetches
    Source: TLlmImageSource;
    /// MIME type for lisBase64 (e.g. 'image/png'); ignored for lisUrl
    MediaType: RawUtf8;
    /// the base64 payload (no 'data:' prefix) for lisBase64, or the URL for lisUrl
    Data: RawUtf8;
  end;
  TLlmImageDynArray = array of TLlmImage;

  /// one entry of the chat conversation
  TLlmMessage = record
    Role: TLlmRole;
    /// the textual content (may be '' for an assistant message that only calls tools)
    Content: RawUtf8;
    /// optional participant/tool name
    Name: RawUtf8;
    /// for Role=lrTool: which assistant tool call this message answers
    ToolCallId: RawUtf8;
    /// for Role=lrAssistant: the tool calls the model requested
    ToolCalls: TLlmToolCallDynArray;
    /// optional image attachments (vision/multimodal)
    // - when present the wire serializes Content + these as a content-parts array
    //   (OpenAI image_url / Anthropic image source); usually on a user message
    Images: TLlmImageDynArray;
    /// for Role=lrAssistant: the reasoning the model wrote before this turn
    // - what TLlmChatResponse.Reasoning returned; TLlmAgent copies it here so
    //   a local chat template can give it back to the model (gpt-oss: the
    //   analysis before a tool call, Qwen3: the <think> block of the turns
    //   after the last user query) - '' means none
    // - the OpenAI wire sends it back, as TLlmProviderConfig.ReasoningField
    //   (reasoning_content: DeepSeek requires it in later requests with tools,
    //   vLLM gives it to the template; Ollama: reasoning); the Anthropic wire
    //   does not (a thinking block needs its signature): it sends ProviderRaw
    Reasoning: RawUtf8;
    /// for Role=lrAssistant: the turn in the provider's own form, as the
    // response gave it (TLlmChatResponse.ProviderRaw)
    // - the wire of the same kind sends it back as it is, in place of
    //   Content and ToolCalls (Anthropic: thinking with its signature, server
    //   tool blocks); every other wire ignores it
    ProviderRaw: RawUtf8;
    ProviderRawKind: TLlmProviderRawKind;
  end;
  TLlmMessageDynArray = array of TLlmMessage;

  /// a tool/function the model is allowed to call
  TLlmTool = record
    Name: RawUtf8;
    Description: RawUtf8;
    /// the parameter JSON-Schema object, as a raw JSON string
    // - matches what mormot.ai.mcp generates per RTTI from a tool record, so an
    //   agent can expose MCP tools to the model without re-describing them
    ParametersJson: RawUtf8;
  end;
  TLlmToolDynArray = array of TLlmTool;


{ ************ Cancellation }

  /// fired once when an ILlmCancel is cancelled, on the thread that cancels
  // - runs while the token holds its lock: keep it short, and never wait in it
  //   for a thread that may itself call the token
  TOnLlmCancel = procedure of object;

  /// a cancellation token, shared between a running request and whoever may
  // want to stop it
  // - Cancel can come from any thread, also from inside a stream callback of
  //   the request; it sticks: a cancelled token stays cancelled
  // - a client subscribes while its request runs, so a blocking read is
  //   woken at once instead of at the next timeout
  // - a token can serve several requests; NewLlmCancel creates one
  ILlmCancel = interface
    ['{1FCFE6C4-9AA9-4836-95D8-17C24916FFF6}']
    /// stop every request using this token; does nothing the second time
    procedure Cancel;
    /// true once Cancel was called
    function Cancelled: boolean;
    /// call aOnCancel when Cancel comes
    // - returns false, and registers nothing, when the token is cancelled
    //   already: the caller must then stop on its own
    function Subscribe(const aOnCancel: TOnLlmCancel): boolean;
    /// stop calling aOnCancel; once this returns, it is not running either
    procedure Unsubscribe(const aOnCancel: TOnLlmCancel);
  end;

  /// the ILlmCancel implementation of NewLlmCancel
  TLlmCancel = class(TInterfacedObject, ILlmCancel)
  protected
    fLock: TOSLock; // reentrant: a callback may ask the token again
    fCancelled: boolean;
    fSubscribers: array of TMethod;
    fCount: integer;
  public
    constructor Create;
    destructor Destroy; override;
    procedure Cancel;
    function Cancelled: boolean;
    function Subscribe(const aOnCancel: TOnLlmCancel): boolean;
    procedure Unsubscribe(const aOnCancel: TOnLlmCancel);
  end;


{ ************ Chat Request and Response }

  /// a chat completion request (OpenAI-wire neutral)
  TLlmChatRequest = record
    Model: RawUtf8;
    Messages: TLlmMessageDynArray;
    Tools: TLlmToolDynArray;
    /// sampling temperature; a negative value means "omit / provider default"
    Temperature: double;
    /// response token cap; <= 0 means "omit / provider default"
    MaxTokens: integer;
    // NO `Stream` field: the transport mode is decided by which method the
    // caller invokes (ChatComplete vs. ChatStream), and a second, ignored
    // switch on the request was a trap - it read like it worked. Extra.stream
    // is not a way in either; both builders re-set the mode after merging.
    /// optional response_format value as raw JSON (e.g. '{"type":"json_object"}'
    // or a json_schema object); '' omits it - see mormot.ai.llm.structured
    ResponseFormat: RawUtf8;
    /// optional provider-specific fields merged verbatim into the request body
    Extra: variant;
    /// the container of an earlier response (TLlmChatResponse.ContainerId),
    // '' = none; the Anthropic wire sends it as container, the others ignore it
    ContainerId: RawUtf8;
    /// optional cancellation token (NewLlmCancel); nil = cannot be cancelled
    // - a cancelled request raises ELlmClient with Kind = lekCancelled
    Cancel: ILlmCancel;
    /// optional value of an Idempotency-Key request header, '' = none
    // - for an endpoint that books a call by this key (a billing gateway in
    //   front of the provider): a caller that repeats a call by itself gives
    //   both attempts the same key
    // - 1 to 200 characters of A-Z a-z 0-9 . _ : - (LlmIdempotencyKeyValid);
    //   any other value fails the call before it is sent
    // - the wire clients send it; see TLlmProviderConfig.AutoIdempotencyKey
    //   for a key made per call
    IdempotencyKey: RawUtf8;
  end;

  /// a complete (non-streamed) chat completion response
  TLlmChatResponse = record
    Content: RawUtf8;
    ToolCalls: TLlmToolCallDynArray;
    FinishReason: TLlmFinishReason;
    /// the provider's own stop word (finish_reason, stop_reason), '' = none
    StopReason: RawUtf8;
    Usage: TLlmUsage;
    /// the usage per part (mormot.ai.llm.usage); Known = [] when the wire
    // reported none, and from the native client
    UsageDetail: TLlmUsageDetail;
    Model: RawUtf8;
    /// the reasoning of a thinking model, '' when there is none
    // - the native client fills it, the OpenAI wire reads message
    //   reasoning_content (vLLM, DeepSeek) or reasoning (newer vLLM, Ollama,
    //   OpenRouter), the Anthropic wire the text of its thinking blocks
    Reasoning: RawUtf8;
    /// the turn in the provider's own form, to be sent back unchanged as
    // TLlmMessage.ProviderRaw - '' when the wire has none
    // - Anthropic: the content array as written (thinking with signature,
    //   server tool blocks and all)
    ProviderRaw: RawUtf8;
    ProviderRawKind: TLlmProviderRawKind;
    /// the container the provider ran server tools in, '' = none
    // (Anthropic container.id)
    ContainerId: RawUtf8;
    /// the full provider payload, for fields not projected above
    Raw: variant;
  end;

  /// one incremental chunk of a streamed chat completion
  // - emitted once per SSE "data:" event by TLlmSseStream
  TLlmStreamDelta = record
    /// the text fragment added by this chunk (may be '')
    ContentDelta: RawUtf8;
    /// the reasoning fragment added by this chunk (may be '') - see
    // TLlmChatResponse.Reasoning for where it comes from
    ReasoningDelta: RawUtf8;
    /// the role, usually only present on the first chunk ('assistant')
    Role: RawUtf8;
    /// non-empty on the final content chunk ('stop'/'length'/'tool_calls'/...)
    FinishReason: RawUtf8;
    /// with FinishReason: the provider's own stop word
    StopReason: RawUtf8;
    /// set when this chunk carries a streamed tool-call fragment
    HasToolCall: boolean;
    /// the tool-call slot this fragment belongs to (multiple calls interleave)
    ToolCallIndex: integer;
    /// the tool-call id (present on the first fragment of a slot)
    ToolCallId: RawUtf8;
    /// the function name (present on the first fragment of a slot)
    ToolCallName: RawUtf8;
    /// the incremental fragment of the JSON arguments string
    ToolCallArgsDelta: RawUtf8;
    /// set when this chunk carries usage accounting (final chunk)
    HasUsage: boolean;
    Usage: TLlmUsage;
    /// the usage per part, on the chunk with HasUsage - see
    // TLlmChatResponse.UsageDetail
    UsageDetail: TLlmUsageDetail;
    /// set on the terminal chunk (OpenAI "[DONE]", Anthropic message_stop);
    // it carries no text, but may carry ProviderRaw
    Done: boolean;
    /// on the Done chunk: the whole turn, as TLlmChatResponse.ProviderRaw
    // (Anthropic: put together from the blocks of the stream, '' when a block
    // had a delta this unit does not know - better none than a wrong one)
    ProviderRaw: RawUtf8;
    ProviderRawKind: TLlmProviderRawKind;
    /// as TLlmChatResponse.ContainerId, on the chunk that reports it
    ContainerId: RawUtf8;
    /// the full chunk payload, for fields not projected above
    Raw: variant;
  end;


{ ************ Helpers }

/// map an OpenAI role string to TLlmRole (defaults to lrUser)
function ToLlmRole(const aText: RawUtf8): TLlmRole;

/// the OpenAI role string for a TLlmRole
function LlmRoleText(aRole: TLlmRole): RawUtf8;

/// map an OpenAI finish_reason string to TLlmFinishReason
function ToLlmFinishReason(const aText: RawUtf8): TLlmFinishReason;

/// initialize a chat request with sensible "omit" defaults
// - Temperature = -1 (omit), MaxTokens = 0 (omit), Stream = false
function LlmChatRequest(const aModel: RawUtf8;
  const aMessages: TLlmMessageDynArray): TLlmChatRequest;

/// a new cancellation token for TLlmChatRequest.Cancel
function NewLlmCancel: ILlmCancel;

/// true when aKey may be sent as an Idempotency-Key: 1 to 200 characters of
// A-Z a-z 0-9 . _ : -
function LlmIdempotencyKeyValid(const aKey: RawUtf8): boolean;

/// build a single chat message
function LlmMessage(aRole: TLlmRole; const aContent: RawUtf8): TLlmMessage;

/// build a base64 image attachment (aMediaType e.g. 'image/png')
function LlmImageBase64(const aMediaType, aBase64: RawUtf8): TLlmImage;

/// build a URL image attachment (the provider fetches it)
function LlmImageUrl(const aUrl: RawUtf8): TLlmImage;

/// build a multimodal message: text content + image attachments
function LlmImageMessage(aRole: TLlmRole; const aContent: RawUtf8;
  const aImages: TLlmImageDynArray): TLlmMessage;

/// the OpenAI image_url value: a 'data:' URI for base64, or the URL as-is
function LlmImageDataUri(const aImage: TLlmImage): RawUtf8;

/// the effective MIME type of a base64 image: its MediaType, or a sensible
// default when left empty - so a wire that requires it (Anthropic) stays valid
function LlmImageMediaType(const aImage: TLlmImage): RawUtf8;


/// a short excerpt of an unexpected response body, for an exception message
// - the body can be a megabyte of proxy HTML, and it is untrusted input:
//   quoting all of it into an exception helps nobody and fills the log
// - truncates on a codepoint boundary, so the excerpt stays valid UTF-8
function LlmEllipsize(const aText: RawUtf8): RawUtf8;

/// the message of a provider error object, or '' when there is none
// - a 2xx body, and every single stream chunk, can carry a provider error
//   that the HTTP status check cannot see. But the KEY alone means nothing:
//   a server built around a fixed response struct (Go, Rust, anything
//   statically typed) serializes "error":null on success, so presence is no
//   evidence - only a populated object or a non-empty string is
// - lives here rather than in mormot.ai.llm because the SSE unit needs it
//   too, and that one sits below the client
function LlmProviderError(aDoc: PDocVariantData): RawUtf8;

/// the reasoning text of an OpenAI-wire message or stream delta object
// - reasoning_content (vLLM, DeepSeek), else - when it is absent, null or
//   empty - reasoning (newer vLLM, Ollama, OpenRouter); only a string counts
// - lives here for the same reason as LlmProviderError
function LlmReasoningOf(aMsg: PDocVariantData): RawUtf8;

const
  /// the objects and arrays LlmJsonStrictEnd takes nested in each other
  LLM_JSON_MAX_DEPTH = 256;
  /// the nesting of a response_format value around a schema of
  // LLM_JSON_MAX_DEPTH (two objects: the format and its json_schema)
  LLM_JSON_FORMAT_DEPTH = LLM_JSON_MAX_DEPTH + 2;

/// the end of the JSON string at p (its opening quote), just after its closing
// quote; nil when p is no strict JSON string: a control character in it, an
// escape other than the JSON ones, a \u without four hex digits, bytes that
// are no strict UTF-8 (an overlong form, an encoded surrogate, beyond U+10FFFF)
function LlmJsonStringEnd(p: PUtf8Char): PUtf8Char;

/// the end of the one strict JSON value (RFC 8259) at p and of the whitespace
// after it; nil when the text there is none
// - whitespace is only space, TAB, LF and CR; numbers as the RFC writes them;
//   a comma between all items and members, none after the last; strings as
//   LlmJsonStringEnd; up to aMaxDepth nested objects and arrays (at most
//   LLM_JSON_FORMAT_DEPTH)
// - a #0 ends the text (it is valid nowhere in a value)
// - checks the syntax and the strings, not a name given twice
function LlmJsonStrictEnd(p: PUtf8Char;
  aMaxDepth: integer = LLM_JSON_MAX_DEPTH): PUtf8Char;

/// true when aJson is one strict JSON value (LlmJsonStrictEnd) with only
// whitespace around it, up to its length - a #0 inside the text refuses it
function LlmJsonIsOneValue(const aJson: RawUtf8;
  aMaxDepth: integer = LLM_JSON_MAX_DEPTH): boolean;

/// the member aName of the JSON object at aJson, its value as written
// - the names are compared decoded and exactly (no case folding): a name
//   written with escapes is found as the one it means
// - returns how many members carry the name (the caller decides about a name
//   given twice) and the text of the first one's value in aValue..aValueEnd
//   (with the whitespace after it),
//   -1 when aJson holds no JSON object (the text after it is not looked at)
// - the value is left as written: a number read into a double may change
//   (1.00000000000000001 is 1 as a double)
// - check the text with LlmJsonIsOneValue first: the walk itself is not
//   strict about what lies between the members
function LlmJsonMember(aJson: PUtf8Char; const aName: RawUtf8;
  out aValue, aValueEnd: PUtf8Char): integer;


implementation

uses
  mormot.core.text,
  mormot.core.unicode; // Utf8TruncatedLength: cut excerpts on a codepoint

const
  /// fallback MIME for a base64 image whose MediaType was left empty
  LLM_DEFAULT_IMAGE_MEDIA = 'image/png';

function ToLlmRole(const aText: RawUtf8): TLlmRole;
begin
  // the OpenAI wire role is always lower-case, so an exact match suffices
  if aText = 'system' then
    result := lrSystem
  else if aText = 'assistant' then
    result := lrAssistant
  else if aText = 'tool' then
    result := lrTool
  else
    result := lrUser;
end;

function LlmRoleText(aRole: TLlmRole): RawUtf8;
begin
  case aRole of
    lrSystem:    result := 'system';
    lrAssistant: result := 'assistant';
    lrTool:      result := 'tool';
  else
    result := 'user';
  end;
end;

function ToLlmFinishReason(const aText: RawUtf8): TLlmFinishReason;
begin
  // the OpenAI wire finish_reason is always lower-case
  if aText = 'stop' then
    result := lfrStop
  else if aText = 'length' then
    result := lfrLength
  else if aText = 'tool_calls' then
    result := lfrToolCalls
  else if aText = 'content_filter' then
    result := lfrContentFilter
  else if aText = 'pause_turn' then
    result := lfrPauseTurn
  else
    result := lfrNone;
end;

function LlmIdempotencyKeyValid(const aKey: RawUtf8): boolean;
var
  i: PtrInt;
begin
  result := false;
  if (aKey = '') or (length(aKey) > 200) then
    exit;
  for i := 1 to length(aKey) do
    if not (aKey[i] in ['A'..'Z', 'a'..'z', '0'..'9', '.', '_', ':', '-']) then
      exit;
  result := true;
end;

function NewLlmCancel: ILlmCancel;
begin
  result := TLlmCancel.Create;
end;


{ TLlmCancel }

constructor TLlmCancel.Create;
begin
  inherited Create;
  fLock.Init;
end;

destructor TLlmCancel.Destroy;
begin
  fLock.Done;
  inherited Destroy;
end;

procedure TLlmCancel.Cancel;
var
  i: PtrInt;
begin
  fLock.Lock;
  try
    if fCancelled then
      exit;
    fCancelled := true;
    // under the lock, so that Unsubscribe waits for a callback still running:
    // after it returns, its owner may be freed
    for i := 0 to fCount - 1 do
      TOnLlmCancel(fSubscribers[i])();
  finally
    fLock.UnLock;
  end;
end;

function TLlmCancel.Cancelled: boolean;
begin
  fLock.Lock;
  result := fCancelled;
  fLock.UnLock;
end;

function TLlmCancel.Subscribe(const aOnCancel: TOnLlmCancel): boolean;
begin
  fLock.Lock;
  try
    result := not fCancelled;
    if not result then
      exit;
    if fCount = length(fSubscribers) then
      SetLength(fSubscribers, fCount + 4);
    fSubscribers[fCount] := TMethod(aOnCancel);
    inc(fCount);
  finally
    fLock.UnLock;
  end;
end;

procedure TLlmCancel.Unsubscribe(const aOnCancel: TOnLlmCancel);
var
  i: PtrInt;
begin
  fLock.Lock;
  try
    for i := fCount - 1 downto 0 do
      if (fSubscribers[i].Code = TMethod(aOnCancel).Code) and
         (fSubscribers[i].Data = TMethod(aOnCancel).Data) then
      begin
        dec(fCount);
        if i < fCount then
          fSubscribers[i] := fSubscribers[fCount];
        exit;
      end;
  finally
    fLock.UnLock;
  end;
end;


function LlmChatRequest(const aModel: RawUtf8;
  const aMessages: TLlmMessageDynArray): TLlmChatRequest;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.Model := aModel;
  result.Messages := aMessages;
  result.Temperature := -1; // omit
  result.MaxTokens := 0;    // omit
end;

function LlmMessage(aRole: TLlmRole; const aContent: RawUtf8): TLlmMessage;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.Role := aRole;
  result.Content := aContent;
end;

function LlmImageBase64(const aMediaType, aBase64: RawUtf8): TLlmImage;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.Source := lisBase64;
  result.MediaType := aMediaType;
  result.Data := aBase64;
end;

function LlmImageUrl(const aUrl: RawUtf8): TLlmImage;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.Source := lisUrl;
  result.Data := aUrl;
end;

function LlmImageMessage(aRole: TLlmRole; const aContent: RawUtf8;
  const aImages: TLlmImageDynArray): TLlmMessage;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.Role := aRole;
  result.Content := aContent;
  result.Images := aImages;
end;

function LlmImageMediaType(const aImage: TLlmImage): RawUtf8;
begin
  if aImage.MediaType <> '' then
    result := aImage.MediaType
  else
    result := LLM_DEFAULT_IMAGE_MEDIA;
end;

function LlmImageDataUri(const aImage: TLlmImage): RawUtf8;
begin
  // OpenAI image_url takes either a public URL or an inline data: URI
  if aImage.Source = lisBase64 then
    result := FormatUtf8('data:%;base64,%', [LlmImageMediaType(aImage), aImage.Data])
  else
    result := aImage.Data;
end;

const
  /// how much of an unexpected body is quoted into an exception message
  LLM_EXCERPT_MAX = 200;

function LlmEllipsize(const aText: RawUtf8): RawUtf8;
begin
  result := aText;
  // Utf8TruncatedLength, not a plain copy(): cutting at a fixed BYTE offset
  // splits a multi-byte codepoint whenever one straddles the limit, and this
  // excerpt goes into an exception message and from there into logs and JSON
  // error bodies - where half a character is at best noise and at worst
  // breaks a strict UTF-8 encoder.
  if length(result) > LLM_EXCERPT_MAX then
    result := copy(result, 1, Utf8TruncatedLength(result, LLM_EXCERPT_MAX)) +
      '...';
end;

function LlmProviderError(aDoc: PDocVariantData): RawUtf8;
var
  v: variant;
  o: PDocVariantData;
begin
  result := '';
  if aDoc = nil then
    exit;
  v := aDoc^.GetValueOrNull('error');
  o := _Safe(v);
  if o^.Count > 0 then
  begin
    // the usual shape: {"error":{"message":...}}. Fall back to the object
    // itself when it carries no message, so the caller still learns something
    result := o^.U['message'];
    if result = '' then
      result := o^.ToJson;
  end
  else if VarIsString(v) then
    // some shims put a bare string there
    VariantToUtf8(v, result);
  // null, false, an empty object or an absent key: not an error
end;

function LlmReasoningOf(aMsg: PDocVariantData): RawUtf8;
var
  v: variant;
begin
  result := '';
  if aMsg = nil then
    exit;
  v := aMsg^.GetValueOrNull('reasoning_content');
  if VarIsString(v) then
    VariantToUtf8(v, result);
  if result <> '' then
    exit;
  // absent, null or empty: the other name
  v := aMsg^.GetValueOrNull('reasoning');
  if VarIsString(v) then
    VariantToUtf8(v, result);
end;

function LlmJsonStringEnd(p: PUtf8Char): PUtf8Char;
var
  k, n, lo, hi: integer;
begin
  result := nil;
  if p^ <> '"' then
    exit;
  inc(p);
  repeat
    case p^ of
      #0..#31:
        exit; // a control character, or the end of the text
      '"':
        break;
      #$80..#$ff:
        begin
          // strict UTF-8: the first byte gives the length, and the range of
          // the second excludes overlong forms, surrogates and beyond U+10FFFF
          n := 0;
          lo := $80;
          hi := $bf;
          case ord(p^) of
            $c2..$df:
              n := 1;
            $e0..$ef:
              n := 2;
            $f0..$f4:
              n := 3;
          else
            exit;
          end;
          case ord(p^) of
            $e0:
              lo := $a0;
            $ed:
              hi := $9f;
            $f0:
              lo := $90;
            $f4:
              hi := $8f;
          end;
          if (ord(p[1]) < lo) or (ord(p[1]) > hi) then
            exit; // also the #0 at the end
          for k := 2 to n do
            if ord(p[k]) and $c0 <> $80 then
              exit;
          inc(p, n + 1);
        end;
      '\':
        begin
          inc(p);
          case p^ of
            '"', '\', '/', 'b', 'f', 'n', 'r', 't':
              inc(p);
            'u':
              begin
                for k := 1 to 4 do
                  if not (p[k] in ['0'..'9', 'a'..'f', 'A'..'F']) then
                    exit;
                inc(p, 5);
              end;
          else
            exit;
          end;
        end;
    else
      inc(p);
    end;
  until false;
  result := p + 1;
end;

function LlmJsonStrictEnd(p: PUtf8Char; aMaxDepth: integer): PUtf8Char;
var
  stack: array[0..LLM_JSON_FORMAT_DEPTH - 1] of AnsiChar;
  depth: integer;
  member: boolean;
begin
  result := nil;
  if p = nil then
    exit;
  if aMaxDepth > LLM_JSON_FORMAT_DEPTH then
    aMaxDepth := LLM_JSON_FORMAT_DEPTH; // the stack
  depth := 0;
  member := false; // true: the next value follows a name
  repeat
    while p^ in [#9, #10, #13, ' '] do
      inc(p);
    if member then
    begin
      p := LlmJsonStringEnd(p);
      if p = nil then
        exit;
      while p^ in [#9, #10, #13, ' '] do
        inc(p);
      if p^ <> ':' then
        exit;
      inc(p);
      while p^ in [#9, #10, #13, ' '] do
        inc(p);
    end;
    case p^ of
      '{', '[':
        begin
          if depth >= aMaxDepth then
            exit;
          stack[depth] := p^;
          inc(depth);
          inc(p);
          while p^ in [#9, #10, #13, ' '] do
            inc(p);
          if ((p^ = '}') and (stack[depth - 1] = '{')) or
             ((p^ = ']') and (stack[depth - 1] = '[')) then
          begin
            // an empty object or array: a value has ended
            dec(depth);
            inc(p);
          end
          else
          begin
            member := stack[depth - 1] = '{';
            continue;
          end;
        end;
      '"':
        p := LlmJsonStringEnd(p);
      '-', '0'..'9':
        begin
          // -? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?
          if p^ = '-' then
            inc(p);
          if p^ = '0' then
            inc(p)
          else if p^ in ['1'..'9'] then
            repeat
              inc(p);
            until not (p^ in ['0'..'9'])
          else
            exit;
          if p^ = '.' then
          begin
            inc(p);
            if not (p^ in ['0'..'9']) then
              exit;
            repeat
              inc(p);
            until not (p^ in ['0'..'9']);
          end;
          if p^ in ['e', 'E'] then
          begin
            inc(p);
            if p^ in ['+', '-'] then
              inc(p);
            if not (p^ in ['0'..'9']) then
              exit;
            repeat
              inc(p);
            until not (p^ in ['0'..'9']);
          end;
        end;
      't':
        if (p[1] = 'r') and (p[2] = 'u') and (p[3] = 'e') then
          inc(p, 4)
        else
          exit;
      'f':
        if (p[1] = 'a') and (p[2] = 'l') and (p[3] = 's') and (p[4] = 'e') then
          inc(p, 5)
        else
          exit;
      'n':
        if (p[1] = 'u') and (p[2] = 'l') and (p[3] = 'l') then
          inc(p, 4)
        else
          exit;
    else
      exit;
    end;
    if p = nil then
      exit;
    // a value has ended: close the containers it ends, up to a comma
    repeat
      while p^ in [#9, #10, #13, ' '] do
        inc(p);
      if depth = 0 then
      begin
        result := p;
        exit;
      end;
      if p^ = ',' then
      begin
        inc(p);
        member := stack[depth - 1] = '{';
        break;
      end;
      if ((p^ = '}') and (stack[depth - 1] = '{')) or
         ((p^ = ']') and (stack[depth - 1] = '[')) then
      begin
        dec(depth);
        inc(p);
      end
      else
        exit;
    until false;
  until false;
end;

function LlmJsonIsOneValue(const aJson: RawUtf8; aMaxDepth: integer): boolean;
begin
  result := (aJson <> '') and (LlmJsonStrictEnd(pointer(aJson), aMaxDepth) =
    PUtf8Char(pointer(aJson)) + length(aJson));
end;

function LlmJsonMember(aJson: PUtf8Char; const aName: RawUtf8;
  out aValue, aValueEnd: PUtf8Char): integer;
var
  p, e: PUtf8Char;
  name: RawUtf8;
  v: variant;
  n: integer;
  skip: boolean;
begin
  result := -1;
  aValue := nil;
  aValueEnd := nil;
  if aJson = nil then
    exit;
  p := GotoNextNotSpace(aJson);
  if p^ <> '{' then
    exit;
  n := 0;
  p := GotoNextNotSpace(p + 1);
  if p^ <> '}' then
    repeat
      if p^ <> '"' then
        exit;
      e := LlmJsonStringEnd(p); // the name, without the whitespace after it
      if e = nil then
        exit;
      FastSetString(name, p, e - p);
      skip := false;
      if PosExChar('\', name) = 0 then
        name := copy(name, 2, length(name) - 2)
      else
      begin
        // decoded by the document parser, only to be compared; a name it
        // does not decode matches none, the walk goes on
        v := _JsonFast('[' + name + ']');
        if (_Safe(v)^.Count <> 1) or not VarIsString(_Safe(v)^.Values[0]) then
          skip := true
        else
          name := VariantToUtf8(_Safe(v)^.Values[0]);
      end;
      p := GotoNextNotSpace(e);
      if p^ <> ':' then
        exit;
      p := GotoNextNotSpace(p + 1);
      e := LlmJsonStrictEnd(p, LLM_JSON_FORMAT_DEPTH);
      if e = nil then
        exit;
      if not skip and (name = aName) then
      begin
        if n = 0 then
        begin
          aValue := p;
          aValueEnd := e;
        end;
        inc(n);
      end;
      p := GotoNextNotSpace(e);
      if p^ = ',' then
        p := GotoNextNotSpace(p + 1)
      else if p^ = '}' then
        break
      else
        exit;
    until false;
  result := n;
end;

end.
