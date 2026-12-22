/// LandrixAI LLM Client - Server-Sent-Events stream parser
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - clean-room from the SSE (text/event-stream) and OpenAI streaming specs;
//   no third-party code
unit mormot.ai.llm.sse;

{
  *****************************************************************************

    TLlmSseStreamBase is a write-only TStream that an HTTP client fills as the
    response body arrives. mORMot's THttpClientSocket writes each chunk of a
    chunked body into the supplied stream as it arrives (a Content-Length body
    only in complete blocks; both shown in tests/test.llm.transport.pas), so
    overriding Write() lets us parse the Server-Sent-Events incrementally and
    fire a delta callback while the model is still generating - no extra socket
    handling required.

    The base handles the wire-agnostic mechanics (chunk buffering, raw-body
    retention) and frames events as the WHATWG HTML "server-sent events"
    section describes: lines end with CRLF, LF or CR (also when a CRLF is split
    between two writes), a leading BOM is skipped, "event:", "data:" and "id:"
    fields are collected (one space after the colon is removed, several data
    lines are joined with LF), "retry:" and unknown fields are ignored, lines
    starting with a colon are comments, and an event is dispatched at the blank
    line that ends it - an event without any data field is dropped.
    Each provider subclass overrides ProcessData to decode its own event
    payloads into the neutral TLlmStreamDelta:
    - TLlmSseStream parses the OpenAI streaming wire (here)
    - the Anthropic Messages SSE wire lives in mormot.ai.llm.anthropic

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  classes,
  mormot.core.base,
  mormot.core.text,
  mormot.core.unicode, // Utf8TruncatedLength: cut the excerpt on a codepoint
  mormot.core.variants,
  mormot.core.json,
  mormot.ai.llm.types;

type
  /// callback invoked for each streamed delta (including the terminal Done one)
  // - a method pointer (of object) keeps this compatible with FPC 3.2.x and
  //   Delphi; closures/function-references are deliberately avoided
  TLlmStreamDeltaEvent = procedure(const aDelta: TLlmStreamDelta) of object;

  /// callback receiving each framed SSE event before the wire decoder sees it
  // - aEvent is the "event:" field, '' when the event had none (the standard
  //   then calls it "message"); aData holds the "data:" lines joined with LF;
  //   aId is the last "id:" seen so far in the stream
  // - aIncomplete is true for an event that Flush dispatched although its
  //   closing blank line never arrived, i.e. the body ended inside it
  TLlmSseRawEvent = procedure(const aEvent, aData, aId: RawUtf8;
    aIncomplete: boolean) of object;

  /// asked before each event: true stops the dispatch of this and every
  // later event (the request was cancelled or timed out)
  TLlmSseHaltEvent = function: boolean of object;

  /// write-only TStream that frames an SSE body and dispatches its events
  // - pass an instance as the OutStream of THttpClientSocket.Request: its Write
  //   is called per transfer chunk, events are framed as described in the unit
  //   header, and each event with non-empty data is handed to the wire-specific
  //   ProcessData override
  // - FullText/FinishReason/Done expose the accumulated state for convenience
  TLlmSseStreamBase = class(TStream)
  protected
    fBuf: RawUtf8;        // bytes of the line not yet ended
    fScanned: PtrInt;     // leading bytes of fBuf known to hold no line end
    fEvent: RawUtf8;      // "event:" field of the event being collected
    fData: RawUtf8;       // "data:" lines of the event being collected
    fLastId: RawUtf8;     // last "id:" field, kept across events
    fText: RawUtf8;       // accumulated assistant content
    fFinishReason: RawUtf8;
    fRaw: RawUtf8;        // raw bytes seen before the first "data:" line
    fOnDelta: TLlmStreamDeltaEvent;
    fOnRawEvent: TLlmSseRawEvent;
    fOnHalt: TLlmSseHaltEvent;
    fPosition: Int64;
    fMaxEventBytes: PtrInt;
    fDone: boolean;
    fStreamError: RawUtf8; // an inband provider error, delivered with HTTP 200
    fSawData: boolean;    // stop accumulating fRaw once a real SSE event arrives
    fHasData: boolean;    // the event being collected has a data field
    fBomChecked: boolean; // the start of the stream was checked for a BOM
    fSkipLF: boolean;     // the last line ended with CR: an LF next belongs to it
    procedure ProcessLine(aLine: PUtf8Char; aLen: PtrInt);
    procedure DispatchEvent(aIncomplete: boolean);
    procedure CheckEventSize(aLineLen: PtrInt);
    /// decode the data of one event into a delta and fire OnDelta
    // - aEvent is the "event:" field ('' if none); aData is never empty
    // - wire-specific; the subclass also accumulates fText/fFinishReason/fDone
    procedure ProcessData(const aEvent, aData: RawUtf8); virtual; abstract;
    function GetSize: Int64; override;
  public
    /// create the parser with the per-delta callback (may be nil)
    constructor Create(const aOnDelta: TLlmStreamDeltaEvent);
    /// TStream contract: incoming body bytes - parses complete lines
    function Write(const Buffer; Count: Longint): Longint; override;
    /// TStream contract: write-only, always returns 0
    function Read(var Buffer; Count: Longint): Longint; override;
    /// TStream contract: forward-only, just reports the byte position
    function Seek(const Offset: Int64; Origin: TSeekOrigin): Int64; override;
    /// dispatch an event left open - call once the body is fully received
    // - a final event delivered without its closing blank line (or without
    //   any line end) is still dispatched, flagged as incomplete for OnRawEvent
    procedure Flush;
    /// optional callback receiving every framed event, before ProcessData
    property OnRawEvent: TLlmSseRawEvent read fOnRawEvent write fOnRawEvent;
    /// optional check before each event: once it returns true, no event is
    // dispatched any more - a cancel from inside a callback also stops the
    // events still waiting in the same network chunk
    property OnHalt: TLlmSseHaltEvent read fOnHalt write fOnHalt;
    /// the largest event accepted: its unfinished line plus its data lines
    // - default 4 MiB; a larger event raises ESynException in Write, so an
    //   endless line or an endless event cannot grow the buffers without bound
    property MaxEventBytes: PtrInt read fMaxEventBytes write fMaxEventBytes;
    /// the full assistant text accumulated so far
    property FullText: RawUtf8 read fText;
    /// the finish reason once the stream reported one
    property FinishReason: RawUtf8 read fFinishReason;
    /// the raw body seen before any SSE event - non-empty only for a non-SSE
    // (e.g. JSON error) response, so callers can surface the provider's message
    property RawBody: RawUtf8 read fRaw;
    /// true once the terminal sentinel/event was seen
    // - a 2xx stream that ends WITHOUT this was truncated: the caller must
    //   refuse it rather than hand back a partial answer as if it were whole
    property Done: boolean read fDone;
    /// non-empty if the stream carried an inband provider error
    // - such an error arrives with HTTP 200, so the status check cannot see
    //   it. Lives on the base class because BOTH wires can carry one - the
    //   OpenAI side simply had no handler for it until now
    property StreamError: RawUtf8 read fStreamError;
  end;

  /// write-only TStream that decodes an OpenAI-style SSE chat stream
  // - each "data:" line is a self-contained OpenAI chunk (choices[0].delta);
  //   the terminal "[DONE]" sentinel ends the stream
  TLlmSseStream = class(TLlmSseStreamBase)
  protected
    procedure ProcessData(const aEvent, aData: RawUtf8); override;
  end;


implementation

uses
  mormot.ai.llm.usage;

const
  /// how much of a non-SSE response body is kept for the error message
  // - it exists to make a provider's JSON/HTML error readable, nothing more
  SSE_RAW_DIAGNOSTIC_MAX = 8 shl 10;
  /// default for MaxEventBytes: the largest single SSE event accepted
  // - generous: an event carrying a whole tool-call argument blob stays well
  //   inside it, while an endless line or event - the shapes that make the
  //   buffers grow without bound - is refused
  SSE_MAX_EVENT_BYTES = 4 shl 20;
  /// the UTF-8 byte order mark a stream may start with
  SSE_BOM: array[0..2] of AnsiChar = (#$EF, #$BB, #$BF);

{ TLlmSseStreamBase }

// true if the field name aLine[0..aLen-1] is exactly aName
// - SSE field names are case-sensitive
function SseFieldIs(aLine: PUtf8Char; aLen: PtrInt; const aName: RawUtf8): boolean;
begin
  result := (aLen = length(aName)) and
            CompareMem(aLine, pointer(aName), aLen);
end;

constructor TLlmSseStreamBase.Create(const aOnDelta: TLlmStreamDeltaEvent);
begin
  inherited Create;
  fOnDelta := aOnDelta;
  fMaxEventBytes := SSE_MAX_EVENT_BYTES;
end;

function TLlmSseStreamBase.Write(const Buffer; Count: Longint): Longint;
var
  chunk: RawUtf8;
  p: PUtf8Char;
  i, len, start: PtrInt;
begin
  result := Count;
  if Count <= 0 then
    exit;
  inc(fPosition, Count);
  if fDone then
    exit; // whatever follows the terminal event is not part of the answer
  FastSetString(chunk, @Buffer, Count);
  // Keep the leading raw body until the first real SSE event, so a non-SSE
  // (e.g. JSON error) response stays available for diagnostics. Hard cap:
  // MaxResponseBytes is opt-in and NO factory sets it, so a body that never
  // produces a data: line (a streaming proxy dump, an HTML error page) would
  // grow without limit. A few KB is all a diagnostic excerpt needs.
  if not fSawData and
     (length(fRaw) < SSE_RAW_DIAGNOSTIC_MAX) then
    // on a codepoint boundary: a plain byte cut splits a multi-byte character
    // sitting on the limit, and this excerpt ends up in an exception message
    fRaw := fRaw + copy(chunk, 1,
      Utf8TruncatedLength(chunk, SSE_RAW_DIAGNOSTIC_MAX - length(fRaw)));
  fBuf := fBuf + chunk;
  if not fBomChecked then
  begin
    // the BOM may arrive split over several writes: wait for 3 bytes, unless
    // what came so far already differs from it
    len := length(fBuf);
    if len > 3 then
      len := 3;
    if not CompareMem(pointer(fBuf), @SSE_BOM, len) then
      fBomChecked := true
    else if len = 3 then
    begin
      delete(fBuf, 1, 3);
      fBomChecked := true;
    end
    else
      exit;
  end;
  // frame every complete line; bytes before fScanned hold no line end
  // - each complete line is bounded together with the data already collected,
  //   before DispatchEvent clears it: a whole oversized event in one write is
  //   refused as well as one that arrives in pieces
  p := pointer(fBuf);
  len := length(fBuf);
  start := 0;
  i := fScanned;
  while i < len do
  begin
    if p[i] = #10 then
    begin
      if fSkipLF and
         (i = start) then
      begin
        // the LF of a CRLF whose CR ended the previous write
        fSkipLF := false;
        inc(i);
        start := i;
        continue;
      end;
      fSkipLF := false;
      CheckEventSize(i - start);
      ProcessLine(p + start, i - start);
      inc(i);
      start := i;
    end
    else if p[i] = #13 then
    begin
      fSkipLF := false;
      CheckEventSize(i - start);
      ProcessLine(p + start, i - start);
      inc(i);
      if i = len then
        fSkipLF := true // an LF may still come with the next write
      else if p[i] = #10 then
        inc(i);
      start := i;
    end
    else
    begin
      fSkipLF := false;
      inc(i);
    end;
    if fDone then
    begin
      fBuf := '';
      fScanned := 0;
      exit;
    end;
  end;
  if start > 0 then
    delete(fBuf, 1, start);
  fScanned := length(fBuf);
  // checked after framing: a large write holding many complete events is fine,
  // only one event (its unfinished line plus its data lines) is bounded
  CheckEventSize(length(fBuf));
end;

procedure TLlmSseStreamBase.CheckEventSize(aLineLen: PtrInt);
begin
  if aLineLen + length(fData) > fMaxEventBytes then
    ESynException.RaiseUtf8(
      '%.Write: an event exceeds % bytes - malformed SSE stream',
      [self, fMaxEventBytes]);
end;

procedure TLlmSseStreamBase.ProcessLine(aLine: PUtf8Char; aLen: PtrInt);
var
  colon, vstart: PtrInt;
  value: RawUtf8;
begin
  if aLen = 0 then
  begin
    DispatchEvent({incomplete=}false); // the blank line ends an event
    exit;
  end;
  if aLine^ = ':' then
    exit; // a comment, e.g. a keep-alive
  colon := 0;
  while (colon < aLen) and
        (aLine[colon] <> ':') do
    inc(colon);
  // the value starts after the colon and one optional space; a line without
  // a colon is a field name with an empty value
  vstart := colon + 1;
  if (vstart < aLen) and
     (aLine[vstart] = ' ') then
    inc(vstart);
  if vstart < aLen then
    FastSetString(value, aLine + vstart, aLen - vstart);
  if SseFieldIs(aLine, colon, 'data') then
  begin
    fSawData := true; // a real SSE event: stop retaining the raw body
    if fHasData then
      fData := fData + #10 + value
    else
      fData := value;
    fHasData := true;
  end
  else if SseFieldIs(aLine, colon, 'event') then
    fEvent := value
  else if SseFieldIs(aLine, colon, 'id') then
  begin
    if PosExChar(#0, value) = 0 then // the standard ignores an id with NUL
      fLastId := value;
  end;
  // "retry:" and unknown fields are ignored
end;

procedure TLlmSseStreamBase.DispatchEvent(aIncomplete: boolean);
var
  event, data: RawUtf8;
begin
  if not fHasData then
  begin
    fEvent := ''; // an event without data is dropped, its name forgotten
    exit;
  end;
  event := fEvent;
  data := fData;
  fEvent := '';
  fData := '';
  fHasData := false;
  if Assigned(fOnHalt) and fOnHalt then
    exit;
  if Assigned(fOnRawEvent) then
    fOnRawEvent(event, data, fLastId, aIncomplete);
  if data <> '' then
    ProcessData(event, data); // wire-specific decode
end;

function TLlmSseStreamBase.Read(var Buffer; Count: Longint): Longint;
begin
  result := 0; // write-only sink
end;

function TLlmSseStreamBase.Seek(const Offset: Int64; Origin: TSeekOrigin): Int64;
begin
  // forward-only stream: report the current byte position so the HTTP client's
  // position bookkeeping (OutStreamInitialPos) stays consistent
  result := fPosition;
end;

function TLlmSseStreamBase.GetSize: Int64;
begin
  // a write-only forward sink: the size is whatever has been written so far
  result := fPosition;
end;

procedure TLlmSseStreamBase.Flush;
begin
  // the body ended: a last line without its line end still counts, and an
  // event without its closing blank line is dispatched, flagged incomplete
  if fDone then
    exit;
  if fBuf <> '' then
  begin
    ProcessLine(pointer(fBuf), length(fBuf));
    fBuf := '';
  end;
  fScanned := 0;
  fSkipLF := false;
  DispatchEvent({incomplete=}true);
end;


{ TLlmSseStream }

procedure TLlmSseStream.ProcessData(const aEvent, aData: RawUtf8);
var
  delta, extra: TLlmStreamDelta;
  v: variant;
  d, choice, deltaObj, tcArr, tc, fn, usage, moreCalls: PDocVariantData;
  i: PtrInt;
begin
  moreCalls := nil;
  // prepare a cleared delta (scalar fields are not auto-initialized in FPC)
  Finalize(delta);
  FillCharFast(delta, SizeOf(delta), 0);

  if aData = '[DONE]' then
  begin
    fDone := true;
    delta.Done := true;
    if Assigned(fOnDelta) then
      fOnDelta(delta);
    exit;
  end;

  v := _JsonFastFloat(aData); // foreign JSON: see ParseOpenAIEmbeddings
  d := _Safe(v);
  // an inband error event: `data: {"error": {...}}` with HTTP 200. The
  // Anthropic wire has handled this from the start ("rather than hand back a
  // silently truncated answer"); on this side it used to be swallowed as an
  // empty chunk and the caller kept whatever text had arrived so far.
  // by VALUE, not by key: a server with a fixed response struct serializes
  // "error":null in every chunk, and aborting on key presence would turn each
  // one of its perfectly good streams into a failure on the very first delta
  fStreamError := LlmProviderError(d);
  if fStreamError <> '' then
    exit;
  if d^.Count > 0 then
  begin
    delta.Raw := v;
    choice := d^.A['choices']^._[0];     // choices[0]; fake-empty if absent
    delta.FinishReason := choice^.U['finish_reason'];
    delta.StopReason := delta.FinishReason;
    deltaObj := choice^.O['delta'];
    delta.ContentDelta := deltaObj^.U['content'];
    delta.ReasoningDelta := LlmReasoningOf(deltaObj);
    delta.Role := deltaObj^.U['role'];
    tcArr := deltaObj^.A['tool_calls'];
    if tcArr^.Count > 0 then
    begin
      tc := tcArr^._[0];
      delta.HasToolCall := true;
      delta.ToolCallIndex := tc^.I['index'];
      delta.ToolCallId := tc^.U['id'];
      fn := tc^.O['function'];
      delta.ToolCallName := fn^.U['name'];
      delta.ToolCallArgsDelta := fn^.U['arguments'];
      // one chunk can carry SEVERAL calls - the wire interleaves parallel
      // ones, and TLlmStreamDelta models exactly that ("the tool-call slot
      // this fragment belongs to"). Reading slot 0 only dropped the rest
      // without a trace. Emitted below, after this chunk's own delta.
      if tcArr^.Count > 1 then
        moreCalls := tcArr;
    end;
    usage := d^.O['usage'];
    if usage^.Count > 0 then
    begin
      delta.HasUsage := true;
      delta.Usage.PromptTokens := usage^.I['prompt_tokens'];
      delta.Usage.CompletionTokens := usage^.I['completion_tokens'];
      delta.Usage.TotalTokens := usage^.I['total_tokens'];
      LlmUsageFromResponse(lwOpenAIChat, aData, delta.UsageDetail);
    end;
  end;

  // accumulate convenience state
  fText := fText + delta.ContentDelta;
  if delta.FinishReason <> '' then
    fFinishReason := delta.FinishReason;
  if Assigned(fOnDelta) then
    fOnDelta(delta);

  // The further calls of this chunk, one delta each and carrying ONLY the
  // tool fields. Content, finish_reason and usage belong to the CHUNK, not
  // to each call in it: repeating them here would append the text a second
  // time and count the tokens twice - which is why the obvious loop over
  // tool_calls would have been a regression, not a fix. Raw stays empty for
  // the same reason: it is the chunk's, and it is already out.
  if (moreCalls <> nil) and
     Assigned(fOnDelta) then
    for i := 1 to moreCalls^.Count - 1 do
    begin
      Finalize(extra);
      FillCharFast(extra, SizeOf(extra), 0);
      tc := moreCalls^._[i];
      extra.HasToolCall := true;
      extra.ToolCallIndex := tc^.I['index'];
      extra.ToolCallId := tc^.U['id'];
      fn := tc^.O['function'];
      extra.ToolCallName := fn^.U['name'];
      extra.ToolCallArgsDelta := fn^.U['arguments'];
      if Assigned(fOnHalt) and fOnHalt then
        break; // a cancel in the callback of the call before
      fOnDelta(extra);
    end;
end;

end.
