// - regression tests for mormot.ai.llm.sse (SSE chat-stream parser)
unit test.llm.sse;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.text,
  mormot.core.test,
  mormot.ai.llm.types,
  mormot.ai.llm.sse;

type
  /// accumulates streamed deltas so a test can assert the reconstructed result
  TSseCollector = class
  public
    ContentPieces: integer;
    Text: RawUtf8;
    Reasoning: RawUtf8;
    FinishReason: RawUtf8;
    ToolName: RawUtf8;
    ToolArgs: RawUtf8;
    UsageTotal: integer;
    UsageCount: integer;     // how OFTEN usage arrived, not just the value
    ToolCallDeltas: integer; // deltas carrying a tool call
    ToolSlots: RawUtf8;      // 'index:name ' per call, in arrival order
    DoneCount: integer;
    procedure Handle(const aDelta: TLlmStreamDelta);
  end;

  /// logs every framed event as 'event|data|id|incomplete;' in arrival order
  TSseRawCollector = class
  public
    Log: RawUtf8;
    procedure Handle(const aEvent, aData, aId: RawUtf8; aIncomplete: boolean);
  end;

  TTestLlmSse = class(TSynTestCase)
  protected
    // run the SSE text through a fresh parser, writing it in pieceLen-byte
    // chunks (pieceLen=0 means "all at once"); returns the collector + stream
    function Parse(const aSse: RawUtf8; aPieceLen: integer;
      out aStream: TLlmSseStream): TSseCollector;
    // frame the SSE text in pieceLen-byte chunks, flush, return the event log
    function Frame(const aSse: RawUtf8; aPieceLen: integer): RawUtf8;
  published
    procedure StreamWholePayload;
    procedure StreamSingleByteChunks;
    procedure StreamToolCalls;
    procedure FlushTrailingEvent;
    procedure RawBodyOnNonSse;
    procedure TruncatedStreamIsNotDone;
    procedure InbandErrorIsCaptured;
    procedure ParallelToolCallsAllArrive;
    procedure RawBodyIsActuallyBounded;
    procedure EndlessLineIsRefused;
    procedure FalsyErrorKeyDoesNotAbortTheStream;
    procedure StreamReasoning;
    /// several data lines form one event, joined with LF
    procedure MultiLineDataIsOneEvent;
    /// CRLF, LF and CR end lines, also a CRLF split between two writes
    procedure AllLineEndsFrame;
    /// comments, id, retry, unknown fields and events without data
    procedure FieldsAreFramedAsTheStandardSays;
    /// only one space after the colon is removed
    procedure OneSpaceIsRemoved;
    /// a BOM at the start is skipped, also when it arrives byte by byte
    procedure LeadingBomIsSkipped;
    /// Flush dispatches an open event and flags it as incomplete
    procedure FlushFlagsAnOpenEvent;
    /// the limit bounds one event, data lines included, not one write
    procedure EventLimitBoundsOneEvent;
  end;


implementation

{ TSseCollector }

procedure TSseCollector.Handle(const aDelta: TLlmStreamDelta);
begin
  if aDelta.ContentDelta <> '' then
  begin
    inc(ContentPieces);
    Text := Text + aDelta.ContentDelta;
  end;
  Reasoning := Reasoning + aDelta.ReasoningDelta;
  if aDelta.FinishReason <> '' then
    FinishReason := aDelta.FinishReason;
  if aDelta.HasToolCall then
  begin
    if aDelta.ToolCallName <> '' then
      ToolName := aDelta.ToolCallName;
    ToolArgs := ToolArgs + aDelta.ToolCallArgsDelta;
    inc(ToolCallDeltas);
    ToolSlots := ToolSlots +
      FormatUtf8('%:% ', [aDelta.ToolCallIndex, aDelta.ToolCallName]);
  end;
  if aDelta.HasUsage then
  begin
    UsageTotal := aDelta.Usage.TotalTokens;
    inc(UsageCount);
  end;
  if aDelta.Done then
    inc(DoneCount);
end;


const
  // a representative OpenAI chat.completion.chunk stream (content + usage + DONE)
  SSE_CONTENT =
    'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{"content":", world"},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}'#10 +
    #10 +
    'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":3,"total_tokens":12}}'#10 +
    #10 +
    'data: [DONE]'#10#10;

  // a streamed tool call assembled from fragments (note the escaped quotes that
  // live inside the JSON "arguments" string)
  SSE_TOOLCALL =
    'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"loc"}}]},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ation\":\"NYC\"}"}}]},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}'#10 +
    #10 +
    'data: [DONE]'#10#10;


{ TTestLlmSse }

function TTestLlmSse.Parse(const aSse: RawUtf8; aPieceLen: integer;
  out aStream: TLlmSseStream): TSseCollector;
var
  coll: TSseCollector;
  off, n: PtrInt;
begin
  coll := TSseCollector.Create;
  aStream := TLlmSseStream.Create(coll.Handle);
  if aPieceLen <= 0 then
    aStream.WriteBuffer(pointer(aSse)^, length(aSse))
  else
  begin
    off := 1;
    while off <= length(aSse) do
    begin
      n := aPieceLen;
      if off + n - 1 > length(aSse) then
        n := length(aSse) - off + 1;
      aStream.WriteBuffer(aSse[off], n);
      inc(off, n);
    end;
  end;
  result := coll;
end;

procedure TTestLlmSse.StreamWholePayload;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  coll := Parse(SSE_CONTENT, 0, s);
  try
    CheckEqual(coll.Text, 'Hello, world', 'reconstructed content');
    CheckEqual(s.FullText, 'Hello, world', 'stream accumulated content');
    CheckEqual(coll.ContentPieces, 2, 'two non-empty content deltas');
    CheckEqual(coll.FinishReason, 'stop', 'finish reason');
    CheckEqual(s.FinishReason, 'stop', 'stream finish reason');
    CheckEqual(coll.UsageTotal, 12, 'usage total tokens');
    CheckEqual(coll.DoneCount, 1, 'exactly one DONE');
    Check(s.Done, 'stream marked done');
  finally
    s.Free;
    coll.Free;
  end;
end;

procedure TTestLlmSse.StreamSingleByteChunks;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  // identical payload, but delivered one byte per Write() - proves the line
  // buffer reassembles events across arbitrary transfer-chunk boundaries
  coll := Parse(SSE_CONTENT, 1, s);
  try
    CheckEqual(coll.Text, 'Hello, world', 'content across 1-byte chunks');
    CheckEqual(coll.ContentPieces, 2, 'two content deltas across chunks');
    CheckEqual(coll.FinishReason, 'stop', 'finish reason across chunks');
    CheckEqual(coll.UsageTotal, 12, 'usage across chunks');
    CheckEqual(coll.DoneCount, 1, 'one DONE across chunks');
    Check(s.Done, 'done across chunks');
  finally
    s.Free;
    coll.Free;
  end;
end;

procedure TTestLlmSse.StreamToolCalls;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  // split at 3 bytes to also exercise boundaries inside the escaped JSON args
  coll := Parse(SSE_TOOLCALL, 3, s);
  try
    CheckEqual(coll.ToolName, 'get_weather', 'assembled tool name');
    CheckEqual(coll.ToolArgs, '{"location":"NYC"}', 'assembled tool arguments');
    CheckEqual(coll.FinishReason, 'tool_calls', 'tool-call finish reason');
    Check(s.Done, 'tool-call stream done');
  finally
    s.Free;
    coll.Free;
  end;
end;

procedure TTestLlmSse.FlushTrailingEvent;
const
  // the final event arrives without a closing newline (truncated last chunk)
  SSE_NOTRAIL =
    'data: {"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}';
var
  s: TLlmSseStream;
  coll: TSseCollector;
  data: RawUtf8;
begin
  data := SSE_NOTRAIL; // a local var: FPC forbids pointer() on a const string
  coll := TSseCollector.Create;
  s := TLlmSseStream.Create(coll.Handle);
  try
    s.WriteBuffer(pointer(data)^, length(data));
    // without a trailing newline the last event stays buffered until Flush
    CheckEqual(s.FinishReason, '', 'final event buffered before flush');
    s.Flush;
    CheckEqual(coll.Text, 'Hi', 'content seen');
    CheckEqual(s.FinishReason, 'stop', 'final event recovered by flush');
  finally
    s.Free;
    coll.Free;
  end;
end;

procedure TTestLlmSse.RawBodyOnNonSse;
const
  // a non-SSE JSON error body (e.g. HTTP 401) - no "data:" lines at all
  ERR_BODY = '{"error":{"message":"invalid api key"}}';
var
  s: TLlmSseStream;
  coll: TSseCollector;
  data: RawUtf8;
begin
  data := ERR_BODY; // a local var: FPC forbids pointer() on a const string
  coll := TSseCollector.Create;
  s := TLlmSseStream.Create(coll.Handle);
  try
    s.WriteBuffer(pointer(data)^, length(data));
    CheckEqual(s.FullText, '', 'no SSE content parsed');
    // the raw body is retained so the client can surface the provider's message
    Check(Pos(RawUtf8('invalid api key'), s.RawBody) > 0, 'raw error body retained');
  finally
    s.Free;
    coll.Free;
  end;
end;


procedure TTestLlmSse.TruncatedStreamIsNotDone;
const
  // a body that simply stops: two content chunks, no [DONE]. A proxy that
  // terminated the chunked body cleanly, or `Connection: close` with no
  // Content-Length, looks exactly like this - no exception anywhere.
  TRUNCATED =
    'data: {"choices":[{"delta":{"content":"Hel"}}]}'#10#10 +
    'data: {"choices":[{"delta":{"content":"lo"}}]}'#10#10;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  coll := Parse(TRUNCATED, 0, s);
  try
    CheckEqual(s.FullText, 'Hello', 'the partial text did arrive');
    // and THIS is what tells the client the answer is incomplete. Nothing else
    // can: ChatStream returns void, so a caller cannot inspect the result.
    Check(not s.Done, 'a stream without its terminal event is not done');
    CheckEqual(coll.DoneCount, 0, 'and no terminal delta was emitted');
  finally
    s.Free;
    coll.Free;
  end;
end;

procedure TTestLlmSse.InbandErrorIsCaptured;
const
  // HTTP 200, and the failure rides inside the stream - invisible to any status
  // check. The Anthropic wire has always handled this shape; this one swallowed
  // it as an empty chunk and kept the partial text.
  INBAND_ERROR =
    'data: {"choices":[{"delta":{"content":"Hel"}}]}'#10#10 +
    'data: {"error":{"message":"model overloaded","type":"server_error"}}'#10#10;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  coll := Parse(INBAND_ERROR, 0, s);
  try
    CheckEqual(s.StreamError, 'model overloaded', 'the inband error is captured');
    Check(not s.Done, 'and such a stream never reaches its terminal event');
    CheckEqual(s.FullText, 'Hel', 'the partial text is kept for diagnosis');
  finally
    s.Free;
    coll.Free;
  end;
end;


procedure TTestLlmSse.ParallelToolCallsAllArrive;
const
  // one chunk, two calls - the wire interleaves parallel tool calls and our own
  // delta type models the slots. Reading tool_calls[0] only dropped every
  // further call without a trace.
  PARALLEL =
    'data: {"choices":[{"delta":{"content":"go","tool_calls":[' +
    '{"index":0,"id":"a","function":{"name":"get_weather","arguments":"{}"}},' +
    '{"index":1,"id":"b","function":{"name":"get_time","arguments":"{}"}}]}}],' +
    '"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}'#10#10 +
    'data: [DONE]'#10#10;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  coll := Parse(PARALLEL, 0, s);
  try
    CheckEqual(coll.ToolCallDeltas, 2, 'both calls reach the consumer');
    CheckEqual(coll.ToolSlots, '0:get_weather 1:get_time ',
      'each in its own slot, in order');
    // ...and this is why the obvious loop would have been a regression: the
    // extra deltas must NOT repeat what belongs to the chunk itself
    CheckEqual(coll.ContentPieces, 1, 'the text is emitted exactly once');
    CheckEqual(coll.Text, 'go', 'and not duplicated');
    CheckEqual(coll.UsageCount, 1, 'usage is counted exactly once');
    CheckEqual(coll.UsageTotal, 7, 'with the right total');
    CheckEqual(s.FullText, 'go', 'the accumulated text is not doubled either');
    Check(s.Done, 'terminal sentinel still seen');
  finally
    s.Free;
    coll.Free;
  end;
end;


procedure TTestLlmSse.RawBodyIsActuallyBounded;
var
  s: TLlmSseStream;
  coll: TSseCollector;
  huge: RawUtf8;
begin
  // A body that never produces a data: line - an HTML error page from a proxy,
  // or a streaming dump. The comment claimed it was 'bounded in size' while
  // nothing bounded it: MaxResponseBytes is opt-in and NO factory sets one, so
  // this grew for as long as the body did.
  SetLength(huge, 200 shl 10); // 200 KB
  FillCharFast(pointer(huge)^, length(huge), ord('x'));
  coll := Parse(huge, 0, s);
  try
    Check(length(s.RawBody) > 0, 'a diagnostic excerpt is still kept');
    Check(length(s.RawBody) <= 8 shl 10,
      'but it is capped - it exists to make an error readable, nothing more');
  finally
    s.Free;
    coll.Free;
  end;
end;


procedure TTestLlmSse.EndlessLineIsRefused;
var
  s: TLlmSseStream;
  huge: RawUtf8;
  raised: boolean;
begin
  // fRaw was capped, but fBuf - the line buffer - is the REAL memory path: it
  // keeps every byte until an LF arrives, and MaxResponseBytes (the only other
  // bound) is opt-in and set by no factory. One endless line grew it forever.
  SetLength(huge, 5 shl 20); // 5 MB, no LF anywhere
  FillCharFast(pointer(huge)^, length(huge), ord('x'));
  s := TLlmSseStream.Create(nil);
  try
    raised := false;
    try
      s.Write(pointer(huge)^, length(huge));
    except
      on E: ESynException do
        raised := true;
    end;
    Check(raised, 'an SSE line that never ends is refused, not buffered');
  finally
    s.Free;
  end;
end;

procedure TTestLlmSse.FalsyErrorKeyDoesNotAbortTheStream;
const
  // every chunk carries "error":null - what a server with a fixed response
  // struct sends on success. Aborting on the KEY would fail the whole stream on
  // its very first delta.
  NULL_ERROR =
    'data: {"error":null,"choices":[{"delta":{"content":"Hel"}}]}'#10#10 +
    'data: {"error":null,"choices":[{"delta":{"content":"lo"}}]}'#10#10 +
    'data: [DONE]'#10#10;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  coll := Parse(NULL_ERROR, 0, s);
  try
    CheckEqual(s.StreamError, '', 'a null error key is not an inband error');
    CheckEqual(s.FullText, 'Hello', 'and the content still arrives');
    Check(s.Done, 'and the stream completes normally');
  finally
    s.Free;
    coll.Free;
  end;
end;

procedure TTestLlmSse.StreamReasoning;
const
  // reasoning_content (vLLM, DeepSeek), then reasoning (newer vLLM, Ollama, OpenRouter)
  SSE_REASONING =
    'data: {"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Let "},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{"reasoning":"me think."},"finish_reason":null}]}'#10 +
    #10 +
    'data: {"choices":[{"index":0,"delta":{"reasoning_content":null,"content":"4"},"finish_reason":"stop"}]}'#10 +
    #10 +
    'data: [DONE]'#10#10;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  coll := Parse(SSE_REASONING, 0, s);
  try
    CheckEqual(coll.Reasoning, 'Let me think.', 'streamed reasoning');
    CheckEqual(coll.Text, '4', 'content apart');
    CheckEqual(s.FullText, '4', 'FullText is the content only');
  finally
    s.Free;
    coll.Free;
  end;
end;

{ TSseRawCollector }

procedure TSseRawCollector.Handle(const aEvent, aData, aId: RawUtf8;
  aIncomplete: boolean);
begin
  Log := FormatUtf8('%%|%|%|%;', [Log, aEvent, aData, aId, ord(aIncomplete)]);
end;

function TTestLlmSse.Frame(const aSse: RawUtf8; aPieceLen: integer): RawUtf8;
var
  coll: TSseCollector;
  raw: TSseRawCollector;
  s: TLlmSseStream;
  off, n: PtrInt;
begin
  coll := TSseCollector.Create;
  raw := TSseRawCollector.Create;
  s := TLlmSseStream.Create(coll.Handle);
  try
    s.OnRawEvent := raw.Handle;
    off := 1;
    while off <= length(aSse) do
    begin
      n := aPieceLen;
      if (n <= 0) or
         (off + n - 1 > length(aSse)) then
        n := length(aSse) - off + 1;
      s.WriteBuffer(aSse[off], n);
      inc(off, n);
    end;
    s.Flush;
    result := raw.Log;
  finally
    s.Free;
    raw.Free;
    coll.Free;
  end;
end;

procedure TTestLlmSse.MultiLineDataIsOneEvent;
var
  log: RawUtf8;
begin
  log := Frame('data: a'#10'data: b'#10#10'data: c'#10#10, 0);
  CheckEqual(log, '|a'#10'b||0;|c||0;', 'two data lines, one event');
  // a final LF of the data is not removed twice: an empty last line stays
  log := Frame('data: a'#10'data:'#10#10, 0);
  CheckEqual(log, '|a'#10'||0;', 'an empty data line keeps its LF');
end;

procedure TTestLlmSse.AllLineEndsFrame;
const
  EXPECTED = '|a'#10'b||0;|c||0;';
var
  piece: integer;
begin
  for piece := 0 to 3 do
  begin
    CheckEqual(Frame('data: a'#13#10'data: b'#13#10#13#10'data: c'#13#10#13#10,
      piece), EXPECTED, 'CRLF');
    CheckEqual(Frame('data: a'#10'data: b'#10#10'data: c'#10#10, piece),
      EXPECTED, 'LF');
    CheckEqual(Frame('data: a'#13'data: b'#13#13'data: c'#13#13, piece),
      EXPECTED, 'CR');
  end;
  // byte by byte, every CRLF is split between two writes: taking its LF for a
  // blank line would end the event after "a" and dispatch "b" on its own
  CheckEqual(Frame('data: a'#13#10'data: b'#13#10#13#10, 1), '|a'#10'b||0;',
    'split CRLF');
  // a CR at the end of a write followed by a CR: two line ends, not one
  CheckEqual(Frame('data: a'#13#13'data: b'#13#13, 1), '|a||0;|b||0;',
    'CR then CR');
end;

procedure TTestLlmSse.FieldsAreFramedAsTheStandardSays;
var
  log: RawUtf8;
begin
  log := Frame(
    ': keep-alive'#10 +
    'id: 7'#10 +
    'retry: 1000'#10 +
    'foo: bar'#10 +
    'event: ping'#10 +
    'data'#10 +          // a field without colon: data with an empty value
    #10 +
    'event: lost'#10 +   // an event without data is dropped with its name
    #10 +
    'data: y'#10 +
    #10 +
    'Data: no'#10 +      // field names are case-sensitive
    'id: 8'#0'x'#10 +    // an id with NUL is ignored
    'data: z'#10 +
    #10, 0);
  CheckEqual(log, 'ping||7|0;|y|7|0;|z|7|0;', 'fields');
end;

procedure TTestLlmSse.OneSpaceIsRemoved;
var
  s: TLlmSseStream;
  coll: TSseCollector;
begin
  CheckEqual(Frame('data:  two'#10#10'data:none'#10#10'data: one '#10#10, 0),
    '| two||0;|none||0;|one ||0;', 'one space after the colon only');
  // the sentinel compares after that rule: no space is fine too
  coll := Parse('data:[DONE]'#10#10, 0, s);
  try
    Check(s.Done, 'data:[DONE] ends the stream');
  finally
    s.Free;
    coll.Free;
  end;
end;

procedure TTestLlmSse.LeadingBomIsSkipped;
var
  bom: RawUtf8;
  piece: integer;
begin
  // built from bytes: a #$EF literal in a RawUtf8 expression would be encoded
  // as UTF-8 by Delphi 2009 and later
  SetLength(bom, 3);
  bom[1] := AnsiChar($EF);
  bom[2] := AnsiChar($BB);
  bom[3] := AnsiChar($BF);
  for piece := 0 to 2 do
    CheckEqual(Frame(bom + 'data: a'#10#10, piece), '|a||0;', 'BOM skipped');
  // only at the very start: later it is part of the line, so no data field
  CheckEqual(Frame('data: a'#10#10 + bom + 'data: b'#10#10, 0), '|a||0;',
    'a BOM later is not a BOM');
end;

procedure TTestLlmSse.FlushFlagsAnOpenEvent;
begin
  CheckEqual(Frame('data: a'#10#10'data: b'#10, 0), '|a||0;|b||1;',
    'open event flagged');
  CheckEqual(Frame('data: a'#10#10'data: b', 1), '|a||0;|b||1;',
    'last line without line end');
  CheckEqual(Frame('data: a'#10#10'event: x'#10, 0), '|a||0;',
    'nothing to flush without data');
end;

procedure TTestLlmSse.EventLimitBoundsOneEvent;
var
  s: TLlmSseStream;
  line, many: RawUtf8;
  i: integer;
  raised: boolean;
begin
  line := 'data: 0123456789'#10;
  // many complete events in one write: each is small, so all are fine
  many := '';
  for i := 1 to 20 do
    many := many + line + #10;
  s := TLlmSseStream.Create(nil);
  try
    s.MaxEventBytes := 100;
    raised := false;
    try
      s.Write(pointer(many)^, length(many));
    except
      on E: ESynException do
        raised := true;
    end;
    Check(not raised, 'a write may hold more than the limit');
  finally
    s.Free;
  end;
  // one event whose data lines exceed the limit, each line short
  many := '';
  for i := 1 to 20 do
    many := many + line;
  s := TLlmSseStream.Create(nil);
  try
    s.MaxEventBytes := 100;
    raised := false;
    try
      s.Write(pointer(many)^, length(many));
    except
      on E: ESynException do
        raised := true;
    end;
    Check(raised, 'the data lines of one event count');
  finally
    s.Free;
  end;
  // one complete oversized event, blank line included, in a single write
  SetLength(line, 200);
  FillCharFast(pointer(line)^, length(line), ord('x'));
  many := 'data: ' + line + #10#10;
  s := TLlmSseStream.Create(nil);
  try
    s.MaxEventBytes := 100;
    raised := false;
    try
      s.Write(pointer(many)^, length(many));
    except
      on E: ESynException do
        raised := true;
    end;
    Check(raised, 'a complete event in one write is bounded too');
  finally
    s.Free;
  end;
end;

end.
