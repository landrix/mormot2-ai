// - tests of the abort and time limit contract of mormot.ai.llm (TLlmCall):
// ILlmCancel, the time limit per phase, the total time limit, and how each
// failure is sorted into ELlmClient.Kind and PossiblySent - against a raw mock
// provider that answers, stalls or trickles on purpose
unit test.llm.call;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.test,
  {$ifdef USE_OPENSSL}
  mormot.lib.openssl11,
  {$endif USE_OPENSSL}
  mormot.net.sock,
  mormot.ai.llm.types,
  mormot.ai.llm.sse,
  mormot.ai.llm,
  mormot.ai.llm.openai,
  mormot.ai.llm.anthropic;

type
  TTestLlmCall = class(TSynTestCase)
  published
    /// Cancel calls each subscriber once, sticks, refuses late subscribers
    procedure CancelTokenWorks;
    /// a token cancelled before the start: nothing is sent
    procedure CancelledBeforeTheStartIsNotSent;
    /// a cancel from another thread wakes a client waiting for the answer
    procedure CancelWakesTheWait;
    /// a cancel from the stream callback stops the events at once
    procedure CancelFromTheCallbackStopsTheEvents;
    /// no first byte within FirstByteTimeoutMs: lekTimeoutFirstByte
    procedure FirstByteTimeoutIsSorted;
    /// a stream that stops sending: lekTimeoutIdle
    procedure IdleTimeoutIsSorted;
    /// a trickling answer and a stalled one pass TotalTimeoutMs
    procedure TotalTimeoutIsSorted;
    /// no connection: lekConnect, not sent
    procedure ConnectFailureIsNotSent;
    /// a server that accepts and never answers the TLS handshake: the
    // connect time limit ends it (the handshake does not keep to it alone)
    procedure StalledTlsHandshakeKeepsTheConnectLimit;
    /// a cancel in the callback of one tool call stops the further calls of
    // the same event
    procedure HaltStopsTheToolCallsOfOneEvent;
    /// a non-2xx answer keeps its status and body
    procedure HttpErrorKeepsStatusAndBody;
    /// an answer larger than MaxResponseBytes: lekProtocol
    procedure MaxResponseBytesStopsALargeAnswer;
  end;


implementation

type
  /// what the mock does after reading the request head
  TCallMockMode = (
    cmStall,           // nothing
    cmEventsThenStall, // two stream events in one chunk, then nothing
    cmTrickle,         // a Content-Length body, one byte every 50 ms
    cmUnauthorized,    // 401 with a JSON error body
    cmLarge,           // 200 with a 5000 bytes Content-Length body
    cmSilent);         // accepts, reads nothing, sends nothing

  /// a one-connection mock provider
  TCallMock = class(TThread)
  protected
    fListen: TCrtSocket;
    fMode: TCallMockMode;
    fRelease: TSynEvent;
    fReached: TSynEvent;
    fCount: integer;
    procedure Execute; override;
  public
    constructor Create(aMode: TCallMockMode);
    destructor Destroy; override;
    function BaseUrl: RawUtf8;
    /// requests whose head the mock read
    property Count: integer read fCount;
  end;

  /// cancels a token a delay after the mock reached its stall
  TCallCanceller = class(TThread)
  protected
    fMock: TCallMock;
    fCancel: ILlmCancel;
    fDelayMs: integer;
    procedure Execute; override;
  public
    constructor Create(aMock: TCallMock; const aCancel: ILlmCancel;
      aDelayMs: integer);
  end;

  /// counts subscriber calls of a token
  TCancelCounter = class
  public
    Calls: integer;
    procedure OnCancel;
  end;

  /// collects the deltas of a stream, optionally cancelling on the first
  TDeltaCounter = class
  public
    Deltas: integer;
    Cancel: ILlmCancel;
    procedure OnDelta(const aDelta: TLlmStreamDelta);
    function Halted: boolean;
  end;

  /// one client call and how it ended
  TCallKind = (ckComplete, ckStream, ckAnthropicStream);

  TCallOutcome = record
    Raised: boolean;
    Kind: TLlmErrorKind;
    PossiblySent: boolean;
    HttpStatus: integer;
    Body: RawUtf8;
    Message: RawUtf8;
    TookMs: Int64;
  end;

const
  CALL_KIND_NAME: array[TCallKind] of RawUtf8 = (
    'ChatComplete', 'ChatStream', 'Anthropic ChatStream');
  /// one OpenAI stream event
  CALL_EVENT = 'data: {"choices":[{"delta":{"content":"a"}}]}'#10#10;


{ TCallMock }

constructor TCallMock.Create(aMode: TCallMockMode);
begin
  fMode := aMode;
  fRelease := TSynEvent.Create;
  fReached := TSynEvent.Create;
  fListen := TCrtSocket.Bind('127.0.0.1:0');
  inherited Create(false);
end;

destructor TCallMock.Destroy;
begin
  fRelease.SetEvent;
  if fListen <> nil then
    fListen.Close; // wakes a pending accept
  inherited Destroy; // waits for Execute
  fListen.Free;
  fRelease.Free;
  fReached.Free;
end;

function TCallMock.BaseUrl: RawUtf8;
begin
  result := FormatUtf8('http://127.0.0.1:%/v1', [fListen.Port]);
end;

procedure TCallMock.Execute;
var
  client: TCrtSocket;
  line, head, body: RawUtf8;
  i: integer;
begin
  client := nil;
  try
    try
      client := fListen.AcceptIncoming(nil);
      if client = nil then
        exit;
      if fMode = cmSilent then
      begin
        fReached.SetEvent;
        fRelease.WaitFor(15000); // e.g. a TLS hello that is never answered
        exit;
      end;
      client.ReceiveTimeout := 5000;
      repeat
        client.SockRecvLn(line);
      until line = '';
      inc(fCount);
      head := '';
      case fMode of
        cmEventsThenStall:
          begin
            body := CALL_EVENT + CALL_EVENT; // both in one chunk
            head := 'HTTP/1.1 200 OK'#13#10 +
              'Content-Type: text/event-stream'#13#10 +
              'Transfer-Encoding: chunked'#13#10#13#10 +
              StringToUtf8(IntToHex(length(body), 1)) + #13#10 + body + #13#10;
          end;
        cmTrickle:
          begin
            body := '{';
            head := 'HTTP/1.1 200 OK'#13#10'Content-Type: application/json'#13#10 +
            'Content-Length: 100'#13#10#13#10;
          end;
        cmUnauthorized:
          begin
            body := '{"error":{"message":"Incorrect API key provided",' +
              '"type":"invalid_request_error","code":"invalid_api_key"}}';
            head := FormatUtf8('HTTP/1.1 401 Unauthorized'#13#10 +
              'Content-Type: application/json'#13#10 +
              'Content-Length: %'#13#10#13#10'%', [length(body), body]);
          end;
        cmLarge:
          begin
            SetLength(body, 5000);
            FillCharFast(pointer(body)^, 5000, ord(' '));
            body[1] := '{';
            body[5000] := '}';
            head := FormatUtf8('HTTP/1.1 200 OK'#13#10 +
              'Content-Type: application/json'#13#10 +
              'Content-Length: %'#13#10#13#10'%', [length(body), body]);
          end;
      end;
      if head <> '' then
        client.SndLow(pointer(head), length(head));
      fReached.SetEvent;
      if fMode = cmTrickle then
      begin
        for i := 1 to 100 do
          if fRelease.WaitFor(50) then
            exit // the test is done (the event is consumed)
          else if not client.TrySndLow(pointer(body), 1) then
            break; // the client went away
      end;
      fRelease.WaitFor(15000); // stall until the test is done
    except
      // a failed accept: the test sees Count = 0
    end;
  finally
    client.Free;
  end;
end;


{ TCallCanceller }

constructor TCallCanceller.Create(aMock: TCallMock; const aCancel: ILlmCancel;
  aDelayMs: integer);
begin
  fMock := aMock;
  fCancel := aCancel;
  fDelayMs := aDelayMs;
  inherited Create(false);
end;

procedure TCallCanceller.Execute;
begin
  fMock.fReached.WaitFor(5000);
  SleepHiRes(fDelayMs);
  fCancel.Cancel;
end;


{ TCancelCounter }

procedure TCancelCounter.OnCancel;
begin
  inc(Calls);
end;


{ TDeltaCounter }

procedure TDeltaCounter.OnDelta(const aDelta: TLlmStreamDelta);
begin
  inc(Deltas);
  if Cancel <> nil then
    Cancel.Cancel;
end;

function TDeltaCounter.Halted: boolean;
begin
  result := (Cancel <> nil) and Cancel.Cancelled;
end;


{ helpers }

function MockConfig(aKind: TCallKind; aMock: TCallMock): TLlmProviderConfig;
begin
  if aKind = ckAnthropicStream then
    result := AnthropicConfig('key', 'm')
  else
    result := OpenAIConfig('key', 'm');
  result.BaseUrl := aMock.BaseUrl;
  result.TimeoutMs := 10000; // the limit a test does not look at
end;

function MockRequest(const aCancel: ILlmCancel): TLlmChatRequest;
var
  msgs: TLlmMessageDynArray;
begin
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'Hi');
  result := LlmChatRequest('m', msgs);
  result.Cancel := aCancel;
end;

function RunCall(aKind: TCallKind; const aConfig: TLlmProviderConfig;
  const aRequest: TLlmChatRequest; aDeltas: TDeltaCounter): TCallOutcome;
var
  client: ILlmClient;
  t0: Int64;
begin
  result.Raised := false;
  result.Kind := lekUnknown;
  result.PossiblySent := false;
  result.HttpStatus := 0;
  result.Body := '';
  result.Message := '';
  if aKind = ckAnthropicStream then
    client := TAnthropicClient.Create(aConfig)
  else
    client := TLlmClient.Create(aConfig);
  t0 := GetTickCount64;
  try
    if aKind = ckComplete then
      client.ChatComplete(aRequest)
    else if aDeltas <> nil then
      client.ChatStream(aRequest, aDeltas.OnDelta)
    else
      client.ChatStream(aRequest, nil);
  except
    on E: ELlmClient do
    begin
      result.Raised := true;
      result.Kind := E.Kind;
      result.PossiblySent := E.PossiblySent;
      result.HttpStatus := E.HttpStatus;
      result.Body := E.Body;
      result.Message := StringToUtf8(E.Message);
    end;
  end;
  result.TookMs := GetTickCount64 - t0;
end;

function KindName(aKind: TLlmErrorKind): RawUtf8;
begin
  result := FormatUtf8('%', [ord(aKind)]);
end;


{ TTestLlmCall }

procedure TTestLlmCall.CancelTokenWorks;
var
  token: ILlmCancel;
  a, b: TCancelCounter;
begin
  a := TCancelCounter.Create;
  b := TCancelCounter.Create;
  try
    token := NewLlmCancel;
    Check(not token.Cancelled, 'a new token is not cancelled');
    Check(token.Subscribe(a.OnCancel), 'subscribe a');
    Check(token.Subscribe(b.OnCancel), 'subscribe b');
    token.Unsubscribe(b.OnCancel);
    token.Cancel;
    token.Cancel;
    Check(token.Cancelled, 'cancelled');
    CheckEqual(a.Calls, 1, 'a subscriber is called once');
    CheckEqual(b.Calls, 0, 'an unsubscribed one is not called');
    Check(not token.Subscribe(b.OnCancel), 'no subscriber after the cancel');
    CheckEqual(b.Calls, 0, 'and it is not called either');
  finally
    a.Free;
    b.Free;
  end;
end;

procedure TTestLlmCall.CancelledBeforeTheStartIsNotSent;
var
  mock: TCallMock;
  token: ILlmCancel;
  o: TCallOutcome;
begin
  mock := TCallMock.Create(cmStall);
  try
    token := NewLlmCancel;
    token.Cancel;
    o := RunCall(ckComplete, MockConfig(ckComplete, mock), MockRequest(token),
      nil);
    Check(o.Raised, 'raises');
    CheckEqual(ord(o.Kind), ord(lekCancelled), 'lekCancelled');
    Check(not o.PossiblySent, 'not sent');
    SleepHiRes(200);
    CheckEqual(mock.Count, 0, 'the mock got no request');
  finally
    mock.Free;
  end;
end;

procedure TTestLlmCall.CancelWakesTheWait;
var
  k: TCallKind;
  mock: TCallMock;
  token: ILlmCancel;
  canceller: TCallCanceller;
  o: TCallOutcome;
  config: TLlmProviderConfig;
begin
  for k := low(k) to high(k) do
  begin
    mock := TCallMock.Create(cmStall);
    try
      token := NewLlmCancel;
      config := MockConfig(k, mock);
      config.TimeoutMs := 0; // the defaults: minutes, not this test
      canceller := TCallCanceller.Create(mock, token, 200);
      try
        o := RunCall(k, config, MockRequest(token), nil);
      finally
        canceller.WaitFor;
        canceller.Free;
      end;
      AddConsole('% cancelled after % ms: %', [CALL_KIND_NAME[k], o.TookMs,
        o.Message]);
      Check(o.Raised, 'raises');
      CheckEqual(ord(o.Kind), ord(lekCancelled), CALL_KIND_NAME[k] + ': kind');
      Check(o.PossiblySent, 'the request had left: possibly sent');
      CheckUtf8((o.TookMs >= 150) and (o.TookMs < 2500),
        '%: soon after the cancel: % ms', [CALL_KIND_NAME[k], o.TookMs]);
    finally
      mock.Free;
    end;
  end;
end;

procedure TTestLlmCall.CancelFromTheCallbackStopsTheEvents;
var
  mock: TCallMock;
  deltas: TDeltaCounter;
  o: TCallOutcome;
begin
  mock := TCallMock.Create(cmEventsThenStall);
  deltas := TDeltaCounter.Create;
  try
    deltas.Cancel := NewLlmCancel;
    o := RunCall(ckStream, MockConfig(ckStream, mock),
      MockRequest(deltas.Cancel), deltas);
    AddConsole('cancelled in the callback after % ms: %', [o.TookMs, o.Message]);
    CheckEqual(ord(o.Kind), ord(lekCancelled), 'kind');
    CheckEqual(deltas.Deltas, 1, 'the second event of the chunk is not sent');
    CheckUtf8(o.TookMs < 2500, 'at once, not after the 10 s: % ms', [o.TookMs]);
  finally
    deltas.Free;
    mock.Free;
  end;
end;

procedure TTestLlmCall.FirstByteTimeoutIsSorted;
var
  k: TCallKind;
  mock: TCallMock;
  config: TLlmProviderConfig;
  o: TCallOutcome;
begin
  for k := ckComplete to ckStream do
  begin
    mock := TCallMock.Create(cmStall);
    try
      config := MockConfig(k, mock);
      config.FirstByteTimeoutMs := 300;
      o := RunCall(k, config, MockRequest(nil), nil);
      AddConsole('% first byte after % ms: %', [CALL_KIND_NAME[k], o.TookMs,
        o.Message]);
      CheckEqual(ord(o.Kind), ord(lekTimeoutFirstByte), CALL_KIND_NAME[k]);
      Check(o.PossiblySent, 'possibly sent');
      CheckUtf8((o.TookMs >= 250) and (o.TookMs < 3000), '% ms', [o.TookMs]);
    finally
      mock.Free;
    end;
  end;
end;

procedure TTestLlmCall.IdleTimeoutIsSorted;
var
  mock: TCallMock;
  config: TLlmProviderConfig;
  deltas: TDeltaCounter;
  o: TCallOutcome;
begin
  mock := TCallMock.Create(cmEventsThenStall);
  deltas := TDeltaCounter.Create;
  try
    config := MockConfig(ckStream, mock);
    config.IdleTimeoutMs := 300;
    o := RunCall(ckStream, config, MockRequest(nil), deltas);
    AddConsole('idle after % ms: %', [o.TookMs, o.Message]);
    CheckEqual(ord(o.Kind), ord(lekTimeoutIdle), 'kind');
    CheckEqual(deltas.Deltas, 2, 'both events came before');
    CheckUtf8((o.TookMs >= 250) and (o.TookMs < 3000), '% ms', [o.TookMs]);
  finally
    deltas.Free;
    mock.Free;
  end;
end;

procedure TTestLlmCall.TotalTimeoutIsSorted;
var
  mode: TCallMockMode;
  mock: TCallMock;
  config: TLlmProviderConfig;
  o: TCallOutcome;
begin
  // cmTrickle: each byte comes well within the first-byte limit, only the
  // watchdog ends it; cmStall: the socket waits no longer than the total
  for mode := cmStall to cmTrickle do
    if mode <> cmEventsThenStall then
    begin
      mock := TCallMock.Create(mode);
      try
        config := MockConfig(ckComplete, mock);
        config.TotalTimeoutMs := 700;
        o := RunCall(ckComplete, config, MockRequest(nil), nil);
        AddConsole('total (mode %) after % ms: %', [ord(mode), o.TookMs,
          o.Message]);
        CheckEqual(ord(o.Kind), ord(lekTimeoutTotal), 'kind ' + KindName(o.Kind));
        CheckUtf8((o.TookMs >= 600) and (o.TookMs < 3000), '% ms', [o.TookMs]);
      finally
        mock.Free;
      end;
    end;
end;

procedure TTestLlmCall.ConnectFailureIsNotSent;
var
  listen: TCrtSocket;
  config: TLlmProviderConfig;
  o: TCallOutcome;
begin
  // a port that was just free: nothing listens there any more
  listen := TCrtSocket.Bind('127.0.0.1:0');
  config := OpenAIConfig('key', 'm');
  config.BaseUrl := FormatUtf8('http://127.0.0.1:%/v1', [listen.Port]);
  listen.Free;
  config.TimeoutMs := 3000;
  o := RunCall(ckComplete, config, MockRequest(nil), nil);
  AddConsole('connect after % ms: %', [o.TookMs, o.Message]);
  CheckEqual(ord(o.Kind), ord(lekConnect), 'kind');
  Check(not o.PossiblySent, 'not sent');
end;

procedure TTestLlmCall.StalledTlsHandshakeKeepsTheConnectLimit;
var
  mock: TCallMock;
  config: TLlmProviderConfig;
  o: TCallOutcome;
begin
  {$ifdef USE_OPENSSL}
  if not OpenSslInitialize then
  begin
    AddConsole('skipped: OpenSSL is not available');
    exit;
  end;
  {$endif USE_OPENSSL}
  mock := TCallMock.Create(cmSilent);
  try
    config := MockConfig(ckComplete, mock);
    config.BaseUrl := StringReplaceAll(config.BaseUrl, 'http:', 'https:');
    config.ConnectTimeoutMs := 500;
    o := RunCall(ckComplete, config, MockRequest(nil), nil);
    AddConsole('tls handshake after % ms: %', [o.TookMs, o.Message]);
    CheckEqual(ord(o.Kind), ord(lekConnect), 'kind ' + KindName(o.Kind));
    Check(not o.PossiblySent, 'not sent');
    CheckUtf8((o.TookMs >= 400) and (o.TookMs < 2500), '% ms', [o.TookMs]);
  finally
    mock.Free;
  end;
end;

procedure TTestLlmCall.HaltStopsTheToolCallsOfOneEvent;
const
  PARALLEL =
    'data: {"choices":[{"delta":{"tool_calls":[' +
    '{"index":0,"id":"a","function":{"name":"one","arguments":"{}"}},' +
    '{"index":1,"id":"b","function":{"name":"two","arguments":"{}"}}]}}]}'#10#10;
var
  deltas: TDeltaCounter;
  sse: TLlmSseStream;
  body: RawUtf8;
begin
  deltas := TDeltaCounter.Create;
  sse := TLlmSseStream.Create(deltas.OnDelta);
  try
    deltas.Cancel := NewLlmCancel;
    sse.OnHalt := deltas.Halted;
    body := PARALLEL;
    sse.Write(pointer(body)^, length(body));
    CheckEqual(deltas.Deltas, 1, 'the second call of the event is not sent');
  finally
    sse.Free;
    deltas.Free;
  end;
end;

procedure TTestLlmCall.HttpErrorKeepsStatusAndBody;
var
  mock: TCallMock;
  o: TCallOutcome;
begin
  mock := TCallMock.Create(cmUnauthorized);
  try
    o := RunCall(ckComplete, MockConfig(ckComplete, mock), MockRequest(nil),
      nil);
    CheckEqual(ord(o.Kind), ord(lekHttpStatus), 'kind');
    CheckEqual(o.HttpStatus, 401, 'status');
    Check(PosEx('invalid_api_key', o.Body) > 0, 'body');
    Check(o.PossiblySent, 'possibly sent');
  finally
    mock.Free;
  end;
end;

procedure TTestLlmCall.MaxResponseBytesStopsALargeAnswer;
var
  mock: TCallMock;
  config: TLlmProviderConfig;
  o: TCallOutcome;
begin
  mock := TCallMock.Create(cmLarge);
  try
    config := MockConfig(ckComplete, mock);
    config.MaxResponseBytes := 1000;
    o := RunCall(ckComplete, config, MockRequest(nil), nil);
    CheckEqual(ord(o.Kind), ord(lekProtocol), 'kind');
    Check(PosEx('MaxResponseBytes', o.Message) > 0, Utf8ToString(o.Message));
  finally
    mock.Free;
  end;
end;

end.
