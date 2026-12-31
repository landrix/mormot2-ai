// - tests of the HTTP proxy of mormot.ai.llm (TLlmProviderConfig.Proxy) and of
// LlmGet, against a small CONNECT proxy and a small provider on 127.0.0.1
// - the Oracle* methods come first: they use mORMot's own socket and show what
// its tunnel does (login, refusal, time limit, abort); the statements of
// mormot.ai.llm about a proxy rest on them and on the client tests below
unit test.llm.proxy;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.buffers,
  mormot.core.test,
  mormot.crypt.secure,
  mormot.crypt.factory,
  mormot.crypt.x509,
  {$ifdef OSPOSIX}
  mormot.lib.openssl11,
  {$endif OSPOSIX}
  mormot.net.sock,
  mormot.net.http,
  mormot.net.client,
  mormot.ai.llm.types,
  mormot.ai.llm,
  mormot.ai.llm.openai,
  mormot.ai.llm.responses,
  mormot.ai.llm.anthropic;

type
  TTestLlmProxy = class(TSynTestCase)
  protected
    fTlsState: integer; // 0 = not tried, 1 = ready, -1 = not available
    fTlsDir: TFileName;
    fCertFile, fKeyFile: RawUtf8;
    function TlsReady: boolean;
    procedure CheckNoLogin(const aText, aWhere: RawUtf8);
    procedure CheckNoSecret(const aText, aWhere: RawUtf8);
  public
    destructor Destroy; override;
  published
    /// mORMot: a tunnel without and with a Basic login
    procedure OracleTunnel;
    /// mORMot: 407, 502, a closed and an unreachable proxy all raise, and the
    // message tells neither the status nor the login
    procedure OracleRefusals;
    /// mORMot: the socket timeout ends a silent proxy, not a trickling one
    procedure OracleTimeouts;
    /// mORMot: Abort from another thread wakes the wait for the proxy
    procedure OracleAbort;
    /// mORMot: no TLS to the proxy and to the target at once
    procedure OracleTlsProxy;
    /// one proxy address is taken, everything else refused without quoting it
    procedure ProxyIsParsed;
    /// the three clients, streamed or not, and LlmGet through a tunnel
    procedure ClientsUseTheTunnel;
    /// a certificate not trusted is refused through the tunnel as well
    // - POSIX (OpenSSL) only: with the certificate trusted, the name in it is
    //   checked against the provider's; for the TLS of Windows there is only
    //   a manual run (README)
    procedure CertificateIsCheckedThroughTheTunnel;
    /// an http provider behind a proxy: no tunnel, the proxy gets the request
    procedure PlainHttpGoesToTheProxy;
    /// without Proxy the connection is direct, also where mORMot's own choice
    // of a proxy would take one
    procedure EmptyProxyIsDirect;
    /// each failure of the proxy: lekConnect, not sent, no login in the text
    procedure ProxyFailuresAreSorted;
    /// time limits and cancel during the proxy handshake and the TLS one after
    procedure LimitsCoverTheProxyHandshake;
    /// a cancel between Create and the connection is not lost
    procedure EarlyCancelIsNotLost;
    /// LlmGet: request line, bearer, no Idempotency-Key, status and body
    procedure GetAnswers;
    /// LlmGet: MaxResponseBytes, first byte, total time limit, cancel
    procedure GetKeepsTheLimits;
  end;


implementation

const
  LOGIN_USER = 'hans.meier';
  LOGIN_PASSWORD = 'p@ss/w+rd:1%';
  /// user and password as they stand in the setting
  LOGIN_URI = 'hans.meier:p%40ss%2Fw+rd:1%25';
  /// the key of every client here
  API_KEY = 'the-key';

type
  /// what the proxy does with a request head
  TProxyMode = (
    pmTunnel,       // 200, then relay to the target
    pmLogin,        // 407 without the right Basic login, else as pmTunnel
    pmBadGateway,   // 502
    pmClose,        // closes without an answer
    pmSilent,       // no answer
    pmTrickle,      // one header byte every 50 ms, never complete
    pmTunnelSilent, // 200, then nothing: the TLS handshake stalls
    pmAnswer);      // answers an absolute-URI request itself

  /// what the provider does with a request
  TTargetMode = (
    tmAnswer,
    tmPaymentRequired, // 402 with a JSON error
    tmLarge,           // 200 with 5000 bytes
    tmStall);          // no answer

  /// one request as a mock read it
  TSeenRequest = record
    Line, Headers, Body: RawUtf8;
  end;

  /// a mock on 127.0.0.1, one connection after the other
  TMockServer = class(TThread)
  protected
    fListen: TCrtSocket;
    fTls, fStop: boolean;
    fLock: TOSLock;
    fSeen: TSeenRequest;
    fCount, fAccepted: integer;
    fReached: TSynEvent;
    fAbortDelayMs: integer; // of TLater, after fReached
    procedure Execute; override;
    procedure Serve(aClient: TCrtSocket); virtual; abstract;
    procedure ReadRequest(aClient: TCrtSocket; aWithBody: boolean;
      out aSeen: TSeenRequest);
    procedure Send(aClient: TCrtSocket; const aText: RawUtf8);
    procedure Stall;
  public
    constructor Create(const aCertFile, aKeyFile: RawUtf8);
    destructor Destroy; override;
    function Port: RawUtf8;
    /// the last request
    function Seen: TSeenRequest;
    /// requests read so far
    property Count: integer read fCount;
    /// connections accepted so far, also those that sent nothing
    property Accepted: integer read fAccepted;
  end;

  /// the provider: answers the three wires and /v1/balance
  TMockTarget = class(TMockServer)
  protected
    fMode: TTargetMode;
    procedure Serve(aClient: TCrtSocket); override;
  public
    constructor Create(aMode: TTargetMode; const aCertFile: RawUtf8 = '';
      const aKeyFile: RawUtf8 = '');
  end;

  /// the proxy
  TMockProxy = class(TMockServer)
  protected
    fMode: TProxyMode;
    fTargetPort: RawUtf8;
    procedure Serve(aClient: TCrtSocket); override;
    procedure Relay(aClient: TCrtSocket);
  public
    constructor Create(aMode: TProxyMode; const aTargetPort: RawUtf8 = '');
  end;

  /// collects the log of every client socket, and - when Trust is set -
  // switches the certificate check off, in the line mORMot logs between the
  // tunnel and the TLS handshake: the clients have no such setting
  TSocketHook = class
  protected
    fLock: TOSLock;
    fText: RawUtf8;
    procedure OnLog(Level: TSynLogLevel; const Fmt: RawUtf8;
      const Args: array of const; Instance: TObject = nil);
  public
    Trust: boolean;
    CaFile: RawUtf8;
    constructor Create;
    destructor Destroy; override;
    function Text: RawUtf8;
  end;

  /// aborts a socket, or cancels a token, a while after a mock was reached
  TLater = class(TThread)
  protected
    fMock: TMockServer;
    fSock: TCrtSocket;
    fCancel: ILlmCancel;
    fCall: TLlmCall;
    procedure StopWithLostAbort;
    procedure Execute; override;
  public
    /// when the socket of aCall could be aborted again
    ReachableAt: Int64;
    constructor Create(aMock: TMockServer; aSock: TCrtSocket;
      const aCancel: ILlmCancel; aCall: TLlmCall = nil);
  end;

  /// opens the protected fields of a call
  TOpenCall = class(TLlmCall);

  TStreamText = class
  public
    Text: RawUtf8;
    procedure OnDelta(const aDelta: TLlmStreamDelta);
  end;

  TWire = (wOpenAI, wResponses, wAnthropic, wGet);

  TOutcome = record
    Text: RawUtf8; // the answer
    Raised: boolean;
    Kind: TLlmErrorKind;
    PossiblySent: boolean;
    HttpStatus: integer;
    Body, Message: RawUtf8;
    TookMs: Int64;
  end;

const
  WIRE_NAME: array[TWire] of RawUtf8 = (
    'OpenAI', 'Responses', 'Anthropic', 'LlmGet');
  WIRE_PATH: array[TWire] of RawUtf8 = (
    '/v1/chat/completions', '/v1/responses', '/v1/messages', '/v1/balance');
  MODE_NAME: array[TProxyMode] of RawUtf8 = ('tunnel', 'login', '502',
    'closed', 'silent', 'trickle', 'tunnel then silent', 'answer');

  BALANCE = '{"balance":"12.50"}';
  PAYMENT = '{"error":{"code":"balance_locked"}}';

  RESPONSES_DONE = '{"id":"r1","object":"response","status":"completed",' +
    '"output":[{"type":"message","role":"assistant","content":' +
    '[{"type":"output_text","text":"pong"}]}],' +
    '"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}';

function LoginBase64: RawUtf8;
begin
  result := BinToBase64(LOGIN_USER + ':' + LOGIN_PASSWORD);
end;

function JsonAnswer(aStatus: integer; const aBody: RawUtf8): RawUtf8;
begin
  result := FormatUtf8('HTTP/1.1 % %'#13#10'Content-Type: application/json'#13#10 +
    'Content-Length: %'#13#10'Connection: close'#13#10#13#10'%',
    [aStatus, StatusCodeToText(aStatus)^, length(aBody), aBody]);
end;

function SseAnswer(const aEvents: RawUtf8): RawUtf8;
begin
  result := FormatUtf8('HTTP/1.1 200 OK'#13#10 +
    'Content-Type: text/event-stream'#13#10'Transfer-Encoding: chunked'#13#10 +
    'Connection: close'#13#10#13#10'%'#13#10'%'#13#10'0'#13#10#13#10,
    [StringToUtf8(IntToHex(length(aEvents), 1)), aEvents]);
end;

// the provider's 'pong' on each wire, or the balance
function PongFor(const aSeen: TSeenRequest): RawUtf8;
var
  stream: boolean;
begin
  stream := PosEx('"stream":true', aSeen.Body) > 0;
  if PosEx('/v1/balance ', aSeen.Line) > 0 then
    result := JsonAnswer(200, BALANCE)
  else if PosEx('/v1/responses ', aSeen.Line) > 0 then
    if stream then
      result := SseAnswer(
        'event: response.output_text.delta'#10 +
        'data: {"type":"response.output_text.delta","delta":"pong"}'#10#10 +
        'event: response.completed'#10 +
        'data: {"type":"response.completed","response":' + RESPONSES_DONE +
        '}'#10#10)
    else
      result := JsonAnswer(200, RESPONSES_DONE)
  else if PosEx('/v1/messages ', aSeen.Line) > 0 then
    if stream then
      result := SseAnswer(
        'event: message_start'#10'data: {"type":"message_start","message":' +
        '{"id":"m1","type":"message","role":"assistant","content":[],' +
        '"usage":{"input_tokens":1,"output_tokens":1}}}'#10#10 +
        'event: content_block_start'#10'data: {"type":"content_block_start",' +
        '"index":0,"content_block":{"type":"text","text":""}}'#10#10 +
        'event: content_block_delta'#10'data: {"type":"content_block_delta",' +
        '"index":0,"delta":{"type":"text_delta","text":"pong"}}'#10#10 +
        'event: content_block_stop'#10 +
        'data: {"type":"content_block_stop","index":0}'#10#10 +
        'event: message_delta'#10'data: {"type":"message_delta","delta":' +
        '{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}'#10#10 +
        'event: message_stop'#10'data: {"type":"message_stop"}'#10#10)
    else
      result := JsonAnswer(200, '{"id":"m1","type":"message",' +
        '"role":"assistant","content":[{"type":"text","text":"pong"}],' +
        '"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}')
  else if stream then
    result := SseAnswer(
      'data: {"choices":[{"index":0,"delta":{"content":"pong"},' +
      '"finish_reason":"stop"}]}'#10#10'data: [DONE]'#10#10)
  else
    result := JsonAnswer(200, '{"choices":[{"index":0,"message":' +
      '{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}');
end;

// the value of one header, '' when it was not sent
function HeaderOf(const aSeen: TSeenRequest; const aName: RawUtf8): RawUtf8;
begin
  FindNameValue(aSeen.Headers, pointer(UpperCase(aName) + ':'), result);
end;


{ TMockServer }

constructor TMockServer.Create(const aCertFile, aKeyFile: RawUtf8);
begin
  fLock.Init;
  fReached := TSynEvent.Create;
  fAbortDelayMs := 200;
  fTls := aCertFile <> '';
  fListen := TCrtSocket.Create(5000);
  if fTls then
  begin
    fListen.TLS.CertificateFile := aCertFile;
    fListen.TLS.PrivateKeyFile := aKeyFile;
  end;
  fListen.OpenBind('127.0.0.1', '0', {doBind=}true, fTls);
  inherited Create(false);
end;

destructor TMockServer.Destroy;
begin
  fStop := true;
  if fListen <> nil then
    fListen.Close; // wakes a pending accept
  inherited Destroy; // waits for Execute
  fListen.Free;
  fReached.Free;
  fLock.Done;
end;

function TMockServer.Port: RawUtf8;
begin
  result := fListen.Port;
end;

function TMockServer.Seen: TSeenRequest;
begin
  fLock.Lock;
  result := fSeen;
  fLock.UnLock;
end;

procedure TMockServer.Execute;
var
  client: TCrtSocket;
begin
  while not fStop do
  begin
    client := nil;
    try
      try
        client := fListen.AcceptIncoming(nil);
        if client = nil then
          exit;
        inc(fAccepted);
        client.ReceiveTimeout := 5000;
        if fTls then
        begin
          client.TLS := fListen.TLS;
          client.DoTlsAfter(cstaAccept);
        end;
        Serve(client);
      except
        // e.g. a client that refused our certificate or went away
      end;
    finally
      client.Free;
    end;
  end;
end;

procedure TMockServer.ReadRequest(aClient: TCrtSocket; aWithBody: boolean;
  out aSeen: TSeenRequest);
var
  line: RawUtf8;
  len: integer;
begin
  aClient.SockRecvLn(aSeen.Line);
  repeat
    aClient.SockRecvLn(line);
    if line <> '' then
      aSeen.Headers := aSeen.Headers + line + #13#10;
  until line = '';
  if aWithBody then
  begin
    len := GetInteger(pointer(HeaderOf(aSeen, 'Content-Length')));
    if len > 0 then
    begin
      SetLength(aSeen.Body, len);
      // the accepted socket reads through its SockIn buffer, as the head did
      aClient.SockInRead(pointer(aSeen.Body), len);
    end;
  end;
  fLock.Lock;
  fSeen := aSeen;
  inc(fCount);
  fLock.UnLock;
end;

procedure TMockServer.Send(aClient: TCrtSocket; const aText: RawUtf8);
begin
  aClient.SndLow(pointer(aText), length(aText));
end;

procedure TMockServer.Stall;
var
  stop: Int64;
begin
  stop := GetTickCount64 + 15000;
  while not fStop and
        (GetTickCount64 < stop) do
    SleepHiRes(5);
end;


{ TMockTarget }

constructor TMockTarget.Create(aMode: TTargetMode; const aCertFile,
  aKeyFile: RawUtf8);
begin
  fMode := aMode;
  inherited Create(aCertFile, aKeyFile);
end;

procedure TMockTarget.Serve(aClient: TCrtSocket);
var
  seen: TSeenRequest;
  large: RawUtf8;
begin
  ReadRequest(aClient, {withbody=}true, seen);
  fReached.SetEvent;
  case fMode of
    tmAnswer:
      Send(aClient, PongFor(seen));
    tmPaymentRequired:
      Send(aClient, JsonAnswer(402, PAYMENT));
    tmLarge:
      begin
        SetLength(large, 5000);
        FillCharFast(pointer(large)^, 5000, ord(' '));
        large[1] := '{';
        large[5000] := '}';
        Send(aClient, JsonAnswer(200, large));
      end;
    tmStall:
      Stall;
  end;
end;


{ TMockProxy }

constructor TMockProxy.Create(aMode: TProxyMode; const aTargetPort: RawUtf8);
begin
  fMode := aMode;
  fTargetPort := aTargetPort;
  inherited Create('', '');
end;

procedure TMockProxy.Serve(aClient: TCrtSocket);
var
  seen: TSeenRequest;
  drip: RawUtf8;
  connect: boolean;
  i: integer;
begin
  // a CONNECT has no body, and what follows it belongs to the tunnel
  ReadRequest(aClient, fMode = pmAnswer, seen);
  connect := copy(seen.Line, 1, 8) = 'CONNECT ';
  fReached.SetEvent;
  case fMode of
    pmLogin:
      if HeaderOf(seen, 'Proxy-Authorization') <> 'Basic ' + LoginBase64 then
      begin
        Send(aClient, 'HTTP/1.1 407 Proxy Authentication Required'#13#10 +
          'Proxy-Authenticate: Basic realm="mock"'#13#10 +
          'Content-Length: 0'#13#10'Connection: close'#13#10#13#10);
        exit;
      end;
    pmBadGateway:
      begin
        Send(aClient, 'HTTP/1.1 502 Bad Gateway'#13#10'Content-Length: 0'#13#10 +
          'Connection: close'#13#10#13#10);
        exit;
      end;
    pmClose:
      exit;
    pmSilent:
      begin
        Stall;
        exit;
      end;
    pmTrickle:
      begin
        Send(aClient, 'HTTP/1.1 200 OK'#13#10'X-Trickle: ');
        drip := 'a'; // PAnsiChar('a') is no text for Delphi 7
        for i := 1 to 300 do // 15 seconds at most
          if fStop or
             not aClient.TrySndLow(pointer(drip), 1) then
            break
          else
            SleepHiRes(50);
        exit;
      end;
    pmAnswer:
      begin
        Send(aClient, PongFor(seen));
        exit;
      end;
  end;
  if not connect then
    exit;
  Send(aClient, 'HTTP/1.1 200 Connection established'#13#10 +
    'Via: 1.1 mock'#13#10#13#10);
  if fMode = pmTunnelSilent then
    Stall
  else
    Relay(aClient);
end;

procedure TMockProxy.Relay(aClient: TCrtSocket);
var
  target: TCrtSocket;
  tmp: array[0..16383] of byte;

  // false once one side is closed
  function Pump(aFrom, aTo: TCrtSocket): boolean;
  var
    len: integer;
  begin
    result := true;
    if aFrom.Sock.WaitFor(2, [neRead]) = [] then
      exit;
    len := SizeOf(tmp);
    result := (aFrom.Sock.Recv(@tmp, len) = nrOk) and
              (len > 0) and
              aTo.TrySndLow(@tmp, len);
  end;

begin
  // whatever host was asked for: the test names one that does not exist
  target := TCrtSocket.Open('127.0.0.1', fTargetPort);
  try
    while not fStop and
          Pump(aClient, target) and
          Pump(target, aClient) do
      ;
  finally
    target.Free;
  end;
end;


{ TSocketHook }

constructor TSocketHook.Create;
begin
  fLock.Init;
  OnHttpClientSocketLog := OnLog;
end;

destructor TSocketHook.Destroy;
begin
  OnHttpClientSocketLog := nil;
  fLock.Done;
  inherited Destroy;
end;

procedure TSocketHook.OnLog(Level: TSynLogLevel; const Fmt: RawUtf8;
  const Args: array of const; Instance: TObject);
var
  line: RawUtf8;
begin
  line := FormatUtf8(Fmt, Args);
  fLock.Lock;
  fText := fText + line + #10;
  fLock.UnLock;
  if (PosEx('via proxy CONNECT', line) > 0) and
     (Instance <> nil) and
     Instance.InheritsFrom(TCrtSocket) then
  begin
    // set only what a test asks for: otherwise the value the client left there
    // must count, or a wrong one would go unseen
    if Trust then
      TCrtSocket(Instance).TLS.IgnoreCertificateErrors := true;
    if CaFile <> '' then
      TCrtSocket(Instance).TLS.CACertificatesFile := CaFile;
  end;
end;

function TSocketHook.Text: RawUtf8;
begin
  fLock.Lock;
  result := fText;
  fLock.UnLock;
end;


{ TLater }

constructor TLater.Create(aMock: TMockServer; aSock: TCrtSocket;
  const aCancel: ILlmCancel; aCall: TLlmCall);
begin
  fCall := aCall;
  fMock := aMock;
  fSock := aSock;
  fCancel := aCancel;
  inherited Create(false);
end;

procedure TLater.StopWithLostAbort;
var
  call: TOpenCall;
  real, decoy: THttpClientSocket;
begin
  // stop the call while another socket stands in for its own: whatever is
  // aborted meanwhile is lost to the connection
  call := TOpenCall(fCall);
  decoy := THttpClientSocket.Create(1000);
  try
    call.fLock.Lock;
    real := call.fSock;
    call.fSock := decoy;
    call.fTripped := lekCancelled;
    call.fLock.UnLock;
    call.Watch; // wakes the watchdog, as Trip does
    SleepHiRes(150);
    call.fLock.Lock;
    call.fSock := real;
    // not TThread.GetTickCount64: another clock with FPC 3.2.4 on macOS
    ReachableAt := mormot.core.os.GetTickCount64;
    call.fLock.UnLock;
    // no wake here: from now on only a repeated Abort ends the connect
  finally
    decoy.Free;
  end;
end;

procedure TLater.Execute;
begin
  fMock.fReached.WaitFor(5000);
  SleepHiRes(fMock.fAbortDelayMs);
  if fSock <> nil then
    fSock.Abort;
  if fCancel <> nil then
    fCancel.Cancel;
  if fCall <> nil then
    StopWithLostAbort;
end;


{ TStreamText }

procedure TStreamText.OnDelta(const aDelta: TLlmStreamDelta);
begin
  Text := Text + aDelta.ContentDelta;
end;


{ helpers }

function ConfigFor(aWire: TWire; const aBaseUrl, aProxy: RawUtf8): TLlmProviderConfig;
begin
  if aWire = wAnthropic then
    result := AnthropicConfig(API_KEY, 'm')
  else
    result := OpenAIConfig(API_KEY, 'm');
  result.BaseUrl := aBaseUrl;
  result.Proxy := aProxy;
  result.TimeoutMs := 10000; // the limit a test does not look at
end;

function CallWire(aWire: TWire; aStream: boolean; const aConfig: TLlmProviderConfig;
  const aCancel: ILlmCancel = nil): TOutcome;
var
  client: ILlmClient;
  msgs: TLlmMessageDynArray;
  request: TLlmChatRequest;
  response: TLlmChatResponse;
  deltas: TStreamText;
  t0: Int64;
begin
  result.Text := '';
  result.Raised := false;
  result.Kind := lekUnknown;
  result.PossiblySent := true;
  result.HttpStatus := 0;
  result.Body := '';
  result.Message := '';
  deltas := TStreamText.Create;
  t0 := GetTickCount64;
  try
    try
      if aWire = wGet then
        result.Text := LlmGet(aConfig, '/balance', aCancel)
      else
      begin
        case aWire of
          wOpenAI:
            client := TLlmClient.Create(aConfig);
          wResponses:
            client := TResponsesClient.Create(aConfig);
          wAnthropic:
            client := TAnthropicClient.Create(aConfig);
        end;
        SetLength(msgs, 1);
        msgs[0] := LlmMessage(lrUser, 'ping');
        request := LlmChatRequest('m', msgs);
        request.Cancel := aCancel;
        if aStream then
        begin
          client.ChatStream(request, deltas.OnDelta);
          result.Text := deltas.Text;
        end
        else
        begin
          response := client.ChatComplete(request);
          result.Text := response.Content;
        end;
      end;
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
  finally
    deltas.Free;
  end;
  result.TookMs := GetTickCount64 - t0;
end;

// a port nothing listens on any more
function FreePort: RawUtf8;
var
  listen: TCrtSocket;
begin
  listen := TCrtSocket.Bind('127.0.0.1:0');
  result := listen.Port;
  listen.Free;
end;

// mORMot's own CONNECT without any TLS: '' once connected, else the message
// - TCrtSocket, since THttpClientSocket opens no tunnel towards an http URI
function OracleConnect(const aProxy: RawUtf8; aTimeoutMs: integer;
  out aTookMs: Int64; aAbortWhenReached: TMockServer = nil): RawUtf8;
var
  sock: TCrtSocket;
  later: TLater;
  t0: Int64;
begin
  result := '';
  later := nil;
  sock := TCrtSocket.Create(aTimeoutMs);
  if aAbortWhenReached <> nil then
    later := TLater.Create(aAbortWhenReached, sock, nil);
  t0 := GetTickCount64;
  try
    sock.Tunnel.From(aProxy);
    sock.ConnectUri('http://oracle.test:443/');
  except
    on E: Exception do
      result := FormatUtf8('% %', [E.ClassType, E.Message]);
  end;
  aTookMs := GetTickCount64 - t0;
  if later <> nil then
  begin
    later.WaitFor;
    later.Free;
  end;
  sock.Free;
end;


{ TTestLlmProxy }

destructor TTestLlmProxy.Destroy;
begin
  if fTlsDir <> '' then
    DirectoryDelete(fTlsDir, FILES_ALL, {DeleteOnlyFilesNotDirectory=}false);
  inherited Destroy;
end;

function TTestLlmProxy.TlsReady: boolean;
var
  cert: ICryptCert;
begin
  if fTlsState = 0 then
  begin
    fTlsState := -1;
    {$ifdef OSPOSIX} // on Windows the TLS of the system does, without OpenSSL
    if not OpenSslInitialize then
    begin
      AddConsole('TLS parts skipped: OpenSSL is not available');
      result := false;
      exit;
    end;
    {$endif OSPOSIX}
    cert := CryptCertX509[caaES256].New;
    cert.Generate([cuTlsServer, cuDigitalSignature], 'oracle.test', nil);
    fTlsDir := TemporaryFileName;
    ForceDirectories(fTlsDir);
    fCertFile := StringToUtf8(MakePath([fTlsDir, 'proxy.pem']));
    fKeyFile := StringToUtf8(MakePath([fTlsDir, 'proxy.key']));
    FileFromString(cert.Save(cccCertOnly, '', ccfPem), Utf8ToString(fCertFile));
    FileFromString(cert.Save(cccPrivateKeyOnly, '', ccfPem),
      Utf8ToString(fKeyFile));
    fTlsState := 1;
  end;
  result := fTlsState = 1;
end;

procedure TTestLlmProxy.CheckNoLogin(const aText, aWhere: RawUtf8);
begin
  CheckUtf8((PosEx('hans', aText) = 0) and (PosEx('p@ss', aText) = 0) and
    (PosEx('p%40', aText) = 0) and (PosEx('w+rd', aText) = 0) and
    (PosEx(LoginBase64, aText) = 0), '%: the login is in %', [aWhere, aText]);
end;

procedure TTestLlmProxy.CheckNoSecret(const aText, aWhere: RawUtf8);
begin
  CheckNoLogin(aText, aWhere);
  CheckUtf8((PosEx(API_KEY, aText) = 0) and (PosEx('Bearer', aText) = 0),
    '%: the key is in %', [aWhere, aText]);
end;

procedure TTestLlmProxy.OracleTunnel;
var
  target: TMockTarget;
  proxy: TMockProxy;
  sock: THttpClientSocket;
  tls: TNetTlsContext;
  tunnel: TUri;
  withlogin: boolean;
  status: integer;
begin
  if not TlsReady then
    exit;
  for withlogin := false to true do
  begin
    target := TMockTarget.Create(tmAnswer, fCertFile, fKeyFile);
    proxy := TMockProxy.Create(pmTunnel, target.Port);
    try
      Check(tunnel.From('http://127.0.0.1:' + proxy.Port));
      if withlogin then
      begin
        tunnel.User := LOGIN_USER;
        tunnel.Password := LOGIN_PASSWORD;
      end;
      InitNetTlsContext(tls);
      tls.IgnoreCertificateErrors := true; // self-signed test certificate
      // the host does not exist: only the proxy resolves it
      sock := THttpClientSocket.Open('oracle.test', '443', nlTcp, 5000,
        {aTLS=}true, @tls, @tunnel);
      try
        status := sock.Get('/v1/balance');
        CheckEqual(status, 200, 'status through the tunnel');
        CheckEqual(sock.Content, BALANCE, 'body through the tunnel');
      finally
        sock.Free;
      end;
      AddConsole('proxy read: % | %', [proxy.Seen.Line,
        StringReplaceAll(proxy.Seen.Headers, #13#10, ' ')]);
      CheckEqual(proxy.Seen.Line, 'CONNECT oracle.test:443 HTTP/1.0');
      if withlogin then
        CheckEqual(HeaderOf(proxy.Seen, 'Proxy-Authorization'),
          'Basic ' + LoginBase64, 'Basic login')
      else
        CheckEqual(proxy.Seen.Headers, '', 'no header at all');
      CheckEqual(target.Seen.Line, 'GET /v1/balance HTTP/1.1');
      CheckEqual(HeaderOf(target.Seen, 'Proxy-Authorization'), '',
        'the login stays with the proxy');
    finally
      proxy.Free;
      target.Free;
    end;
  end;
end;

procedure TTestLlmProxy.OracleRefusals;
var
  mode: TProxyMode;
  proxy: TMockProxy;
  msg: RawUtf8;
  took: Int64;
begin
  for mode := pmLogin to pmClose do
  begin
    proxy := TMockProxy.Create(mode);
    try
      msg := OracleConnect('http://hans:geheim@127.0.0.1:' + proxy.Port, 5000,
        took);
      AddConsole('% after % ms: %', [MODE_NAME[mode], took, msg]);
      Check(PosEx('ENetSock', msg) > 0, 'raises');
      Check(PosEx('http://127.0.0.1:' + proxy.Port, msg) > 0, 'names the proxy');
      Check(PosEx('geheim', msg) = 0, 'not the password');
      Check(PosEx('hans', msg) = 0, 'nor the user');
      // the caller cannot tell a missing login from a broken gateway
      msg := StringReplaceAll(msg, proxy.Port, '');
      CheckUtf8((PosEx('407', msg) = 0) and (PosEx('502', msg) = 0),
        'the status is not in the message: %', [msg]);
    finally
      proxy.Free;
    end;
  end;
  msg := OracleConnect('http://hans:geheim@127.0.0.1:' + FreePort, 3000, took);
  AddConsole('unreachable after % ms: %', [took, msg]);
  Check(PosEx('ENetSock', msg) > 0, 'raises');
  Check(PosEx('geheim', msg) = 0, 'not the password');
end;

procedure TTestLlmProxy.OracleTimeouts;
var
  proxy: TMockProxy;
  msg: RawUtf8;
  took: Int64;
begin
  proxy := TMockProxy.Create(pmSilent);
  try
    msg := OracleConnect('http://127.0.0.1:' + proxy.Port, 500, took);
    AddConsole('silent after % ms: %', [took, msg]);
    Check(msg <> '', 'raises');
    CheckUtf8((took >= 400) and (took < 2500), 'the 500 ms apply: %', [took]);
  finally
    proxy.Free;
  end;
  // each byte comes within the 500 ms, so they never pass: only Abort ends it
  proxy := TMockProxy.Create(pmTrickle);
  try
    proxy.fAbortDelayMs := 1500;
    msg := OracleConnect('http://127.0.0.1:' + proxy.Port, 500, took, proxy);
    AddConsole('trickle after % ms: %', [took, msg]);
    CheckUtf8(took >= 1500, 'no limit for the whole answer: %', [took]);
    // the status line had come: mORMot takes the end of the data for the end of
    // the header and raises nothing - TLlmCall.Connect therefore looks whether
    // it was stopped after every connect
    CheckEqual(msg, '', 'an aborted tunnel passes for an open one');
  finally
    proxy.Free;
  end;
end;

procedure TTestLlmProxy.OracleAbort;
var
  proxy: TMockProxy;
  msg: RawUtf8;
  took: Int64;
begin
  proxy := TMockProxy.Create(pmSilent);
  try
    msg := OracleConnect('http://127.0.0.1:' + proxy.Port, 10000, took, proxy);
    AddConsole('aborted after % ms: %', [took, msg]);
    Check(msg <> '', 'raises');
    CheckUtf8((took >= 150) and (took < 2500), 'soon after Abort: %', [took]);
  finally
    proxy.Free;
  end;
end;

procedure TTestLlmProxy.OracleTlsProxy;
var
  sock: THttpClientSocket;
  msg: RawUtf8;
begin
  sock := THttpClientSocket.Create(1000);
  try
    try
      sock.Tunnel.From('https://127.0.0.1:' + FreePort);
      sock.ConnectUri('https://oracle.test/');
    except
      on E: Exception do
        msg := StringToUtf8(E.Message);
    end;
  finally
    sock.Free;
  end;
  AddConsole('TLS proxy: %', [msg]);
  Check(PosEx('dual TLS', msg) > 0, 'refused before connecting');
end;

procedure TTestLlmProxy.ProxyIsParsed;
const
  BAD: array[0..19] of RawUtf8 = (
    'http://',
    'http://hans:geheim/x@127.0.0.1:8080',  // / ? # @ not percent-encoded
    'http://hans:1234/geheim@127.0.0.1:8080',
    'http://hans:geheim?x@127.0.0.1:8080',
    'http://hans:12#geheim@127.0.0.1:8080',
    'http://hans:geheim@x@127.0.0.1:8080',
    'https://hans:geheim@127.0.0.1:8443',   // TLS to the proxy itself
    'https://127.0.0.1',
    'socks5://hans:geheim@127.0.0.1:1080',
    'ws://127.0.0.1:8080',
    'http://hans:12ab',                     // the host was forgotten
    'http://127.0.0.1:0',
    'http://127.0.0.1:80800',
    'http://127.0.0.1:8080/proxy.pac',
    'a.example:8080;b.example:8080',        // one proxy, not a list
    'a.example:80;b',
    'a.example;b.example',
    'http=a.example:8080;https=b.example:8080',
    'a.example b.example:8080',
    'http://unix:/tmp/geheim.sock:/');
var
  u: TUri;
  i: PtrInt;
  config: TLlmProviderConfig;
  o: TOutcome;
begin
  Check(LlmParseProxy('proxy.example:8080', u));
  CheckEqual(u.URI, 'http://proxy.example:8080/');
  Check(LlmParseProxy('http://proxy.example/', u));
  CheckEqual(u.Port, '80');
  CheckEqual(u.User, '');
  Check(LlmParseProxy('http://[::1]:3128', u));
  CheckEqual(u.Server, '[::1]');
  Check(LlmParseProxy('http://' + LOGIN_URI + '@proxy.example:8080', u));
  CheckEqual(u.User, LOGIN_USER);
  CheckEqual(u.Password, LOGIN_PASSWORD, 'percent-decoded, + stays');
  CheckEqual(u.Server, 'proxy.example');
  for i := 0 to high(BAD) do
  begin
    Check(not LlmParseProxy(BAD[i], u), Utf8ToString(BAD[i]));
    Check((u.Server = '') and (u.Password = ''), 'cleared');
    config := ConfigFor(wOpenAI, 'https://oracle.test/v1', BAD[i]);
    o := CallWire(wOpenAI, false, config);
    CheckEqual(ord(o.Kind), ord(lekUnknown), 'kind');
    Check(o.Raised and not o.PossiblySent, 'not sent');
    CheckUtf8((PosEx('Proxy must be', o.Message) > 0) and
      (PosEx('geheim', o.Message) = 0) and (PosEx('hans', o.Message) = 0),
      'refused, not quoted: %', [o.Message]);
  end;
end;

procedure TTestLlmProxy.ClientsUseTheTunnel;
var
  w: TWire;
  stream: boolean;
  target: TMockTarget;
  proxy: TMockProxy;
  hook: TSocketHook;
  o: TOutcome;
begin
  if not TlsReady then
    exit;
  target := TMockTarget.Create(tmAnswer, fCertFile, fKeyFile);
  proxy := TMockProxy.Create(pmLogin, target.Port);
  hook := TSocketHook.Create;
  try
    hook.Trust := true;
    for w := low(w) to high(w) do
      for stream := false to w <> wGet do
      begin
        o := CallWire(w, stream, ConfigFor(w, 'https://oracle.test/v1',
          'http://' + LOGIN_URI + '@127.0.0.1:' + proxy.Port));
        CheckUtf8(not o.Raised, '% %: %', [WIRE_NAME[w], stream, o.Message]);
        if w = wGet then
          CheckEqual(o.Text, BALANCE)
        else
          CheckEqual(o.Text, 'pong', WIRE_NAME[w]);
        CheckEqual(proxy.Seen.Line, 'CONNECT oracle.test:443 HTTP/1.0');
        CheckUtf8(PosEx(' ' + WIRE_PATH[w] + ' HTTP/1.1', target.Seen.Line) > 0,
          '%', [target.Seen.Line]);
        CheckEqual(HeaderOf(target.Seen, 'Host'), 'oracle.test');
        CheckNoLogin(target.Seen.Headers, 'provider');
        Check(PosEx(API_KEY, target.Seen.Headers) > 0, 'the provider has the key');
        // all the proxy may know: its own login
        CheckEqual(proxy.Seen.Headers,
          'Proxy-Authorization: Basic ' + LoginBase64 + #13#10, 'CONNECT head');
      end;
    CheckEqual(proxy.Count, 7, 'one tunnel per call');
    CheckEqual(target.Count, 7, 'one request per call');
    Check(PosEx('via proxy CONNECT', hook.Text) > 0, 'the log was collected');
    CheckNoSecret(hook.Text, 'log');
  finally
    hook.Free;
    proxy.Free;
    target.Free;
  end;
end;

procedure TTestLlmProxy.CertificateIsCheckedThroughTheTunnel;
var
  target: TMockTarget;
  proxy: TMockProxy;
  hook: TSocketHook;
  o: TOutcome;
begin
  if not TlsReady then
    exit;
  target := TMockTarget.Create(tmAnswer, fCertFile, fKeyFile);
  proxy := TMockProxy.Create(pmTunnel, target.Port);
  hook := TSocketHook.Create; // Trust = false: the hook changes nothing
  try
    o := CallWire(wGet, false, ConfigFor(wGet, 'https://oracle.test/v1',
      'http://127.0.0.1:' + proxy.Port));
    AddConsole('untrusted: %', [o.Message]);
    CheckEqual(proxy.Count, 1, 'the tunnel was opened');
    CheckEqual(ord(o.Kind), ord(lekConnect), 'refused');
    Check(not o.PossiblySent, 'not sent');
    CheckEqual(target.Count, 0, 'no request');
    {$ifdef OSPOSIX}
    // the test certificate as the one trusted root: now the name decides
    hook.CaFile := fCertFile;
    o := CallWire(wGet, false, ConfigFor(wGet, 'https://oracle.test/v1',
      'http://127.0.0.1:' + proxy.Port));
    CheckUtf8(not o.Raised, 'its own name: %', [o.Message]);
    o := CallWire(wGet, false, ConfigFor(wGet, 'https://other.test/v1',
      'http://127.0.0.1:' + proxy.Port));
    AddConsole('other name: %', [o.Message]);
    CheckEqual(ord(o.Kind), ord(lekConnect), 'another name is refused');
    CheckEqual(target.Count, 1, 'one request');
    {$endif OSPOSIX}
  finally
    hook.Free;
    proxy.Free;
    target.Free;
  end;
end;

procedure TTestLlmProxy.PlainHttpGoesToTheProxy;
var
  proxy: TMockProxy;
  o: TOutcome;
begin
  proxy := TMockProxy.Create(pmAnswer);
  try
    o := CallWire(wOpenAI, false, ConfigFor(wOpenAI, 'http://oracle.test:8000/v1',
      'http://' + LOGIN_URI + '@127.0.0.1:' + proxy.Port));
    CheckEqual(o.Text, 'pong', o.Message);
    CheckEqual(proxy.Seen.Line,
      'POST http://oracle.test:8000/v1/chat/completions HTTP/1.1');
    CheckEqual(HeaderOf(proxy.Seen, 'Proxy-Authorization'),
      'Basic ' + LoginBase64);
    CheckEqual(HeaderOf(proxy.Seen, 'Authorization'), 'Bearer ' + API_KEY,
      'the proxy reads the key');
  finally
    proxy.Free;
  end;
  // here the refusal of the proxy is an ordinary answer, with its status
  proxy := TMockProxy.Create(pmLogin);
  try
    o := CallWire(wOpenAI, false, ConfigFor(wOpenAI, 'http://oracle.test:8000/v1',
      'http://127.0.0.1:' + proxy.Port));
    CheckEqual(ord(o.Kind), ord(lekHttpStatus), 'kind');
    CheckEqual(o.HttpStatus, 407, 'status');
  finally
    proxy.Free;
  end;
end;

procedure TTestLlmProxy.EmptyProxyIsDirect;
var
  target: TMockTarget;
  proxy: TMockProxy;
  sock: THttpClientSocket;
  options: THttpRequestExtendedOptions;
  uri: TUri;
  o: TOutcome;
begin
  target := TMockTarget.Create(tmAnswer);
  proxy := TMockProxy.Create(pmBadGateway);
  try
    DefaultHttpClientSocketProxy.From('http://127.0.0.1:' + proxy.Port);
    // the control: for this very host mORMot takes its process-wide proxy
    Check(uri.From('http://localhost:' + target.Port));
    options.Init;
    sock := THttpClientSocket.OpenOptions(uri, options);
    try
      CheckEqual(sock.Get('/v1/balance'), 502, 'the answer of the proxy');
    finally
      sock.Free;
    end;
    CheckEqual(proxy.Count, 1, 'control: through the proxy');
    CheckEqual(target.Count, 0, 'control: not direct');
    o := CallWire(wOpenAI, false, ConfigFor(wOpenAI,
      'http://localhost:' + target.Port + '/v1', ''));
    CheckEqual(o.Text, 'pong', o.Message);
    CheckEqual(proxy.Count, 1, 'the proxy was not asked again');
  finally
    DefaultHttpClientSocketProxy.Clear;
    proxy.Free;
    target.Free;
  end;
end;

procedure TTestLlmProxy.ProxyFailuresAreSorted;
var
  mode: TProxyMode;
  proxy: TMockProxy;
  hook: TSocketHook;
  config: TLlmProviderConfig;
  w: TWire;
  stream: boolean;
  o: TOutcome;
  port: RawUtf8;
begin
  hook := TSocketHook.Create;
  try
    for mode := pmLogin to pmClose do
      for w := low(w) to high(w) do
        for stream := false to w <> wGet do
        begin
          proxy := TMockProxy.Create(mode);
          try
            config := ConfigFor(w, 'https://oracle.test/v1',
              'http://' + LOGIN_URI + '@127.0.0.1:' + proxy.Port);
            if mode = pmLogin then // a wrong login
              config.Proxy := 'http://hans:w+rd@127.0.0.1:' + proxy.Port;
            o := CallWire(w, stream, config);
            if (w = wOpenAI) and
               not stream then
              AddConsole('%: %', [MODE_NAME[mode], o.Message]);
            CheckEqual(ord(o.Kind), ord(lekConnect),
              MODE_NAME[mode] + ' ' + WIRE_NAME[w]);
            CheckEqual(PosEx('Bearer', proxy.Seen.Headers), 0, 'CONNECT head');
            CheckEqual(PosEx(API_KEY, proxy.Seen.Headers), 0, 'CONNECT head');
            Check(o.Raised and not o.PossiblySent, 'not sent');
            CheckEqual(proxy.Count, 1, 'asked once');
            CheckUtf8(PosEx('through the proxy 127.0.0.1:' + proxy.Port,
              o.Message) > 0, 'names the proxy: %', [o.Message]);
            CheckNoSecret(o.Message, MODE_NAME[mode]);
          finally
            proxy.Free;
          end;
        end;
    // nobody listens; with an https and with an http provider
    port := FreePort;
    for stream := false to true do
    begin
      config := ConfigFor(wOpenAI, 'https://oracle.test/v1',
        'http://' + LOGIN_URI + '@127.0.0.1:' + port);
      if stream then
        config.BaseUrl := 'http://oracle.test/v1';
      config.TimeoutMs := 3000;
      o := CallWire(wOpenAI, stream, config);
      AddConsole('unreachable: %', [o.Message]);
      CheckEqual(ord(o.Kind), ord(lekConnect), 'unreachable');
      Check(not o.PossiblySent, 'not sent');
      CheckUtf8(PosEx('through the proxy 127.0.0.1:' + port, o.Message) > 0,
        'names the proxy: %', [o.Message]);
      CheckNoSecret(o.Message, 'unreachable');
    end;
    CheckNoSecret(hook.Text, 'log');
  finally
    hook.Free;
  end;
end;

procedure TTestLlmProxy.LimitsCoverTheProxyHandshake;
type
  TLimit = (limConnect, limTotal, limCancel);
const
  KIND: array[TLimit] of TLlmErrorKind = (
    lekConnect, lekTimeoutTotal, lekCancelled);
  LIMIT_NAME: array[TLimit] of RawUtf8 = ('connect', 'total', 'cancel');
var
  mode: TProxyMode;
  lim: TLimit;
  proxy: TMockProxy;
  config: TLlmProviderConfig;
  cancel: ILlmCancel;
  later: TLater;
  o: TOutcome;
begin
  for mode := pmSilent to pmTunnelSilent do
    if (mode <> pmTunnelSilent) or
       TlsReady then
      for lim := low(lim) to high(lim) do
      begin
        proxy := TMockProxy.Create(mode);
        later := nil;
        try
          config := ConfigFor(wOpenAI, 'https://oracle.test/v1',
            'http://' + LOGIN_URI + '@127.0.0.1:' + proxy.Port);
          cancel := nil;
          case lim of
            limConnect:
              config.ConnectTimeoutMs := 500;
            limTotal:
              config.TotalTimeoutMs := 500;
            limCancel:
              begin
                cancel := NewLlmCancel;
                later := TLater.Create(proxy, nil, cancel);
              end;
          end;
          o := CallWire(wOpenAI, true, config, cancel);
          AddConsole('%, % after % ms: %', [MODE_NAME[mode], LIMIT_NAME[lim],
            o.TookMs, o.Message]);
          CheckEqual(ord(o.Kind), ord(KIND[lim]), LIMIT_NAME[lim]);
          Check(o.Raised and not o.PossiblySent, 'not sent');
          CheckEqual(proxy.Count, 1, 'the proxy was reached');
          CheckUtf8((o.TookMs >= 150) and (o.TookMs < 2500),
            'neither at once nor after the 10 s: %', [o.TookMs]);
          CheckNoSecret(o.Message, MODE_NAME[mode]);
          if lim = limConnect then
            Check(PosEx('through the proxy', o.Message) > 0, 'names the proxy');
        finally
          if later <> nil then
          begin
            later.WaitFor;
            later.Free;
          end;
          proxy.Free;
        end;
      end;
end;

procedure TTestLlmProxy.EarlyCancelIsNotLost;
var
  mode: TProxyMode;
  lost: boolean;
  proxy: TMockProxy;
  config: TLlmProviderConfig;
  cancel: ILlmCancel;
  later: TLater;
  call: TLlmCall;
  kind: TLlmErrorKind;
  sent: boolean;
  path: RawUtf8;
  t0, ended, took: Int64;
begin
  // lost = false: cancelled when there is no socket yet
  // lost = true: the call knows that it was stopped, its socket does not - as
  // left by an Abort just before OpenBind resets the flags of the socket. This
  // moment cannot be hit from outside, so TLater makes the first aborts miss
  for mode := pmTrickle to pmTunnelSilent do
    for lost := false to true do
      if (mode = pmTrickle) or
         TlsReady then
      begin
        proxy := TMockProxy.Create(mode);
        later := nil;
        call := nil;
        try
          config := ConfigFor(wOpenAI, 'https://oracle.test/v1',
            'http://127.0.0.1:' + proxy.Port);
          cancel := NewLlmCancel;
          kind := lekUnknown;
          sent := true;
          call := TLlmCall.Create(config, cancel, false, 'early');
          if lost then
            later := TLater.Create(proxy, nil, nil, call)
          else
            cancel.Cancel;
          t0 := GetTickCount64;
          try
            call.Connect('https://oracle.test/v1', path);
          except
            on E: ELlmClient do
            begin
              kind := E.Kind;
              sent := E.PossiblySent;
            end;
          end;
          ended := GetTickCount64;
          took := ended - t0;
          if lost then
            later.WaitFor; // sets ReachableAt
          AddConsole('%, lost=%: % ms', [MODE_NAME[mode], lost, took]);
          CheckEqual(ord(kind), ord(lekCancelled), 'cancelled');
          Check(not sent, 'not sent');
          CheckUtf8(took < 2500, 'well before the 10 s of the limit: %', [took]);
          if lost then
          begin
            // a watchdog that does not repeat looks again after up to 1 s
            took := ended - later.ReachableAt;
            CheckUtf8((later.ReachableAt <> 0) and (took >= 0) and (took < 500),
              'the abort is repeated every 50 ms: %', [took]);
          end
          else
          begin
            SleepHiRes(50);
            CheckEqual(proxy.Accepted, 0, 'no connection at all');
          end;
        finally
          if later <> nil then
          begin
            later.WaitFor;
            later.Free;
          end;
          call.Free;
          proxy.Free;
        end;
      end;
end;

procedure TTestLlmProxy.GetAnswers;
var
  target: TMockTarget;
  config: TLlmProviderConfig;
  o: TOutcome;
begin
  target := TMockTarget.Create(tmAnswer);
  try
    config := ConfigFor(wGet, 'http://127.0.0.1:' + target.Port + '/v1/', '');
    config.AutoIdempotencyKey := true; // for the chat calls only
    config.ApiKey := 'the-key'#13;     // as from a CRLF file
    o := CallWire(wGet, false, config);
    CheckEqual(o.Text, BALANCE, o.Message);
    CheckEqual(target.Seen.Line, 'GET /v1/balance HTTP/1.1');
    CheckEqual(HeaderOf(target.Seen, 'Authorization'), 'Bearer the-key');
    CheckEqual(HeaderOf(target.Seen, 'Idempotency-Key'), '');
    CheckEqual(HeaderOf(target.Seen, 'Content-Length'), '', 'no body');
    CheckEqual(HeaderOf(target.Seen, 'Content-Type'), '', 'no body type');
    config.AuthScheme := lasNone;
    o := CallWire(wGet, false, config);
    CheckEqual(o.Text, BALANCE, o.Message);
    CheckEqual(HeaderOf(target.Seen, 'Authorization'), '', 'no key');
  finally
    target.Free;
  end;
  target := TMockTarget.Create(tmPaymentRequired);
  try
    o := CallWire(wGet, false, ConfigFor(wGet,
      'http://127.0.0.1:' + target.Port + '/v1', ''));
    CheckEqual(ord(o.Kind), ord(lekHttpStatus), 'kind');
    CheckEqual(o.HttpStatus, 402, 'status');
    CheckEqual(o.Body, PAYMENT, 'body');
  finally
    target.Free;
  end;
end;

procedure TTestLlmProxy.GetKeepsTheLimits;
var
  target: TMockTarget;
  config, limited: TLlmProviderConfig;
  cancel: ILlmCancel;
  later: TLater;
  o: TOutcome;
begin
  target := TMockTarget.Create(tmLarge);
  try
    config := ConfigFor(wGet, 'http://127.0.0.1:' + target.Port + '/v1', '');
    config.MaxResponseBytes := 1000;
    o := CallWire(wGet, false, config);
    CheckEqual(ord(o.Kind), ord(lekProtocol), 'kind');
    Check(PosEx('MaxResponseBytes', o.Message) > 0, 'names the cap');
  finally
    target.Free;
  end;
  // a stalled target serves one connection: one mock for each limit
  target := TMockTarget.Create(tmStall);
  try
    config := ConfigFor(wGet, 'http://127.0.0.1:' + target.Port + '/v1', '');
    limited := config;
    limited.FirstByteTimeoutMs := 300;
    o := CallWire(wGet, false, limited);
    CheckEqual(ord(o.Kind), ord(lekTimeoutFirstByte), 'first byte');
    CheckUtf8((o.TookMs >= 250) and (o.TookMs < 2500), '% ms', [o.TookMs]);
    // that it is sent once: TTestLlmClient.ProviderPostIsNeverRepeated, with a
    // server that would take a second request while the first one waits
  finally
    target.Free;
  end;
  target := TMockTarget.Create(tmStall);
  try
    config := ConfigFor(wGet, 'http://127.0.0.1:' + target.Port + '/v1', '');
    config.TotalTimeoutMs := 500;
    o := CallWire(wGet, false, config);
    CheckEqual(ord(o.Kind), ord(lekTimeoutTotal), 'total');
    CheckUtf8((o.TookMs >= 400) and (o.TookMs < 2500), '% ms', [o.TookMs]);
  finally
    target.Free;
  end;
  target := TMockTarget.Create(tmStall);
  try
    config := ConfigFor(wGet, 'http://127.0.0.1:' + target.Port + '/v1', '');
    cancel := NewLlmCancel;
    later := TLater.Create(target, nil, cancel);
    try
      o := CallWire(wGet, false, config, cancel);
    finally
      later.WaitFor;
      later.Free;
    end;
    CheckEqual(ord(o.Kind), ord(lekCancelled), 'cancel');
    CheckUtf8((o.TookMs >= 150) and (o.TookMs < 2500), '% ms', [o.TookMs]);
  finally
    target.Free;
  end;
end;

end.
