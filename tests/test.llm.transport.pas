// - oracle tests for the mORMot HTTP client behaviour the LLM clients rely on
// - they pin down how THttpClientSocket.Request reacts to TCrtSocket.Abort from
// another thread, to a ReceiveTimeout changed while the body is read and to an
// exception raised by the output stream, against a raw mock that stalls on
// purpose - over plain TCP and over TLS (OpenSSL on POSIX, SChannel on Windows,
// with a self-signed certificate made by mormot.crypt.x509); the abort and phase
// timeout contract of mormot.ai.llm builds on them
unit test.llm.transport;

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
  mormot.crypt.secure,
  mormot.crypt.factory,
  mormot.crypt.x509,
  {$ifdef USE_OPENSSL}
  mormot.lib.openssl11,
  {$endif USE_OPENSSL}
  mormot.net.sock,
  mormot.net.http,
  mormot.net.client,
  mormot.ai.llm;

type
  TOracleMode = (omHeaderStall, omLengthStall, omChunkStall);

  TTestLlmTransport = class(TSynTestCase)
  protected
    fTlsState: integer; // 0 = not tried, 1 = ready, -1 = not available
    fTlsDir: TFileName;
    fCertFile, fKeyFile: RawUtf8;
    function TlsReady: boolean;
    function Connect(const aPort: RawUtf8; aTls: boolean): THttpClientSocket;
    // Abort from another thread, 200 ms after the mock reached its stall
    procedure CheckAbort(aMode: TOracleMode; aTls: boolean);
    // the sink lowers ReceiveTimeout to 300 ms on the first body bytes
    procedure CheckSinkTimeout(aTls: boolean);
  public
    destructor Destroy; override;
  published
    /// Abort from another thread wakes a client waiting for the headers
    procedure AbortWakesTheHeaderWait;
    /// Abort from another thread wakes a client waiting for the next chunk
    procedure AbortWakesTheBodyRead;
    /// a Content-Length body reaches the output stream only in complete blocks
    procedure LengthBodyIsWrittenOnlyWhenComplete;
    /// a ReceiveTimeout set from the output stream applies to the next read
    procedure ReceiveTimeoutSetInTheSinkApplies;
    /// an exception raised by the output stream reaches the caller
    procedure SinkExceptionReachesTheCaller;
    /// the same four oracles while the client reads through TLS
    procedure AbortWakesTheHeaderWaitOverTls;
    procedure AbortWakesTheBodyReadOverTls;
    procedure LengthBodyIsWrittenOnlyWhenCompleteOverTls;
    procedure ReceiveTimeoutSetInTheSinkAppliesOverTls;
  end;


implementation

type
  /// a one-connection HTTP mock: reads the request head, then stalls
  // - Reached is set once the stall begins, i.e. the client is waiting for
  //   the headers (omHeaderStall) or for more body (after the bytes are sent)
  TOracleServer = class(TThread)
  protected
    fListen: TCrtSocket;
    fMode: TOracleMode;
    fTls: boolean;
    fRelease: TSynEvent;
    fReached: TSynEvent;
    procedure Execute; override;
  public
    constructor Create(aMode: TOracleMode; aTls: boolean = false;
      const aCertFile: RawUtf8 = ''; const aKeyFile: RawUtf8 = '');
    destructor Destroy; override;
    function Port: RawUtf8;
  end;

  /// calls Abort on a socket a delay after the server reached its stall
  TOracleAborter = class(TThread)
  protected
    fServer: TOracleServer;
    fSock: TCrtSocket;
    fDelayMs: integer;
    fReached: boolean;
    procedure Execute; override;
  public
    constructor Create(aServer: TOracleServer; aSock: TCrtSocket;
      aDelayMs: integer);
    /// true if the server reached its stall before the abort
    property Reached: boolean read fReached;
  end;

  /// output stream that reacts to the first body bytes
  TOracleSinkAction = (osaNone, osaSetTimeout, osaRaise);

  EOracleStop = class(Exception);

  TOracleSink = class(TStream)
  protected
    fSock: TCrtSocket;
    fAction: TOracleSinkAction;
    fWritten: Int64;
  public
    constructor Create(aSock: TCrtSocket; aAction: TOracleSinkAction);
    function Write(const Buffer; Count: Longint): Longint; override;
    function Read(var Buffer; Count: Longint): Longint; override;
    function Seek(const Offset: Int64; Origin: TSeekOrigin): Int64; override;
    property Written: Int64 read fWritten;
  end;

const
  /// what the stalling mock sends before it stalls in omLengthStall
  ORACLE_LENGTH = 'HTTP/1.1 200 OK'#13#10'Content-Type: text/plain'#13#10 +
    'Content-Length: 100000'#13#10#13#10'0123456789';
  /// what the stalling mock sends before it stalls in omChunkStall
  ORACLE_CHUNK = 'HTTP/1.1 200 OK'#13#10'Content-Type: text/event-stream'#13#10 +
    'Transfer-Encoding: chunked'#13#10#13#10'a'#13#10'0123456789'#13#10;


{ TOracleServer }

constructor TOracleServer.Create(aMode: TOracleMode; aTls: boolean;
  const aCertFile, aKeyFile: RawUtf8);
begin
  fMode := aMode;
  fTls := aTls;
  fRelease := TSynEvent.Create;
  fReached := TSynEvent.Create;
  if aTls then
  begin
    fListen := TCrtSocket.Create(5000);
    fListen.TLS.CertificateFile := aCertFile;
    fListen.TLS.PrivateKeyFile := aKeyFile;
    fListen.OpenBind('127.0.0.1', '0', {doBind=}true, {aTLS=}true);
  end
  else
    fListen := TCrtSocket.Bind('127.0.0.1:0');
  inherited Create(false);
end;

destructor TOracleServer.Destroy;
begin
  fRelease.SetEvent;
  if fListen <> nil then
    fListen.Close; // wakes a pending accept
  inherited Destroy; // waits for Execute
  fListen.Free;
  fRelease.Free;
  fReached.Free;
end;

function TOracleServer.Port: RawUtf8;
begin
  result := fListen.Port;
end;

procedure TOracleServer.Execute;
var
  client: TCrtSocket;
  line: RawUtf8;
  head: RawUtf8;
begin
  client := nil;
  try
    try
      client := fListen.AcceptIncoming(nil);
      if client = nil then
        exit;
      if fTls then
      begin
        // the context of the bound listener (AfterBind), then the handshake
        client.TLS := fListen.TLS;
        client.DoTlsAfter(cstaAccept);
      end;
      // read the request head; its small body is left unread
      client.ReceiveTimeout := 5000;
      repeat
        client.SockRecvLn(line);
      until line = '';
      case fMode of
        omLengthStall:
          head := ORACLE_LENGTH;
        omChunkStall:
          head := ORACLE_CHUNK;
      else
        head := '';
      end;
      if head <> '' then
        client.SndLow(pointer(head), length(head));
      fReached.SetEvent;
      fRelease.WaitFor(15000); // stall until the test is done
    except
      // a failed accept or handshake: the test sees Reached = false
    end;
  finally
    client.Free;
  end;
end;


{ TOracleAborter }

constructor TOracleAborter.Create(aServer: TOracleServer; aSock: TCrtSocket;
  aDelayMs: integer);
begin
  fServer := aServer;
  fSock := aSock;
  fDelayMs := aDelayMs;
  inherited Create(false);
end;

procedure TOracleAborter.Execute;
begin
  fReached := fServer.fReached.WaitFor(5000);
  SleepHiRes(fDelayMs);
  fSock.Abort;
end;


{ TOracleSink }

constructor TOracleSink.Create(aSock: TCrtSocket; aAction: TOracleSinkAction);
begin
  inherited Create;
  fSock := aSock;
  fAction := aAction;
end;

function TOracleSink.Write(const Buffer; Count: Longint): Longint;
begin
  if fWritten = 0 then
    case fAction of
      osaSetTimeout:
        fSock.ReceiveTimeout := 300;
      osaRaise:
        raise EOracleStop.Create('stop from the sink');
    end;
  inc(fWritten, Count);
  result := Count;
end;

function TOracleSink.Read(var Buffer; Count: Longint): Longint;
begin
  result := 0;
end;

function TOracleSink.Seek(const Offset: Int64; Origin: TSeekOrigin): Int64;
begin
  result := fWritten;
end;


{ TTestLlmTransport }

type
  /// outcome of one oracle call
  TOracleOutcome = record
    Status: integer;
    Raised: RawUtf8;
    TookMs: Int64;
  end;

const
  MODE_NAME: array[TOracleMode] of RawUtf8 = (
    'header wait', 'length body', 'chunk wait');
  /// body bytes the sink sees before the stall, per mode
  MODE_WRITTEN: array[TOracleMode] of integer = (0, 0, 10);
  TLS_NAME: array[boolean] of RawUtf8 = ('tcp', 'tls');

function OracleCall(aSock: THttpClientSocket; aSink: TStream): TOracleOutcome;
var
  t0: Int64;
begin
  result.Status := 0;
  result.Raised := '';
  t0 := GetTickCount64;
  try
    result.Status := LlmPostOnce(aSock, '/v1/oracle', '', '{"x":1}', aSink);
  except
    on E: Exception do
      result.Raised := StringToUtf8(E.ClassName);
  end;
  result.TookMs := GetTickCount64 - t0;
end;

destructor TTestLlmTransport.Destroy;
begin
  if fTlsDir <> '' then
    DirectoryDelete(fTlsDir, FILES_ALL, {DeleteOnlyFilesNotDirectory=}false);
  inherited Destroy;
end;

function TTestLlmTransport.TlsReady: boolean;
var
  cert: ICryptCert;
begin
  if fTlsState = 0 then
  begin
    fTlsState := -1;
    {$ifdef USE_OPENSSL}
    if not OpenSslInitialize then
    begin
      AddConsole('TLS oracles skipped: OpenSSL is not available');
      result := false;
      exit;
    end;
    {$endif USE_OPENSSL}
    // self-signed, pure pascal: no OpenSSL needed to make it on Windows
    cert := CryptCertX509[caaES256].New;
    cert.Generate([cuTlsServer, cuDigitalSignature], 'oracle.test', nil);
    fTlsDir := TemporaryFileName;
    ForceDirectories(fTlsDir);
    fCertFile := StringToUtf8(MakePath([fTlsDir, 'oracle.pem']));
    fKeyFile := StringToUtf8(MakePath([fTlsDir, 'oracle.key']));
    FileFromString(cert.Save(cccCertOnly, '', ccfPem), Utf8ToString(fCertFile));
    FileFromString(cert.Save(cccPrivateKeyOnly, '', ccfPem),
      Utf8ToString(fKeyFile));
    fTlsState := 1;
  end;
  result := fTlsState = 1;
end;

function TTestLlmTransport.Connect(const aPort: RawUtf8;
  aTls: boolean): THttpClientSocket;
var
  tls: TNetTlsContext;
begin
  if aTls then
  begin
    InitNetTlsContext(tls);
    tls.IgnoreCertificateErrors := true; // self-signed test certificate
    result := THttpClientSocket.Open('127.0.0.1', aPort, nlTcp, 10000,
      {aTLS=}true, @tls);
  end
  else
    result := THttpClientSocket.Open('127.0.0.1', aPort, nlTcp, 10000);
end;

procedure TTestLlmTransport.CheckAbort(aMode: TOracleMode; aTls: boolean);
var
  server: TOracleServer;
  sock: THttpClientSocket;
  sink: TOracleSink;
  aborter: TOracleAborter;
  reached: boolean;
  o: TOracleOutcome;
begin
  if aTls and
     not TlsReady then
    exit;
  server := TOracleServer.Create(aMode, aTls, fCertFile, fKeyFile);
  try
    sock := Connect(server.Port, aTls);
    sink := TOracleSink.Create(sock, osaNone);
    try
      aborter := TOracleAborter.Create(server, sock, 200);
      try
        o := OracleCall(sock, sink);
      finally
        aborter.WaitFor;
        reached := aborter.Reached;
        aborter.Free;
      end;
      AddConsole('% %: aborted, status=% raised=% after % ms, % bytes',
        [TLS_NAME[aTls], MODE_NAME[aMode], o.Status, o.Raised, o.TookMs,
         sink.Written]);
      Check(reached, 'the mock reached its stall before the abort');
      CheckUtf8((o.TookMs >= 150) and (o.TookMs < 2500), 'returns soon ' +
        'after Abort, not at once nor after the 10 s timeout: % ms', [o.TookMs]);
      CheckEqual(sink.Written, MODE_WRITTEN[aMode], 'body bytes in the sink');
      CheckEqual(o.Status, HTTP_CLIENTERROR, 'status 666');
      CheckEqual(o.Raised, '', 'no exception');
    finally
      sink.Free;
      sock.Free;
    end;
  finally
    server.Free;
  end;
end;

procedure TTestLlmTransport.CheckSinkTimeout(aTls: boolean);
var
  server: TOracleServer;
  sock: THttpClientSocket;
  sink: TOracleSink;
  o: TOracleOutcome;
begin
  if aTls and
     not TlsReady then
    exit;
  server := TOracleServer.Create(omChunkStall, aTls, fCertFile, fKeyFile);
  try
    sock := Connect(server.Port, aTls);
    sink := TOracleSink.Create(sock, osaSetTimeout);
    try
      o := OracleCall(sock, sink);
      AddConsole('% timeout set in the sink: status=% raised=% after % ms, % bytes',
        [TLS_NAME[aTls], o.Status, o.Raised, o.TookMs, sink.Written]);
      CheckEqual(sink.Written, 10, 'the sink was reached and set the timeout');
      CheckUtf8((o.TookMs >= 250) and (o.TookMs < 3000), 'the 300 ms set in ' +
        'the sink applies, not the 10 s of the socket: % ms', [o.TookMs]);
      CheckEqual(o.Status, HTTP_CLIENTERROR, 'status 666');
      CheckEqual(o.Raised, '', 'no exception');
    finally
      sink.Free;
      sock.Free;
    end;
  finally
    server.Free;
  end;
end;

procedure TTestLlmTransport.AbortWakesTheHeaderWait;
begin
  CheckAbort(omHeaderStall, false);
end;

procedure TTestLlmTransport.AbortWakesTheBodyRead;
begin
  CheckAbort(omChunkStall, false);
end;

procedure TTestLlmTransport.LengthBodyIsWrittenOnlyWhenComplete;
begin
  CheckAbort(omLengthStall, false);
end;

procedure TTestLlmTransport.ReceiveTimeoutSetInTheSinkApplies;
begin
  CheckSinkTimeout(false);
end;

procedure TTestLlmTransport.SinkExceptionReachesTheCaller;
var
  server: TOracleServer;
  sock: THttpClientSocket;
  sink: TOracleSink;
  o: TOracleOutcome;
begin
  server := TOracleServer.Create(omChunkStall);
  try
    sock := Connect(server.Port, false);
    sink := TOracleSink.Create(sock, osaRaise);
    try
      o := OracleCall(sock, sink);
      AddConsole('sink raised: status=% raised=% after % ms',
        [o.Status, o.Raised, o.TookMs]);
      CheckEqual(o.Raised, 'EOracleStop', 'the sink exception reaches the caller');
      CheckEqual(o.Status, 0, 'no status: the exception left the request');
      CheckUtf8(o.TookMs < 2000, 'at once: % ms', [o.TookMs]);
    finally
      sink.Free;
      sock.Free;
    end;
  finally
    server.Free;
  end;
end;

procedure TTestLlmTransport.AbortWakesTheHeaderWaitOverTls;
begin
  CheckAbort(omHeaderStall, true);
end;

procedure TTestLlmTransport.AbortWakesTheBodyReadOverTls;
begin
  CheckAbort(omChunkStall, true);
end;

procedure TTestLlmTransport.LengthBodyIsWrittenOnlyWhenCompleteOverTls;
begin
  CheckAbort(omLengthStall, true);
end;

procedure TTestLlmTransport.ReceiveTimeoutSetInTheSinkAppliesOverTls;
begin
  CheckSinkTimeout(true);
end;

end.
