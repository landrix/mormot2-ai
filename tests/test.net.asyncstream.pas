/// regression tests for streamed THttpAsyncServer responses
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - spike for an AI gateway: an LLM answer must be relayed to the client
// piece by piece (SSE), without a Content-Length and without blocking one of
// the few server worker threads for the duration of the stream
// - exercises THttpAsyncServer.AsyncResponseStart/Chunk/End/Pending, added
// upstream in mORMot2 2dfbf5457 and f14477b27 (synopse/mORMot2#794 and #835):
// Request() returns HTTP_ASYNCRESPONSE, then a producer outside Request()
// writes the chunks through the connection AsyncHandle
// - these tests follow its documented contract, so a failure here is worth
// reporting there; they require mORMot2 81b1ef8f0 or later (#870 and #871:
// no blocking AsyncResponseEnd() on Linux, registration as soon as the
// handler retrieved AsyncHandle)
unit test.net.asyncstream;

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
  mormot.net.sock,
  mormot.net.http,
  mormot.net.server,
  mormot.net.async;

type
  TTestAsyncStream = class;

  /// a producer thread started from inside Request(), as a gateway would do
  // - created suspended: the handler publishes it, starts it, and waits for
  // its first AsyncResponseStart() attempt before returning
  // HTTP_ASYNCRESPONSE, so this attempt always happens inside Request()
  TAsyncStreamEarlyProducer = class(TThread)
  protected
    fOwner: TTestAsyncStream;
    fHandle: TConnectionAsyncHandle;
    procedure Execute; override;
  public
    /// the result of the first attempt, made while Request() still runs
    FirstResult: THttpAsyncChunkResult;
    /// how often AsyncResponseStart() answered acrBackpressure
    Backpressure: integer;
    /// the final AsyncResponseStart() result
    StartResult: THttpAsyncChunkResult;
    /// the AsyncResponseEnd() result
    EndResult: THttpAsyncChunkResult;
    constructor Create(aOwner: TTestAsyncStream; aHandle: TConnectionAsyncHandle);
  end;

  /// streamed responses of THttpAsyncServer, as needed to relay SSE
  TTestAsyncStream = class(TSynTestCase)
  protected
    // a single worker thread: a stream that held it would block every request
    fServer: THttpAsyncServer;
    fPort: RawUtf8;
    // several workers, for the producer started inside Request()
    fServer4: THttpAsyncServer;
    fPort4: RawUtf8;
    fHandle: TConnectionAsyncHandle;
    fHandleReady: TSynEvent;
    fEarly: TAsyncStreamEarlyProducer;
    fEarlyFirst: TSynEvent;
    fEarlyDone: TSynEvent;
    fEarlyInside: boolean; // the first attempt was made inside Request()
    function DoRequest(Ctxt: THttpServerRequestAbstract): cardinal;
    function NewServer(aWorkers: integer; out aPort: RawUtf8): THttpAsyncServer;
    // connect and send a GET, then wait until Request() published the
    // AsyncHandle of the connection - false (and no socket) on failure
    function OpenStream(const aUri: RawUtf8; out aSock: TCrtSocket;
      aHttp10: boolean = false): boolean;
    // the calls below retry on acrBackpressure, as their contract asks for
    function StartStream: THttpAsyncChunkResult;
    function SendChunk(const aData: RawByteString): THttpAsyncChunkResult;
    function EndStream(aAborted: boolean): THttpAsyncChunkResult;
    // AsyncResponsePending(), retried while the connection lock is busy (-2)
    function Pending: PtrInt;
    // a GET /ping on a new connection, returning the HTTP status
    function Ping: integer;
  public
    procedure Setup; override;
    procedure CleanUp; override;
  published
    /// each chunk reaches the client before the next one is produced
    procedure ChunksArriveOneByOne;
    /// the stream holds no worker thread: the only worker serves other requests
    procedure StreamDoesNotHoldAWorker;
    /// a client that does not read gets acrBackpressure, no data is lost
    procedure SlowClientGetsBackpressure;
    /// ending while output is still queued in the server
    procedure EndWithQueuedOutput;
    /// ending while the client has not read the socket buffers
    procedure EndWithUnreadSocketBuffers;
    /// a client that closes the connection is reported as acrClosed
    procedure ClientDisconnectIsReported;
    /// a client that closes during a silent phase is seen without writing
    procedure SilentClientDisconnectIsReported;
    /// an aborted stream ends without the terminating chunk
    procedure AbortedStreamHasNoTerminator;
    /// HTTP/1.0 has no chunked encoding: the body ends with the connection
    procedure Http10BodyEndsWithTheConnection;
    /// a producer started inside Request(), on a server with several workers
    procedure ProducerStartedInsideRequest;
    /// documented refusals for wrong parameters or an unknown handle
    procedure InvalidCallsAreRefused;
    /// the chunked decoder of these tests rejects malformed framing
    procedure ChunkedDecoderIsStrict;
  end;


implementation

const
  STREAM_TIMEOUT_MS = 5000;
  SSE_TYPE = 'text/event-stream';
  CHUNK_SIZE = 128 shl 10; // below ASYNC_CHUNK_MAXPENDING - 16
  MAX_CHUNKS = 512;        // 64MB: far more than any socket buffer

// read the status line and headers of a response
// - returns the status code, aHeaders gets the CRLF-separated header lines
function ReadHead(aSock: TCrtSocket; out aHeaders: RawUtf8): integer;
var
  line: RawUtf8;
begin
  aHeaders := '';
  aSock.SockRecvLn(line); // e.g. 'HTTP/1.1 200 OK'
  result := 0;
  if length(line) > 9 then
    result := GetInteger(PUtf8Char(pointer(line)) + 9);
  repeat
    aSock.SockRecvLn(line);
    if line <> '' then
      aHeaders := aHeaders + line + #13#10;
  until line = '';
end;

// true if a header line starts with aUpperName, e.g. 'CONTENT-LENGTH:'
function HasHeader(const aHeaders: RawUtf8; aUpperName: PAnsiChar): boolean;
begin
  result := FindNameValue(pointer(aHeaders), aUpperName) <> nil;
end;

// true if the header aUpperName has the value aValue (case-insensitive)
function HeaderIs(const aHeaders: RawUtf8; aUpperName: PAnsiChar;
  const aValue: RawUtf8): boolean;
var
  v: RawUtf8;
begin
  result := FindNameValue(aHeaders, aUpperName, v) and
            IdemPropNameU(v, aValue);
end;

// strict chunk size: 1 to 7 hex digits, nothing else (no chunk extension)
function ParseChunkSize(p: PAnsiChar; len: PtrInt; out aSize: cardinal): boolean;
var
  i, v: PtrInt;
begin
  result := false;
  aSize := 0;
  if (len <= 0) or
     (len > 7) then
    exit;
  for i := 0 to len - 1 do
  begin
    v := 0; // Delphi 7 does not see the exit in the else branch
    case p[i] of
      '0'..'9':
        v := ord(p[i]) - ord('0');
      'a'..'f':
        v := ord(p[i]) - (ord('a') - 10);
      'A'..'F':
        v := ord(p[i]) - (ord('A') - 10);
    else
      exit;
    end;
    aSize := aSize * 16 + cardinal(v);
  end;
  result := true;
end;

type
  TChunkRead = (
    crData,     // a chunk with data was read
    crEnd,      // the terminating '0' CRLF CRLF was read
    crInvalid); // malformed framing

// read one line which must end with CRLF - SockRecvLn() would drop any CR
// and accept a bare LF, hiding malformed framing
function RecvCrLfLine(aSock: TCrtSocket; out aLine: RawUtf8): boolean;
var
  c, prev: AnsiChar;
begin
  result := false;
  aLine := '';
  prev := #0;
  repeat
    aSock.SockRecv(@c, 1);
    if c = #10 then
      break;
    if prev = #13 then
      exit; // CR not followed by LF
    if c <> #13 then
      Append(aLine, c);
    prev := c;
    if length(aLine) > 16 then
      exit; // no chunk size is that long
  until false;
  result := prev = #13;
end;

// read one chunk of a chunked body from the socket
function ReadChunk(aSock: TCrtSocket; out aData: RawByteString): TChunkRead;
var
  line: RawUtf8;
  size: cardinal;
  tail: RawByteString;
begin
  result := crInvalid;
  aData := '';
  if not RecvCrLfLine(aSock, line) or
     not ParseChunkSize(pointer(line), length(line), size) then
    exit;
  if size = 0 then
  begin
    tail := aSock.SockRecv(2); // the empty line ending the (absent) trailer
    if tail = #13#10 then
      result := crEnd;
    exit;
  end;
  aData := aSock.SockRecv(size + 2);
  if copy(aData, size + 1, 2) <> #13#10 then
    exit;
  SetLength(aData, size);
  result := crData;
end;

// the content of a buffer as one string
function BufferText(var aBuffer: TRawByteStringBuffer): RawByteString;
var
  text: RawUtf8;
begin
  aBuffer.AsText(text);
  result := text;
end;

// read whatever arrives until the server is quiet for a moment
procedure DrainAvailable(aSock: TCrtSocket; var aRaw: RawByteString);
begin
  aSock.ReceiveTimeout := 300;
  while aSock.SockReceiveStringAppend(aRaw) do
    ;
  aSock.ReceiveTimeout := STREAM_TIMEOUT_MS;
end;

// read everything until the server closes the connection
// - false if the connection was still open after STREAM_TIMEOUT_MS of silence,
// or after four times that in total, or if it was reset instead of closed
// (mORMot maps ECONNRESET to nrClosed too, the raw error tells them apart)
// - aAllowReset accepts a reset as the end, e.g. after an aborted stream
function ReadUntilClosed(aSock: TCrtSocket; var aRaw: RawByteString;
  aAllowReset: boolean = false): boolean;
var
  res: TNetResult;
  err: integer; // PNetErrorInt = PInteger
  start: Int64;
begin
  start := GetTickCount64;
  res := nrOk;
  err := NO_ERROR;
  while aSock.SockReceiveStringAppend(aRaw, @res, @err) do
    if GetTickCount64 - start > 4 * STREAM_TIMEOUT_MS then
      break;
  result := (res = nrClosed) and
            (aAllowReset or
             (err = NO_ERROR));
end;

// split a raw response into its headers and its decoded chunked body
// - strict: every size line, data CRLF and the final CRLF are checked, and
// nothing may follow the terminating chunk
// - aTerminated is false if the body ended at a chunk boundary without the
// terminating chunk (an aborted stream), which is still a valid result
function DecodeChunked(const aRaw: RawByteString; out aHeaders: RawUtf8;
  out aBody: RawByteString; out aTerminated: boolean): boolean;
var
  p, len, eol: PtrInt;
  size: cardinal;
  body: TRawByteStringBuffer;
begin
  result := false;
  aBody := '';
  aTerminated := false;
  p := PosEx(#13#10#13#10, aRaw);
  if p = 0 then
    exit;
  aHeaders := copy(aRaw, 1, p + 1);
  inc(p, 4);
  len := length(aRaw);
  body.Reset;
  while p <= len do
  begin
    eol := PosEx(#13#10, aRaw, p);
    if (eol = 0) or
       not ParseChunkSize(PAnsiChar(pointer(aRaw)) + p - 1, eol - p, size) then
      exit; // truncated or malformed size line
    p := eol + 2;
    if size = 0 then
    begin
      // '0' CRLF, then the CRLF ending the empty trailer, then nothing
      if (p + 1 <> len) or
         (aRaw[p] <> #13) or
         (aRaw[p + 1] <> #10) then
        exit;
      aTerminated := true;
      p := len + 1;
      break;
    end;
    if (PtrInt(size) > len) or
       (p + PtrInt(size) + 1 > len) or
       (aRaw[p + PtrInt(size)] <> #13) or
       (aRaw[p + PtrInt(size) + 1] <> #10) then
      exit; // truncated chunk data or missing CRLF
    body.Append(PAnsiChar(pointer(aRaw)) + p - 1, size);
    inc(p, PtrInt(size) + 2);
  end;
  aBody := BufferText(body);
  result := true;
end;


{ TAsyncStreamEarlyProducer }

constructor TAsyncStreamEarlyProducer.Create(aOwner: TTestAsyncStream;
  aHandle: TConnectionAsyncHandle);
begin
  fOwner := aOwner;
  fHandle := aHandle;
  FirstResult := acrInvalid;
  StartResult := acrInvalid;
  EndResult := acrInvalid;
  FreeOnTerminate := false;
  inherited Create({suspended=}true);
end;

procedure TAsyncStreamEarlyProducer.Execute;
var
  start: Int64;
  r: THttpAsyncChunkResult;
  data: RawByteString;
  server: THttpAsyncServer;
begin
  server := fOwner.fServer4;
  try
    // qualified: inside a TThread method, Delphi resolves the UInt64
    // TThread.GetTickCount64 class function instead
    start := mormot.core.os.GetTickCount64;
    // first attempt while Request() is still running (the handler waits)
    r := server.AsyncResponseStart(fHandle, HTTP_SUCCESS, SSE_TYPE);
    FirstResult := r;
    fOwner.fEarlyFirst.SetEvent;
    // retry as the contract asks: only acrBackpressure means "not yet", any
    // other result ends this producer like it would end a real one
    while r = acrBackpressure do
    begin
      inc(Backpressure);
      if mormot.core.os.GetTickCount64 - start > STREAM_TIMEOUT_MS then
        break;
      SleepHiRes(1);
      r := server.AsyncResponseStart(fHandle, HTTP_SUCCESS, SSE_TYPE);
    end;
    StartResult := r;
    if r <> acrAccepted then
      exit;
    data := 'data: early'#10#10;
    repeat
      r := server.AsyncResponseChunk(fHandle, pointer(data), length(data));
      if r <> acrBackpressure then
        break;
      SleepHiRes(1);
    until mormot.core.os.GetTickCount64 - start > 2 * STREAM_TIMEOUT_MS;
    repeat
      EndResult := server.AsyncResponseEnd(fHandle);
      if EndResult <> acrBackpressure then
        break;
      SleepHiRes(1);
    until mormot.core.os.GetTickCount64 - start > 3 * STREAM_TIMEOUT_MS;
  finally
    fOwner.fEarlyFirst.SetEvent; // if the first attempt raised
    fOwner.fEarlyDone.SetEvent;
  end;
end;


{ TTestAsyncStream }

function TTestAsyncStream.NewServer(aWorkers: integer;
  out aPort: RawUtf8): THttpAsyncServer;
begin
  // port 0: the OS picks a free one, published by Sock.Port once bound
  result := THttpAsyncServer.Create('127.0.0.1:0', nil, nil, 'stream',
    aWorkers, {KeepAliveTimeOut=}30000, [hsoNoXPoweredHeader, hsoNoStats]);
  try
    result.OnRequest := DoRequest;
    result.WaitStarted;
    aPort := result.Sock.Port;
  except
    FreeAndNil(result);
    raise;
  end;
end;

procedure TTestAsyncStream.Setup;
begin
  fHandleReady := TSynEvent.Create;
  fEarlyFirst := TSynEvent.Create;
  fEarlyDone := TSynEvent.Create;
  try
    fServer := NewServer(1, fPort);
    fServer4 := NewServer(4, fPort4);
  except
    CleanUp; // the runner calls Setup again for the next method
    raise;
  end;
end;

procedure TTestAsyncStream.CleanUp;
begin
  if fEarly <> nil then
  begin
    fEarly.WaitFor; // bounded: the producer gives up after its deadlines
    FreeAndNil(fEarly);
  end;
  FreeAndNil(fServer4);
  FreeAndNil(fServer);
  FreeAndNil(fHandleReady);
  FreeAndNil(fEarlyFirst);
  FreeAndNil(fEarlyDone);
end;

function TTestAsyncStream.DoRequest(Ctxt: THttpServerRequestAbstract): cardinal;
var
  handle: TConnectionAsyncHandle;
  producer: TAsyncStreamEarlyProducer;
begin
  if Ctxt.Url = '/ping' then
  begin
    Ctxt.OutContent := 'pong';
    Ctxt.OutContentType := TEXT_CONTENT_TYPE;
    result := HTTP_SUCCESS;
    exit;
  end;
  handle := (Ctxt as THttpServerRequest).AsyncHandle;
  if Ctxt.Url = '/early' then
  begin
    // hand the request to a producer thread, as a gateway handing it to its
    // upstream client would do, and let it try to start before we return
    producer := TAsyncStreamEarlyProducer.Create(self, handle);
    fEarly := producer; // published before the thread starts
    {$ifdef HASTTHREADSTART}
    producer.Start;
    {$else}
    producer.Resume;
    {$endif HASTTHREADSTART}
    fEarlyInside := fEarlyFirst.WaitFor(1000);
  end
  else
  begin
    fHandle := handle;
    fHandleReady.SetEvent;
  end;
  result := HTTP_ASYNCRESPONSE;
end;

function TTestAsyncStream.OpenStream(const aUri: RawUtf8; out aSock: TCrtSocket;
  aHttp10: boolean): boolean;
var
  version: RawUtf8;
begin
  result := false;
  fHandle := 0;
  fHandleReady.ResetEvent;
  if aHttp10 then
    version := 'HTTP/1.0'
  else
    version := 'HTTP/1.1';
  aSock := TCrtSocket.Open('127.0.0.1', fPort, nlTcp, STREAM_TIMEOUT_MS);
  try
    aSock.SndLow('GET ' + aUri + ' ' + version + #13#10 +
      'Host: 127.0.0.1'#13#10'Accept: ' + SSE_TYPE + #13#10#13#10);
    result := fHandleReady.WaitFor(STREAM_TIMEOUT_MS);
  finally
    if not result then
      FreeAndNil(aSock);
  end;
  Check(result, 'Request() was called');
end;

function TTestAsyncStream.StartStream: THttpAsyncChunkResult;
var
  start: Int64;
begin
  start := GetTickCount64;
  repeat
    result := fServer.AsyncResponseStart(fHandle, HTTP_SUCCESS, SSE_TYPE,
      'Cache-Control: no-cache');
    if result <> acrBackpressure then
      exit;
    SleepHiRes(1);
  until GetTickCount64 - start > STREAM_TIMEOUT_MS;
end;

function TTestAsyncStream.SendChunk(const aData: RawByteString): THttpAsyncChunkResult;
var
  start: Int64;
begin
  start := GetTickCount64;
  repeat
    result := fServer.AsyncResponseChunk(fHandle, pointer(aData), length(aData));
    if result <> acrBackpressure then
      exit;
    SleepHiRes(1);
  until GetTickCount64 - start > STREAM_TIMEOUT_MS;
end;

function TTestAsyncStream.EndStream(aAborted: boolean): THttpAsyncChunkResult;
var
  start: Int64;
begin
  start := GetTickCount64;
  repeat
    result := fServer.AsyncResponseEnd(fHandle, aAborted);
    if result <> acrBackpressure then
      exit;
    SleepHiRes(1);
  until GetTickCount64 - start > STREAM_TIMEOUT_MS;
end;

function TTestAsyncStream.Pending: PtrInt;
var
  start: Int64;
begin
  start := GetTickCount64;
  repeat
    result := fServer.AsyncResponsePending(fHandle);
    if result <> -2 then
      exit;
    SleepHiRes(1);
  until GetTickCount64 - start > STREAM_TIMEOUT_MS;
end;

function TTestAsyncStream.Ping: integer;
var
  sock: TCrtSocket;
  headers: RawUtf8;
begin
  sock := TCrtSocket.Open('127.0.0.1', fPort, nlTcp, STREAM_TIMEOUT_MS);
  try
    sock.SndLow('GET /ping HTTP/1.1'#13#10'Host: 127.0.0.1'#13#10#13#10);
    result := ReadHead(sock, headers);
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.ChunksArriveOneByOne;
var
  sock: TCrtSocket;
  headers, event: RawUtf8;
  data, rest: RawByteString;
  i: integer;
begin
  if not OpenStream('/stream', sock) then
    exit;
  try
    Check(fPort <> '0', 'ephemeral port published');
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    CheckEqual(ReadHead(sock, headers), HTTP_SUCCESS, 'status');
    Check(HeaderIs(headers, 'TRANSFER-ENCODING:', 'chunked'), 'chunked');
    Check(not HasHeader(headers, 'CONTENT-LENGTH:'), 'no Content-Length');
    Check(HeaderIs(headers, 'CONTENT-TYPE:', SSE_TYPE), 'SSE type');
    Check(HeaderIs(headers, 'CACHE-CONTROL:', 'no-cache'), 'custom header');
    // the next event is produced only once the previous one was read: a
    // server that buffered the body until the end would time out here
    for i := 1 to 5 do
    begin
      FormatUtf8('data: {"i":%}'#10#10, [i], event);
      CheckEqual(ord(SendChunk(event)), ord(acrAccepted), 'chunk accepted');
      CheckEqual(ord(ReadChunk(sock, data)), ord(crData), 'chunk received');
      CheckEqual(data, event, 'chunk content');
    end;
    CheckEqual(ord(EndStream(false)), ord(acrAccepted), 'end');
    CheckEqual(ord(ReadChunk(sock, data)), ord(crEnd), 'terminating chunk');
    rest := '';
    Check(ReadUntilClosed(sock, rest), 'connection closed after the stream');
    CheckEqual(rest, '', 'nothing after the terminating chunk');
    CheckEqual(ord(SendChunk('late')), ord(acrClosed), 'no chunk after the end');
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.StreamDoesNotHoldAWorker;
var
  sock: TCrtSocket;
  headers: RawUtf8;
  data: RawByteString;
begin
  if not OpenStream('/stream', sock) then
    exit;
  try
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    CheckEqual(ReadHead(sock, headers), HTTP_SUCCESS, 'status');
    CheckEqual(ord(SendChunk('data: 1'#10#10)), ord(acrAccepted), 'first');
    CheckEqual(ord(ReadChunk(sock, data)), ord(crData), 'first received');
    // the server has a single worker thread and a stream is still open
    CheckEqual(Ping, HTTP_SUCCESS, 'ping while streaming');
    CheckEqual(Ping, HTTP_SUCCESS, 'second ping while streaming');
    CheckEqual(ord(SendChunk('data: 2'#10#10)), ord(acrAccepted), 'second');
    CheckEqual(ord(ReadChunk(sock, data)), ord(crData), 'second received');
    CheckEqual(data, 'data: 2'#10#10);
    CheckEqual(ord(EndStream(false)), ord(acrAccepted), 'end');
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.SlowClientGetsBackpressure;
const
  MORECHUNKS = 32; // chunks still sent after the first backpressure
var
  sock: TCrtSocket;
  raw, data, body: RawByteString;
  headers: RawUtf8;
  expected: TRawByteStringBuffer;
  sent, firstBackpressure, backpressure: integer;
  firstPending, queued: PtrInt;
  r: THttpAsyncChunkResult;
  terminated: boolean;
  start: Int64;
begin
  if not OpenStream('/stream', sock) then
    exit;
  try
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    sent := 0;
    firstBackpressure := -1;
    firstPending := -1;
    backpressure := 0;
    raw := '';
    expected.Reset;
    r := acrInvalid;
    start := GetTickCount64;
    // the client does not read until the server pushes back
    while (sent < MAX_CHUNKS) and
          ((firstBackpressure < 0) or (sent < firstBackpressure + MORECHUNKS)) do
    begin
      if GetTickCount64 - start > 4 * STREAM_TIMEOUT_MS then
        break;
      SetLength(data, CHUNK_SIZE);
      FillCharFast(pointer(data)^, CHUNK_SIZE, ord('a') + sent mod 26);
      r := fServer.AsyncResponseChunk(fHandle, pointer(data), CHUNK_SIZE);
      case r of
        acrAccepted:
          begin
            expected.Append(data);
            inc(sent);
          end;
        acrBackpressure:
          begin
            // a busy lock is no slow client: only queued output counts
            queued := Pending;
            if queued > 0 then
            begin
              if firstBackpressure < 0 then
              begin
                firstBackpressure := sent;
                firstPending := queued;
              end;
              inc(backpressure);
              // now drain a little and retry the same data
              sock.SockReceiveStringAppend(raw);
            end
            else
              SleepHiRes(1);
          end;
      else
        break;
      end;
    end;
    CheckEqual(ord(r), ord(acrAccepted), 'last chunk accepted');
    Check(firstBackpressure > 0, 'backpressure reported');
    Check(firstPending > 0, 'output queued when pushed back');
    CheckEqual(sent, firstBackpressure + MORECHUNKS, 'all chunks sent');
    // read what was already sent before ending, see EndWithUnreadSocketBuffers
    DrainAvailable(sock, raw);
    CheckEqual(ord(EndStream(false)), ord(acrAccepted), 'end');
    Check(ReadUntilClosed(sock, raw), 'closed');
    Check(DecodeChunked(raw, headers, body, terminated), 'valid chunked body');
    Check(terminated, 'terminating chunk');
    CheckEqual(length(body), expected.Len, 'no byte lost');
    Check(body = BufferText(expected), 'bytes in order');
    NotifyTestSpeed('backpressure after % chunks of 128KB (% bytes queued), ' +
      '% retries', [firstBackpressure, firstPending, backpressure], 0, 0, nil,
      {onlylog=}false);
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.EndWithQueuedOutput;
var
  sock: TCrtSocket;
  raw, data, body: RawByteString;
  headers: RawUtf8;
  expected: TRawByteStringBuffer;
  i: integer;
  queued: PtrInt;
  r: THttpAsyncChunkResult;
  terminated: boolean;
  start, endMs: Int64;
begin
  if not OpenStream('/stream', sock) then
    exit;
  try
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    SetLength(data, CHUNK_SIZE);
    FillCharFast(pointer(data)^, CHUNK_SIZE, ord('q'));
    expected.Reset;
    // push until the server keeps output in its own queue (fWr): a pushed
    // back chunk alone is no proof, the lock may only have been busy
    queued := 0;
    for i := 1 to MAX_CHUNKS do
    begin
      r := fServer.AsyncResponseChunk(fHandle, pointer(data), CHUNK_SIZE);
      if r = acrAccepted then
        expected.Append(data)
      else if r <> acrBackpressure then
        break
      else
      begin
        queued := Pending;
        if queued > 0 then
          break;
      end;
    end;
    if CheckFailed(queued > 0, 'output queued in the server') then
      exit;
    // the terminating chunk is appended once the queue drained - unless the
    // write thread drained it meanwhile: the path is likely, not guaranteed,
    // so the duration is only reported
    start := GetTickCount64;
    CheckEqual(ord(EndStream(false)), ord(acrAccepted), 'end while queued');
    endMs := GetTickCount64 - start;
    raw := '';
    Check(ReadUntilClosed(sock, raw), 'closed');
    Check(DecodeChunked(raw, headers, body, terminated), 'valid body');
    Check(terminated, 'deferred terminating chunk');
    Check(body = BufferText(expected), 'body complete');
    NotifyTestSpeed('AsyncResponseEnd took %ms with % bytes queued',
      [endMs, queued], 0, 0, nil, {onlylog=}false);
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.EndWithUnreadSocketBuffers;
var
  sock: TCrtSocket;
  raw, data, body: RawByteString;
  headers: RawUtf8;
  expected: TRawByteStringBuffer;
  i: integer;
  r: THttpAsyncChunkResult;
  queued, readBefore, unread: PtrInt;
  terminated: boolean;
  start, endMs: Int64;
begin
  // the server queue (fWr) is empty, but the socket buffers still hold data
  // the client did not read: AsyncResponseEnd() then closes the socket from
  // the producer thread - before mORMot2 5fc888c42 (#870), Linux accepted
  // sockets inherited SO_LINGER=5 from the listener and close() blocked the
  // producer up to 5 seconds (measured 5212ms here)
  // - a regression guard only: whether the payload is still unacknowledged
  // when ending depends on the TCP stacks, and the terminating chunk may be
  // queued and the socket closed later by the server, so this cannot prove
  // the blocking case; upstream HttpAsyncChunkedClose forces it, checking
  // SO_LINGER on the accepted socket
  if not OpenStream('/stream', sock) then
    exit;
  try
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    SetLength(data, CHUNK_SIZE);
    FillCharFast(pointer(data)^, CHUNK_SIZE, ord('u'));
    expected.Reset;
    // 1. fill the socket buffers until the server queues output itself
    queued := 0;
    for i := 1 to MAX_CHUNKS do
    begin
      r := fServer.AsyncResponseChunk(fHandle, pointer(data), CHUNK_SIZE);
      if r = acrAccepted then
        expected.Append(data)
      else if r <> acrBackpressure then
        break
      else
      begin
        queued := Pending;
        if queued > 0 then
          break;
      end;
    end;
    if CheckFailed(queued > 0, 'output queued in the server') then
      exit;
    // 2. read just enough for the server to move its queue to the socket
    raw := '';
    start := GetTickCount64;
    while (queued > 0) and
          (GetTickCount64 - start < STREAM_TIMEOUT_MS) do
    begin
      sock.SockReceiveStringAppend(raw); // up to 64KB
      SleepHiRes(10);
      queued := Pending;
    end;
    if CheckFailed(queued = 0, 'server queue drained, socket buffers not') then
      exit;
    // 3. end the stream with unread data in the socket buffers
    readBefore := length(raw);
    start := GetTickCount64;
    r := EndStream(false); // retries included in the measure
    endMs := GetTickCount64 - start;
    CheckEqual(ord(r), ord(acrAccepted), 'end while unread');
    Check(endMs < 1000, 'AsyncResponseEnd did not block');
    Check(ReadUntilClosed(sock, raw), 'closed');
    // without the 5 bytes of the terminating chunk, added by the end itself
    unread := length(raw) - readBefore - 5;
    Check(unread > 0, 'payload was still unread when ending');
    Check(DecodeChunked(raw, headers, body, terminated), 'valid body');
    Check(terminated, 'terminating chunk');
    Check(body = BufferText(expected), 'body complete');
    NotifyTestSpeed('AsyncResponseEnd took %ms with % unread bytes',
      [endMs, unread], 0, 0, nil, {onlylog=}false);
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.ClientDisconnectIsReported;
var
  sock: TCrtSocket;
  headers: RawUtf8;
  data: RawByteString;
  r: THttpAsyncChunkResult;
  accepted: integer;
  start: Int64;
begin
  if not OpenStream('/stream', sock) then
    exit;
  try
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    CheckEqual(ReadHead(sock, headers), HTTP_SUCCESS, 'status');
    CheckEqual(ord(SendChunk('data: 1'#10#10)), ord(acrAccepted), 'first');
    CheckEqual(ord(ReadChunk(sock, data)), ord(crData), 'first received');
  finally
    sock.Free; // the client goes away in the middle of the stream
  end;
  // the producer must learn it soon, instead of generating tokens for nobody
  accepted := 0;
  start := GetTickCount64;
  repeat
    r := fServer.AsyncResponseChunk(fHandle, pointer(data), length(data));
    if r = acrAccepted then
      inc(accepted);
    if r = acrClosed then
      break;
    SleepHiRes(10);
  until GetTickCount64 - start > STREAM_TIMEOUT_MS;
  CheckEqual(ord(r), ord(acrClosed), 'disconnect reported');
  CheckEqual(fServer.AsyncResponsePending(fHandle), -1, 'no stream left');
  CheckEqual(Ping, HTTP_SUCCESS, 'server still serves');
  NotifyTestSpeed('% chunk(s) accepted after the client closed',
    [accepted], 0, 0, nil, {onlylog=}false);
end;

procedure TTestAsyncStream.SilentClientDisconnectIsReported;
var
  sock: TCrtSocket;
  headers: RawUtf8;
  data: RawByteString;
  left: PtrInt; // not 'pending': Pascal would hide the Pending method
  closeMs, start: Int64;
begin
  // an upstream LLM may stay silent for a long time (e.g. while reasoning):
  // the gateway must learn that the client is gone without writing anything,
  // so the server has to notice the close while it only polls for reads
  if not OpenStream('/stream', sock) then
    exit;
  try
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    CheckEqual(ReadHead(sock, headers), HTTP_SUCCESS, 'status');
    CheckEqual(ord(SendChunk('data: 1'#10#10)), ord(acrAccepted), 'first');
    CheckEqual(ord(ReadChunk(sock, data)), ord(crData), 'first received');
    Check(Pending >= 0, 'stream open');
  finally
    closeMs := GetTickCount64;
    sock.Free; // the client goes away during the silent phase
  end;
  // raw API: -2 (lock busy) is just retried, no helper with its own waits
  start := closeMs;
  repeat
    left := fServer.AsyncResponsePending(fHandle);
    if left = -1 then
      break;
    SleepHiRes(10);
  until GetTickCount64 - start > STREAM_TIMEOUT_MS;
  closeMs := GetTickCount64 - closeMs;
  CheckEqual(left, -1, 'disconnect seen without writing');
  Check(closeMs < 1000, 'disconnect seen within one second');
  CheckEqual(ord(fServer.AsyncResponseChunk(fHandle, pointer(data),
    length(data))), ord(acrClosed), 'producer told to stop');
  CheckEqual(Ping, HTTP_SUCCESS, 'server still serves');
  NotifyTestSpeed('silent disconnect seen after %ms', [closeMs], 0, 0, nil,
    {onlylog=}false);
end;

procedure TTestAsyncStream.AbortedStreamHasNoTerminator;
var
  sock: TCrtSocket;
  rest, data: RawByteString;
  headers: RawUtf8;
begin
  if not OpenStream('/stream', sock) then
    exit;
  try
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    CheckEqual(ReadHead(sock, headers), HTTP_SUCCESS, 'status');
    CheckEqual(ord(SendChunk('data: partial'#10#10)), ord(acrAccepted), 'chunk');
    // read the chunk first: an abort may discard output still queued
    CheckEqual(ord(ReadChunk(sock, data)), ord(crData), 'chunk received');
    CheckEqual(data, 'data: partial'#10#10, 'chunk content');
    // e.g. the upstream LLM failed: the client must see a truncated body
    CheckEqual(ord(EndStream({aborted=}true)), ord(acrAccepted), 'abort');
    CheckEqual(ord(SendChunk('late')), ord(acrClosed), 'no chunk after abort');
    rest := '';
    // an abort may close with a reset: only the missing terminator matters
    Check(ReadUntilClosed(sock, rest, {allowreset=}true), 'closed');
    CheckEqual(rest, '', 'no terminating chunk');
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.Http10BodyEndsWithTheConnection;
var
  sock: TCrtSocket;
  raw: RawByteString;
  headers: RawUtf8;
  p: PtrInt;
begin
  if not OpenStream('/stream', sock, {http10=}true) then
    exit;
  try
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    CheckEqual(ord(SendChunk('abc')), ord(acrAccepted), 'first');
    CheckEqual(ord(SendChunk('def')), ord(acrAccepted), 'second');
    CheckEqual(ord(EndStream(false)), ord(acrAccepted), 'end');
    raw := '';
    Check(ReadUntilClosed(sock, raw), 'body delimited by the close');
    p := PosEx(#13#10#13#10, raw);
    if CheckFailed(p > 0, 'headers') then
      exit;
    headers := copy(raw, 1, p + 1);
    Check(not HasHeader(headers, 'TRANSFER-ENCODING:'), 'not chunked');
    Check(not HasHeader(headers, 'CONTENT-LENGTH:'), 'no length');
    CheckEqual(copy(raw, p + 4, maxInt), 'abcdef', 'plain body');
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.ProducerStartedInsideRequest;
var
  sock: TCrtSocket;
  raw, body: RawByteString;
  headers: RawUtf8;
  terminated, done: boolean;
  i, backpressure: integer;
begin
  // the contract starts after Request() returned: an attempt inside it must
  // be answered acrBackpressure ("not yet"), never acrClosed ("client gone")
  // - before mORMot2 81b1ef8f0 (#871), Linux with several workers registered
  // the connection handle only after Request(), so the producer got acrClosed
  // and gave up; the handler retrieved AsyncHandle, which now registers it
  backpressure := 0;
  for i := 1 to 20 do
  begin
    fEarlyFirst.ResetEvent;
    fEarlyDone.ResetEvent;
    fEarlyInside := false;
    raw := '';
    sock := TCrtSocket.Open('127.0.0.1', fPort4, nlTcp, STREAM_TIMEOUT_MS);
    try
      sock.SndLow('GET /early HTTP/1.1'#13#10'Host: 127.0.0.1'#13#10#13#10);
      done := fEarlyDone.WaitFor(4 * STREAM_TIMEOUT_MS);
      // a stream that never started is not closed by the server: no wait
      if done and
         (fEarly <> nil) and
         (fEarly.StartResult = acrAccepted) then
        Check(ReadUntilClosed(sock, raw), 'closed');
    finally
      sock.Free;
    end;
    // the producer ends on its own deadlines: joining it is bounded
    if CheckFailed(fEarly <> nil, 'producer created') then
      exit;
    fEarly.WaitFor;
    if CheckFailed(done, 'producer done') then
      exit; // CleanUp releases fEarly
    Check(fEarlyInside, 'first attempt made inside Request()');
    CheckEqual(ord(fEarly.FirstResult), ord(acrBackpressure),
      'first attempt inside Request()');
    inc(backpressure, fEarly.Backpressure);
    CheckEqual(ord(fEarly.StartResult), ord(acrAccepted), 'started');
    CheckEqual(ord(fEarly.EndResult), ord(acrAccepted), 'ended');
    Check(DecodeChunked(raw, headers, body, terminated), 'valid chunks');
    Check(terminated, 'terminating chunk');
    CheckEqual(body, 'data: early'#10#10, 'early event');
    FreeAndNil(fEarly);
  end;
  NotifyTestSpeed('% acrBackpressure answers before the streams started',
    [backpressure], 0, 0, nil, {onlylog=}false);
end;

procedure TTestAsyncStream.InvalidCallsAreRefused;
var
  sock: TCrtSocket;
  big, small: RawByteString;
  r: THttpAsyncChunkResult;
  start: Int64;
begin
  small := 'abc';
  // an unknown handle is no open stream
  CheckEqual(ord(fServer.AsyncResponseChunk(123456789, pointer(small), 3)),
    ord(acrClosed), 'unknown handle');
  CheckEqual(fServer.AsyncResponsePending(123456789), -1, 'unknown pending');
  CheckEqual(ord(fServer.AsyncResponseEnd(123456789)), ord(acrClosed),
    'unknown end');
  if not OpenStream('/stream', sock) then
    exit;
  try
    // a status without a body cannot be streamed
    CheckEqual(ord(fServer.AsyncResponseStart(fHandle, HTTP_NOCONTENT, SSE_TYPE)),
      ord(acrInvalid), '204');
    // a chunk before the start is refused (busy while Request() still runs)
    start := GetTickCount64;
    repeat
      r := fServer.AsyncResponseChunk(fHandle, pointer(small), 3);
      if r <> acrBackpressure then
        break;
      SleepHiRes(1);
    until GetTickCount64 - start > STREAM_TIMEOUT_MS;
    CheckEqual(ord(r), ord(acrClosed), 'chunk before start');
    CheckEqual(ord(StartStream), ord(acrAccepted), 'start');
    SetLength(big, ASYNC_CHUNK_MAXPENDING);
    FillCharFast(pointer(big)^, length(big), ord('x'));
    CheckEqual(ord(fServer.AsyncResponseChunk(fHandle, pointer(big), length(big))),
      ord(acrInvalid), 'chunk too big');
    CheckEqual(ord(fServer.AsyncResponseChunk(fHandle, nil, 3)),
      ord(acrInvalid), 'nil data');
    CheckEqual(ord(EndStream(false)), ord(acrAccepted), 'end');
  finally
    sock.Free;
  end;
end;

procedure TTestAsyncStream.ChunkedDecoderIsStrict;
const
  HEAD = 'HTTP/1.1 200 OK'#13#10'Transfer-Encoding: chunked'#13#10#13#10;

  function Decode(const aBody: RawByteString; out aTerminated: boolean;
    out aData: RawByteString): boolean;
  var
    headers: RawUtf8;
  begin
    result := DecodeChunked(HEAD + aBody, headers, aData, aTerminated);
  end;

var
  terminated: boolean;
  data: RawByteString;
begin
  // valid: complete, and aborted at a chunk boundary
  Check(Decode('3'#13#10'abc'#13#10'0'#13#10#13#10, terminated, data), 'valid');
  Check(terminated, 'valid terminated');
  CheckEqual(data, 'abc', 'valid data');
  Check(Decode('3'#13#10'abc'#13#10, terminated, data), 'aborted');
  Check(not terminated, 'aborted not terminated');
  CheckEqual(data, 'abc', 'aborted data');
  // malformed framing must be refused
  Check(not Decode('Z'#13#10, terminated, data), 'not hex');
  Check(not Decode('0x3'#13#10'abc'#13#10'0'#13#10#13#10, terminated, data),
    'hex prefix');
  Check(not Decode('3;ext=1'#13#10'abc'#13#10'0'#13#10#13#10, terminated, data),
    'chunk extension');
  Check(not Decode('3'#13#10'abcd'#13#10'0'#13#10#13#10, terminated, data),
    'data longer than its size');
  Check(not Decode('3'#13#10'ab', terminated, data), 'truncated data');
  Check(not Decode('3'#13#10'abc'#13#10'0'#13#10, terminated, data),
    'truncated terminator');
  Check(not Decode('3'#13#10'abc'#13#10'0'#13#10#13#10'x', terminated, data),
    'bytes after the terminator');
  Check(not Decode('FFFFFFF'#13#10'abc'#13#10, terminated, data),
    'size beyond the input');
end;

end.
