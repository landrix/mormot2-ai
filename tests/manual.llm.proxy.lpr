// - manual check: is the name in the certificate checked through the tunnel of
// an HTTP proxy (TLlmProviderConfig.Proxy)? Not part of any test suite
// - THIS PROGRAM GOES TO THE INTERNET: a small CONNECT proxy on 127.0.0.1 leads
// every host to github.com:443, and LlmGet asks through it, once each, for
//     https://github.com/          the name in the certificate
//     https://wrong-name.example/  the same server under another name; this
//                                  name is given to the local proxy only
// so there are exactly two connections to github.com:443; no key is sent
// - expected: the first one answers; the second one is refused during the TLS
// handshake, lekConnect and not sent. The last line says PASS or FAIL and the
// exit code is 0 or 1
// - why by hand: on Windows (SChannel) a test certificate is trusted only once
// it is in the certificate store of the machine, so the suite cannot show it
// (test.llm.proxy.pas does with OpenSSL)
// - build it as tests/llm.tests.lpr, with the unit paths and options of
// scripts/run-delphi-tests.ps1 (dcc32 and the win32 library path for Win32)
// or of scripts/run-fpc-llm-tests.sh; it has no parameters
program manual.llm.proxy;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  {$ifdef OSPOSIX}
  mormot.lib.openssl11,
  {$endif OSPOSIX}
  mormot.net.sock,
  mormot.ai.llm.types,
  mormot.ai.llm,
  mormot.ai.llm.openai;

const
  TARGET_HOST = 'github.com';
  RIGHT_URL = 'https://github.com';
  WRONG_URL = 'https://wrong-name.example';

type
  /// leads each CONNECT to TARGET_HOST, one connection after the other
  TProxy = class(TThread)
  protected
    fListen: TCrtSocket;
    fCount: integer;
    procedure Relay(aClient: TCrtSocket);
    procedure Execute; override;
  public
    constructor Create;
    destructor Destroy; override;
  end;

constructor TProxy.Create;
begin
  fListen := TCrtSocket.Bind('127.0.0.1:0');
  inherited Create(false);
end;

destructor TProxy.Destroy;
begin
  Terminate;
  fListen.Close; // wakes the accept
  inherited Destroy;
  fListen.Free;
end;

procedure TProxy.Relay(aClient: TCrtSocket);
var
  target: TCrtSocket;
  first, line: RawUtf8;
  tmp: array[0..16383] of byte;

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
  aClient.SockRecvLn(first);
  repeat
    aClient.SockRecvLn(line);
  until line = '';
  ConsoleWrite('proxy read: %', [first]);
  inc(fCount);
  target := TCrtSocket.Open(TARGET_HOST, '443');
  try
    line := 'HTTP/1.1 200 Connection established'#13#10#13#10;
    aClient.SndLow(pointer(line), length(line));
    while not Terminated and
          Pump(aClient, target) and
          Pump(target, aClient) do
      ;
  finally
    target.Free;
  end;
end;

procedure TProxy.Execute;
var
  client: TCrtSocket;
begin
  while not Terminated do
  begin
    client := nil;
    try
      try
        client := fListen.AcceptIncoming(nil);
        if client = nil then
          exit;
        Relay(client);
      except
        on E: Exception do
          ConsoleWrite('proxy: % %', [E.ClassType, E.Message]);
      end;
    finally
      client.Free;
    end;
  end;
end;

// true when aBaseUrl did what aAnswers expects
function Ask(aProxy: TProxy; const aBaseUrl: RawUtf8; aAnswers: boolean): boolean;
var
  config: TLlmProviderConfig;
  body: RawUtf8;
  start: Int64;
begin
  config := OpenAIConfig('', ''); // no key
  config.BaseUrl := aBaseUrl;
  config.Proxy := 'http://127.0.0.1:' + aProxy.fListen.Port;
  config.TotalTimeoutMs := 30000;
  start := GetTickCount64;
  try
    body := LlmGet(config, '/');
    ConsoleWrite('%/: answered, % bytes, % ms',
      [aBaseUrl, length(body), GetTickCount64 - start]);
    result := aAnswers and (body <> '');
  except
    on E: ELlmClient do
    begin
      ConsoleWrite('%/: refused, kind=% status=% sent=%, % ms: %', [aBaseUrl,
        ord(E.Kind), E.HttpStatus, E.PossiblySent, GetTickCount64 - start,
        E.Message]);
      result := not aAnswers and
                (E.Kind = lekConnect) and
                not E.PossiblySent;
    end;
  end;
end;

var
  proxy: TProxy;
  right, wrong: boolean;
begin
  proxy := TProxy.Create;
  try
    right := Ask(proxy, RIGHT_URL, {answers=}true);
    wrong := Ask(proxy, WRONG_URL, {answers=}false);
    ConsoleWrite('connections: %', [proxy.fCount]);
    if right and
       wrong and
       (proxy.fCount = 2) then
      ConsoleWrite('PASS')
    else
    begin
      ConsoleWrite('FAIL');
      ExitCode := 1;
    end;
  finally
    proxy.Free;
  end;
end.
