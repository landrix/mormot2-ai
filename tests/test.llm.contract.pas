/// tests of what the wire clients send for an endpoint in front of a provider
// - the Idempotency-Key header, the key as a bearer token at the Messages
//   wire, temperature by API version, the name of the token limit
// - no network: a local server, and the recorded answers as the reason
unit test.llm.contract;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  classes,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.variants,
  mormot.core.json,
  mormot.core.test,
  mormot.net.http,
  mormot.net.server,
  mormot.ai.llm.types,
  mormot.ai.llm,
  mormot.ai.llm.openai,
  mormot.ai.llm.anthropic,
  mormot.ai.llm.responses,
  test.llm.usage,
  test.llm.responses;

type
  TTestLlmContract = class(TSynTestCase)
  protected
    fProvider: TResponsesProvider;
    fServer: THttpServer;
    fPort: integer;
    function Fixture(const aName: RawUtf8): RawUtf8;
    function StartProvider: boolean;
    procedure StopProvider;
    // the value of the header aUpperName ('NAME:') of the last request
    function Sent(const aUpperName: RawUtf8): RawUtf8;
    function Request: TLlmChatRequest;
    // 0: ChatComplete, 1: ChatStream; the answer is set to fit
    procedure CallOnce(const aClient: ILlmClient; const aRequest: TLlmChatRequest;
      aStream: boolean; const aJson, aSse: RawUtf8);
  published
    /// which keys may be sent, and the header line of a call
    procedure IdempotencyKeyIsChecked;
    /// the name of the token limit on the Chat Completions wire
    procedure MaxTokensFieldOnTheChatWire;
    /// temperature is left out from the version that refuses it
    procedure TemperatureByAnthropicVersion;
    /// nothing of this is sent unless the configuration asks for it
    procedure DefaultsSendNothingNew;
    /// the three clients as configured for such an endpoint
    procedure ClientsAgainstALocalServer;
  end;


implementation

type
  TContractSink = class
  public
    Deltas: integer;
    procedure Handle(const aDelta: TLlmStreamDelta);
    procedure HandleRaw(const aEvent, aData, aId: RawUtf8; aIncomplete: boolean);
  end;

procedure TContractSink.Handle(const aDelta: TLlmStreamDelta);
begin
  inc(Deltas);
end;

procedure TContractSink.HandleRaw(const aEvent, aData, aId: RawUtf8;
  aIncomplete: boolean);
begin
  inc(Deltas);
end;

function TTestLlmContract.Fixture(const aName: RawUtf8): RawUtf8;
begin
  result := LoadLlmFixture(aName);
  CheckUtf8(result <> '', 'tests/data/llm/%.body found', [aName]);
end;

function TTestLlmContract.StartProvider: boolean;
var
  base, i: integer;
begin
  fProvider := TResponsesProvider.Create;
  fServer := nil;
  fPort := 0;
  base := 21000 + integer(GetTickCount64 mod 1000);
  for i := 0 to 19 do
  begin
    try
      // loopback only: no firewall prompt on Windows
      fServer := THttpServer.Create(FormatUtf8('127.0.0.1:%', [base + i]),
        nil, nil, 'llmtest', 2);
      fServer.OnRequest := fProvider.OnRequest;
      fServer.WaitStarted(5);
      fPort := base + i;
      break;
    except
      on Exception do
        FreeAndNil(fServer);
    end;
  end;
  result := fPort <> 0;
  Check(result, 'a free port for the provider');
end;

procedure TTestLlmContract.StopProvider;
begin
  FreeAndNil(fServer);
  FreeAndNil(fProvider);
end;

function TTestLlmContract.Sent(const aUpperName: RawUtf8): RawUtf8;
begin
  result := '';
  FindNameValue(fProvider.Headers, pointer(aUpperName), result);
end;

function TTestLlmContract.Request: TLlmChatRequest;
var
  msgs: TLlmMessageDynArray;
begin
  SetLength(msgs, 1);
  msgs[0] := LlmMessage(lrUser, 'Hi');
  result := LlmChatRequest('m', msgs);
end;

procedure TTestLlmContract.CallOnce(const aClient: ILlmClient;
  const aRequest: TLlmChatRequest; aStream: boolean; const aJson, aSse: RawUtf8);
var
  sink: TContractSink;
begin
  fProvider.Status := HTTP_SUCCESS;
  fProvider.Headers := '';
  if aStream then
  begin
    fProvider.AnswerType := 'text/event-stream';
    fProvider.Answer := aSse;
    sink := TContractSink.Create;
    try
      aClient.ChatStream(aRequest, sink.Handle);
    finally
      sink.Free;
    end;
  end
  else
  begin
    fProvider.AnswerType := 'application/json';
    fProvider.Answer := aJson;
    aClient.ChatComplete(aRequest);
  end;
end;

procedure TTestLlmContract.IdempotencyKeyIsChecked;
var
  config: TLlmProviderConfig;
  one, two, key: RawUtf8;
  possiblySent, raised: boolean;
  kind: TLlmErrorKind;
begin
  Check(LlmIdempotencyKeyValid('a'));
  Check(LlmIdempotencyKeyValid('Az09._:-'));
  Check(LlmIdempotencyKeyValid(RawUtf8(StringOfChar('k', 200))));
  Check(not LlmIdempotencyKeyValid(''));
  Check(not LlmIdempotencyKeyValid(RawUtf8(StringOfChar('k', 201))));
  Check(not LlmIdempotencyKeyValid('a b'));
  Check(not LlmIdempotencyKeyValid('a/b'));
  Check(not LlmIdempotencyKeyValid('a'#13#10'X: y'), 'no line end, no header');
  Check(not LlmIdempotencyKeyValid('a,b'));
  config := OpenAIConfig('k', 'm');
  Check(not config.AutoIdempotencyKey, 'off unless asked for');
  // no key, none asked for: the headers as they came
  CheckEqual(LlmIdempotencyHeaders('A: b', config, '', 'T'), 'A: b');
  CheckEqual(LlmIdempotencyHeaders('', config, '', 'T'), '');
  // the key of the request, with or without other headers
  CheckEqual(LlmIdempotencyHeaders('A: b', config, 'key-1', 'T'),
    'A: b'#13#10'Idempotency-Key: key-1');
  CheckEqual(LlmIdempotencyHeaders('', config, 'key-1', 'T'),
    'Idempotency-Key: key-1');
  // a key per call
  config.AutoIdempotencyKey := true;
  one := LlmIdempotencyHeaders('', config, '', 'T');
  two := LlmIdempotencyHeaders('', config, '', 'T');
  Check(IdemPChar(pointer(one), 'IDEMPOTENCY-KEY: '));
  key := copy(one, 18, maxInt);
  CheckEqual(length(key), 32);
  Check(LlmIdempotencyKeyValid(key));
  CheckEqual(LowerCaseU(key), key);
  Check(one <> two, 'another key for another call');
  // the key of the request goes before the automatic one
  CheckEqual(LlmIdempotencyHeaders('', config, 'mine', 'T'),
    'Idempotency-Key: mine');
  // a key that cannot be a header value fails before anything is sent
  raised := false;
  possiblySent := true;
  kind := lekProtocol;
  try
    LlmIdempotencyHeaders('A: b', config, 'not valid', 'T');
  except
    on E: ELlmClient do
    begin
      raised := true;
      possiblySent := E.PossiblySent;
      kind := E.Kind;
    end;
  end;
  Check(raised, 'an invalid key raises');
  Check(not possiblySent, 'and is flagged as not sent');
  Check(kind = lekUnknown);
end;

procedure TTestLlmContract.MaxTokensFieldOnTheChatWire;
var
  req: TLlmChatRequest;
  json: RawUtf8;
  v: variant;
begin
  // the reason: the recorded answer of a reasoning model to max_tokens
  json := Fixture('openai/chat-reasoning-max-tokens');
  Check(PosEx('max_completion_tokens', json) > 0, 'the recording names the member');
  req := Request;
  req.MaxTokens := 77;
  v := _JsonFast(OpenAIChatRequestJson(req, false));
  CheckEqual(_Safe(v)^.I['max_tokens'], 77, 'max_tokens when nothing is set');
  Check(_Safe(v)^.GetValueIndex('max_completion_tokens') < 0);
  v := _JsonFast(OpenAIChatRequestJson(req, true, '', 'max_completion_tokens'));
  CheckEqual(_Safe(v)^.I['max_completion_tokens'], 77);
  Check(_Safe(v)^.GetValueIndex('max_tokens') < 0, 'one member, not both');
  // no limit: neither member
  req.MaxTokens := 0;
  v := _JsonFast(OpenAIChatRequestJson(req, false, '', 'max_completion_tokens'));
  Check(_Safe(v)^.GetValueIndex('max_completion_tokens') < 0);
  Check(_Safe(v)^.GetValueIndex('max_tokens') < 0);
  // who sets it
  CheckEqual(OpenAIConfig('k', 'm').MaxTokensField, 'max_completion_tokens');
  CheckEqual(OpenAIResponsesConfig('k', 'm').MaxTokensField,
    'max_completion_tokens');
  CheckEqual(OllamaConfig.MaxTokensField, '', 'other servers keep max_tokens');
  CheckEqual(LiteLLMConfig('http://x', 'k', 'm').MaxTokensField, '');
end;

procedure TTestLlmContract.TemperatureByAnthropicVersion;
var
  req: TLlmChatRequest;
  json: RawUtf8;
  v: variant;
begin
  // the reason: the recorded 400 under 2026-10-21
  json := Fixture('anthropic/msg-temperature-v2026');
  Check(PosEx('temperature', json) > 0, 'the recording names the member');
  Check(AnthropicVersionTakesTemperature(''), 'kept under the default version');
  Check(AnthropicVersionTakesTemperature(ANTHROPIC_VERSION));
  Check(AnthropicVersionTakesTemperature('2026-10-20'));
  Check(not AnthropicVersionTakesTemperature(ANTHROPIC_VERSION_NO_SAMPLING));
  Check(not AnthropicVersionTakesTemperature('2026-10-21'));
  Check(not AnthropicVersionTakesTemperature(' 2026-10-21 '));
  Check(not AnthropicVersionTakesTemperature('2027-01-01'));
  Check(AnthropicVersionTakesTemperature('next'), 'no date: the field is kept');
  req := Request;
  req.Temperature := 0.5;
  v := _JsonFast(AnthropicChatRequestJson(req, false));
  Check(_Safe(v)^.GetValueIndex('temperature') >= 0, 'sent by default');
  v := _JsonFast(AnthropicChatRequestJson(req, false, '2023-06-01'));
  Check(_Safe(v)^.GetValueIndex('temperature') >= 0);
  v := _JsonFast(AnthropicChatRequestJson(req, false, '2026-10-21'));
  Check(_Safe(v)^.GetValueIndex('temperature') < 0, 'left out');
  CheckEqual(_Safe(v)^.U['model'], 'm', 'the rest stays');
  v := _JsonFast(AnthropicChatRequestJson(req, true, '2026-10-21'));
  Check(_Safe(v)^.GetValueIndex('temperature') < 0, 'in a stream as well');
  // from Extra as well, and Extra keeps its other members
  req := Request;
  req.Extra := _JsonFastFloat('{"temperature":0.2,"top_k":5}');
  v := _JsonFast(AnthropicChatRequestJson(req, false, '2023-06-01'));
  Check(_Safe(v)^.GetValueIndex('temperature') >= 0);
  v := _JsonFast(AnthropicChatRequestJson(req, false, '2026-10-21'));
  Check(_Safe(v)^.GetValueIndex('temperature') < 0, 'not from Extra either');
  CheckEqual(_Safe(v)^.I['top_k'], 5, 'only temperature is decided here');
end;

procedure TTestLlmContract.DefaultsSendNothingNew;
var
  config: TLlmProviderConfig;
  ref: ILlmClient;
begin
  if not StartProvider then
    exit;
  try
    // the Messages wire: the key as x-api-key, no bearer, no key header
    config := AnthropicConfig('the-key', 'm');
    Check(config.AuthScheme = lasNone);
    config.BaseUrl := FormatUtf8('http://127.0.0.1:%/v1', [fPort]);
    config.TimeoutMs := 5000;
    ref := TAnthropicClient.Create(config);
    CallOnce(ref, Request, false, Fixture('anthropic/msg-basic'), '');
    CheckEqual(fProvider.Count, 1);
    CheckEqual(Sent('X-API-KEY:'), 'the-key');
    CheckEqual(Sent('AUTHORIZATION:'), '', 'no bearer token');
    CheckEqual(Sent('IDEMPOTENCY-KEY:'), '', 'no key unless asked for');
    CheckEqual(Sent('ANTHROPIC-VERSION:'), ANTHROPIC_VERSION);
    // the Chat Completions wire
    config := OpenAIConfig('the-key', 'm');
    config.BaseUrl := FormatUtf8('http://127.0.0.1:%/v1', [fPort]);
    config.TimeoutMs := 5000;
    ref := TLlmClient.Create(config);
    CallOnce(ref, Request, false, Fixture('openai/chat-basic'), '');
    CheckEqual(fProvider.Count, 2);
    CheckEqual(Sent('AUTHORIZATION:'), 'Bearer the-key');
    CheckEqual(Sent('IDEMPOTENCY-KEY:'), '');
    // the Responses wire
    ref := TResponsesClient.Create(config);
    CallOnce(ref, Request, false, Fixture('openai/responses-schema'), '');
    CheckEqual(fProvider.Count, 3);
    CheckEqual(Sent('IDEMPOTENCY-KEY:'), '');
    ref := nil;
  finally
    StopProvider;
  end;
end;

procedure TTestLlmContract.ClientsAgainstALocalServer;
var
  config: TLlmProviderConfig;
  ref: ILlmClient;
  responses: TResponsesClient;
  req: TLlmChatRequest;
  sink: TContractSink;
  keys: array[0..5] of RawUtf8;
  json, sse, first: RawUtf8;
  wire, s, i, j, before: integer;
  raised, possiblySent: boolean;
  v: variant;
begin
  if not StartProvider then
    exit;
  sink := TContractSink.Create;
  try
    responses := nil;
    for wire := 0 to 2 do
    begin
      case wire of
        0:
          begin
            config := OpenAIConfig('gw-key', 'm');
            json := Fixture('openai/chat-basic');
            sse := Fixture('openai/chat-stream-usage');
          end;
        1:
          begin
            config := OpenAIResponsesConfig('gw-key', 'm');
            json := Fixture('openai/responses-schema');
            sse := Fixture('openai/responses-stream');
          end;
      else
        begin
          config := AnthropicConfig('gw-key', 'm');
          config.AuthScheme := lasBearer;
          config.ApiVersion := '2026-10-21';
          json := Fixture('anthropic/msg-basic-v2026');
          sse := Fixture('anthropic/msg-stream-thinking');
        end;
      end;
      config.BaseUrl := FormatUtf8('http://127.0.0.1:%/v1', [fPort]);
      config.TimeoutMs := 5000;
      config.AutoIdempotencyKey := true;
      case wire of
        0:
          ref := TLlmClient.Create(config);
        1:
          begin
            responses := TResponsesClient.Create(config);
            ref := responses;
          end;
      else
        ref := TAnthropicClient.Create(config);
      end;
      // a key per call, in both modes, never the same twice
      for i := 0 to high(keys) do
      begin
        req := Request;
        req.MaxTokens := 50;
        req.Temperature := 0.5;
        before := fProvider.Count;
        CallOnce(ref, req, odd(i), json, sse);
        CheckEqual(fProvider.Count, before + 1, 'sent once');
        keys[i] := Sent('IDEMPOTENCY-KEY:');
        CheckUtf8(LlmIdempotencyKeyValid(keys[i]), 'wire % call %: a key', [wire, i]);
        CheckEqual(length(keys[i]), 32);
        CheckEqual(Sent('AUTHORIZATION:'), 'Bearer gw-key');
        CheckEqual(Sent('X-API-KEY:'), '', 'the key in one header only');
        for j := 0 to i - 1 do
          CheckUtf8(keys[j] <> keys[i], 'wire %: calls % and % differ', [wire, j, i]);
        v := _JsonFast(fProvider.Body);
        case wire of
          0:
            begin
              CheckEqual(_Safe(v)^.I['max_completion_tokens'], 50);
              Check(_Safe(v)^.GetValueIndex('max_tokens') < 0);
            end;
          1:
            CheckEqual(_Safe(v)^.I['max_output_tokens'], 50);
        else
          begin
            CheckEqual(Sent('ANTHROPIC-VERSION:'), '2026-10-21');
            Check(_Safe(v)^.GetValueIndex('temperature') < 0,
              'no temperature under this version');
            CheckEqual(_Safe(v)^.I['max_tokens'], 50);
          end;
        end;
      end;
      // the key of the request is the one sent
      for s := 0 to 1 do
      begin
        req := Request;
        req.IdempotencyKey := FormatUtf8('mine:%.%', [wire, s]);
        CallOnce(ref, req, s = 1, json, sse);
        CheckEqual(Sent('IDEMPOTENCY-KEY:'), req.IdempotencyKey);
      end;
      // a key that is no header value: nothing reaches the server
      for s := 0 to 1 do
      begin
        req := Request;
        req.IdempotencyKey := 'two words';
        before := fProvider.Count;
        raised := false;
        possiblySent := true;
        try
          CallOnce(ref, req, s = 1, json, sse);
        except
          on E: ELlmClient do
          begin
            raised := true;
            possiblySent := E.PossiblySent;
          end;
        end;
        CheckUtf8(raised, 'wire % mode %: refused', [wire, s]);
        Check(not possiblySent, 'flagged as not sent');
        CheckEqual(fProvider.Count, before, 'nothing was sent');
      end;
      ref := nil;
    end;
    // the raw path of the Responses client: the same header, the body untouched
    config := OpenAIResponsesConfig('gw-key', 'm');
    config.BaseUrl := FormatUtf8('http://127.0.0.1:%/v1', [fPort]);
    config.TimeoutMs := 5000;
    config.AutoIdempotencyKey := true;
    responses := TResponsesClient.Create(config);
    ref := responses;
    fProvider.Status := HTTP_SUCCESS;
    fProvider.AnswerType := 'application/json';
    fProvider.Answer := Fixture('openai/responses-schema');
    responses.CreateRaw('{"model":"m","input":"x"}');
    first := Sent('IDEMPOTENCY-KEY:');
    CheckEqual(length(first), 32, 'a key for a raw call');
    CheckEqual(fProvider.Body, '{"model":"m","input":"x"}');
    responses.CreateRaw('{"model":"m","input":"x"}', nil, 'raw-1');
    CheckEqual(Sent('IDEMPOTENCY-KEY:'), 'raw-1');
    fProvider.AnswerType := 'text/event-stream';
    fProvider.Answer := Fixture('openai/responses-stream');
    responses.StreamRaw('{"model":"m","stream":true,"input":"x"}', sink.HandleRaw);
    CheckEqual(length(Sent('IDEMPOTENCY-KEY:')), 32);
    Check(Sent('IDEMPOTENCY-KEY:') <> first);
    responses.StreamRaw('{"model":"m","stream":true,"input":"x"}', sink.HandleRaw,
      nil, 'raw-2');
    CheckEqual(Sent('IDEMPOTENCY-KEY:'), 'raw-2');
    Check(sink.Deltas > 0);
    before := fProvider.Count;
    raised := false;
    try
      responses.CreateRaw('{}', nil, 'not/valid');
    except
      on E: ELlmClient do
        raised := not E.PossiblySent;
    end;
    Check(raised, 'an invalid key for a raw call');
    CheckEqual(fProvider.Count, before);
    ref := nil;
  finally
    sink.Free;
    StopProvider;
  end;
end;

end.
