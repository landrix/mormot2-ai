// LandrixAI - the cost of an answer bound to a JSON schema (point 10 of
// docs/native-inference.md)
// - the same request through TNativeLlmClient, free and with a json_schema
//   ResponseFormat, greedy and sampled: tokens, time per token, and how many
//   answers are a value of the schema - checked on their own, by the document
//   parser and the four fields, not by the matcher that bound them
// - the first requests warm the device and the prompt cache: every timed
//   request then starts from the cached prompt, so the time is warm end to
//   end per completion token - mostly the decode, plus, bound, the grammar of
//   the request and the masks (greedy masks only where the argmax does not
//   fit, sampled masks every step over the whole vocabulary)
//
//   usage: json-bench <model folder | file.gguf> [cpu | vulkan | cuda] [runs=3]
//                     [tokens=96]
//   e.g.   json-bench vendor/models/qwen3-0.6b cpu 3
program json.bench;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.text,
  mormot.core.unicode,
  mormot.core.data,
  mormot.core.variants,
  mormot.ai.llm.types,
  mormot.ai.llm,
  mormot.ai.llm.native,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.vulkan,
  mormot.ai.infer.backend.cuda,
  mormot.ai.infer.model.qwen3.vulkan,
  mormot.ai.infer.model.qwen3.cuda;

const
  SCHEMA = '{"type":"object","properties":{"name":{"type":"string"},' +
    '"born":{"type":"integer"},"city":{"type":"string"},"fields":{"type":' +
    '"array","items":{"enum":["physics","chemistry","mathematics"]}}},' +
    '"required":["name","born","city","fields"],"additionalProperties":false}';
  QUESTION = 'Marie Curie was born in 1867 in Warsaw and won Nobel prizes in ' +
    'physics and chemistry. Give her name, birth year, city and fields as JSON.';

/// true when aJson is a value of SCHEMA, checked without the grammar: one
// object of exactly the four members (names exact, any order), each of its
// type (born an integral number, 1867.0 too), the fields from the enum
function Matches(const aJson: RawUtf8): boolean;
var
  doc: TDocVariantData;
  d, f: PDocVariantData;
  i: PtrInt;
  x: RawUtf8;
  v, ve: PUtf8Char;

  // true when the number token aNum (strict JSON) is an integer: no digit
  // other than 0 after the decimal point once the exponent has moved it
  function IsIntegral(const aNum: RawUtf8): boolean;
  var
    k, point, exp, sign: PtrInt;
    digits: RawUtf8;
  begin
    k := 1;
    if aNum[1] = '-' then
      inc(k);
    digits := '';
    while (k <= length(aNum)) and (aNum[k] in ['0'..'9']) do
    begin
      Append(digits, aNum[k]);
      inc(k);
    end;
    point := length(digits);
    if (k <= length(aNum)) and (aNum[k] = '.') then
    begin
      inc(k);
      while (k <= length(aNum)) and (aNum[k] in ['0'..'9']) do
      begin
        Append(digits, aNum[k]);
        inc(k);
      end;
    end;
    exp := 0;
    if (k <= length(aNum)) and (aNum[k] in ['e', 'E']) then
    begin
      inc(k);
      sign := 1;
      if aNum[k] in ['+', '-'] then
      begin
        if aNum[k] = '-' then
          sign := -1;
        inc(k);
      end;
      while (k <= length(aNum)) and (aNum[k] in ['0'..'9']) do
      begin
        if exp <= length(digits) then // beyond: the point is past every digit
          exp := exp * 10 + ord(aNum[k]) - ord('0');
        inc(k);
      end;
      exp := exp * sign;
    end;
    inc(point, exp);
    if point < 0 then
      point := 0;
    result := false;
    for k := point + 1 to length(digits) do
      if digits[k] <> '0' then
        exit;
    result := true;
  end;

  // the member aName given exactly once in the text
  function Once(const aName: RawUtf8): boolean;
  begin
    result := LlmJsonMember(pointer(aJson), aName, v, ve) = 1;
  end;

  function Member(const aName: RawUtf8): PVariant;
  var
    k: PtrInt;
  begin
    k := d^.GetValueIndex(aName);
    if k < 0 then
      result := nil
    else
      result := @d^.Values[k];
  end;

begin
  result := false;
  if not LlmJsonIsOneValue(aJson) or not Once('born') then
    exit;
  // born from its token as written: a number, integral (1e999 too)
  FastSetString(x, v, ve - v);
  x := TrimU(x);
  if not (x[1] in ['-', '0'..'9']) or not IsIntegral(x) then
    exit;
  // the rest read as a document, born replaced by 0: a number beyond a
  // double would fail the reading
  x := copy(aJson, 1, v - PUtf8Char(pointer(aJson))) + '0' +
    copy(aJson, ve - PUtf8Char(pointer(aJson)) + 1, MaxInt);
  if not doc.InitJson(x, JSON_FAST_FLOAT + [dvoNameCaseSensitive]) then
    exit;
  d := @doc;
  // the four members in the text, each once, no other (an empty name too)
  if (d^.Kind <> dvObject) or (d^.Count <> 4) or not Once('name') or
     not Once('city') or not Once('fields') or
     (LlmJsonMember(pointer(aJson), '', v, ve) <> 0) then
    exit;
  if not VarIsString(Member('name')^) or not VarIsString(Member('city')^) then
    exit;
  f := _Safe(Member('fields')^);
  if f^.Kind <> dvArray then
    exit;
  for i := 0 to f^.Count - 1 do
  begin
    if not VarIsString(f^.Values[i]) then
      exit;
    x := VariantToUtf8(f^.Values[i]);
    if (x <> 'physics') and (x <> 'chemistry') and (x <> 'mathematics') then
      exit;
  end;
  result := true;
end;

var
  source: TFileName;
  mode: RawUtf8;
  runs, tokens, i, k, n, valid, bound: integer;
  backend: TInferBackend;
  client: TNativeLlmClient;
  llm: ILlmClient;
  msgs: TLlmMessageDynArray;
  req: TLlmChatRequest;
  r: TLlmChatResponse;
  t0, t1, us: Int64;
  name: RawUtf8;
begin
  if ParamCount < 1 then
  begin
    ConsoleWrite('usage: json-bench <model folder | file.gguf> ' +
      '[cpu | vulkan | cuda] [runs=3] [tokens=96]');
    exit;
  end;
  source := ParamStr(1);
  mode := 'cpu';
  if ParamCount >= 2 then
    mode := LowerCaseU(StringToUtf8(ParamStr(2)));
  runs := 3;
  if ParamCount >= 3 then
    runs := StrToIntDef(ParamStr(3), 0);
  tokens := 96;
  if ParamCount >= 4 then
    tokens := StrToIntDef(ParamStr(4), 0);
  if ((mode <> 'cpu') and (mode <> 'vulkan') and (mode <> 'cuda')) or
     (runs <= 0) or (tokens <= 0) then
  begin
    ConsoleWrite('json-bench: the backend is cpu, vulkan or cuda, runs and ' +
      'tokens are positive');
    ExitCode := 1;
    exit;
  end;
  backend := nil;
  if mode = 'vulkan' then
    backend := TInferVulkanBackend.Create
  else if mode = 'cuda' then
    backend := TInferCudaBackend.Create;
  try
    QueryPerformanceMicroSeconds(t0);
    if SameText(ExtractFileExt(source), '.gguf') then
      client := TNativeLlmClient.CreateFromGguf(source, '', backend)
    else
      client := TNativeLlmClient.Create(source, '', backend);
    llm := client;
    if mode = 'vulkan' then
      client.Device := TQwen3Vulkan.Create(client.Model,
        TInferVulkanBackend(backend))
    else if mode = 'cuda' then
      client.Device := TQwen3Cuda.Create(client.Model, TInferCudaBackend(backend));
    QueryPerformanceMicroSeconds(t1);
    ConsoleWrite('% (%) loaded in % ms, vocab %', [llm.Config.DefaultModel, mode,
      (t1 - t0) div 1000, client.Model.Config.VocabSize]);
    client.EnableThinking := false;
    SetLength(msgs, 1);
    msgs[0] := LlmMessage(lrUser, QUESTION);
    req := LlmChatRequest('', msgs);
    req.MaxTokens := tokens;
    // warm-up: the device, the prompt cache, the token bytes of the mask
    req.Temperature := 0;
    llm.ChatComplete(req);
    req.ResponseFormat := '{"type":"json_schema","json_schema":{"name":"p",' +
      '"schema":' + SCHEMA + '}}';
    llm.ChatComplete(req);
    for k := 0 to 3 do
    begin
      if k and 1 = 0 then
        req.ResponseFormat := ''
      else
        req.ResponseFormat := '{"type":"json_schema","json_schema":{"name":"p",' +
          '"schema":' + SCHEMA + '}}';
      if k < 2 then
        req.Temperature := 0
      else
        req.Temperature := 1;
      n := 0;
      us := 0;
      valid := 0;
      bound := 0;
      for i := 1 to runs do
      begin
        req.Extra := _ObjFast(['seed', i]);
        QueryPerformanceMicroSeconds(t0);
        r := llm.ChatComplete(req);
        QueryPerformanceMicroSeconds(t1);
        inc(us, t1 - t0);
        inc(n, r.Usage.CompletionTokens);
        if r.FinishReason = lfrStop then
          inc(bound);
        if Matches(r.Content) then
          inc(valid);
        if i = 1 then
          ConsoleWrite('  %', [r.Content]);
      end;
      if k < 2 then
        name := 'greedy '
      else
        name := 'sampled';
      if k and 1 = 0 then
        name := name + ' free '
      else
        name := name + ' bound';
      if n > 0 then
        ConsoleWrite('% : % tokens in % runs, % ms/token (warm, end to end), ' +
          '% of % stopped, % of % values of the schema', [name, n, runs,
          us / n / 1000, bound, runs, valid, runs])
      else
        ConsoleWrite('% : no token in % runs', [name, runs]);
    end;
  finally
    llm := nil; // the model before its backend
    backend.Free;
  end;
end.
