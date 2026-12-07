/// tests for the constrained decoding to a JSON Schema (mormot.ai.infer.grammar)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - the compiler: the subset it takes, what it refuses (a keyword outside the
//   subset, a reference it cannot resolve, an ambiguous anyOf, a schema
//   without a finite value)
// - the matcher: answers fed byte by byte against the schema - the order of
//   the properties, optional ones, literals, anyOf, recursion, UTF-8 and
//   escapes, the whitespace and digit caps, nothing after the value; Mark /
//   Rollback restore the state exactly
// - the token mask: TInferJsonTokens.Accepts (with its string-safe shortcut)
//   against a reference that replays the whole answer for every token, along
//   random walks; every walk that stops is a valid JSON value of the schema
// - the sampler: a mask that leaves few candidates (top-k beyond them)
// - no model needed
unit test.infer.grammar;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.json,
  mormot.core.variants,
  mormot.core.test,
  mormot.ai.infer.tensor,
  mormot.ai.infer.tokenizer,
  mormot.ai.infer.sampler,
  mormot.ai.infer.grammar,
  mormot.ai.llm.types,
  mormot.ai.llm,
  mormot.ai.llm.native;

type
  /// a tokenizer for the mask tests: the 256 bytes, then multi-byte pieces of
  // JSON and text, an empty id and two added (control) ids
  TGrammarTestTokenizer = class(TInferTokenizer)
  protected
    fTokens: TRawByteStringDynArray;
    fAdded: TIntegerDynArray;
  public
    constructor CreateTest;
    function Encode(const aText: RawUtf8): TIntegerDynArray; override;
    procedure EncodeAppend(const aText: RawUtf8; var aIds: TIntegerDynArray;
      var aCount: PtrInt); override;
    function TokenId(const aContent: RawUtf8): integer; override;
    function TokenBytes(aId: integer): RawByteString; override;
    function Decode(const aIds: array of integer): RawUtf8; override;
    function VocabSize: integer; override;
    function AddedIds: TIntegerDynArray; override;
  end;

  /// the JSON Schema grammar, its matcher and the token mask
  TTestInferGrammar = class(TSynTestCase)
  protected
    function Matches(const aSchema, aText: RawUtf8): boolean;
    function PrefixOk(const aSchema, aText: RawUtf8): boolean;
    procedure CheckAll(const aSchema: RawUtf8; const aGood, aBad: array of RawUtf8;
      const aLabel: RawUtf8);
    procedure CheckRefused(const aSchema, aLabel: RawUtf8);
    procedure Walk(aGrammar: TInferJsonGrammar; aTokens: TInferJsonTokens;
      aSeed: cardinal; const aLabel: RawUtf8; out aText: RawUtf8;
      out aStopped: boolean);
  published
    /// objects: order, required and optional properties, closed objects
    procedure Objects;
    /// enum, const, anyOf and type arrays, numbers and integers
    procedure LiteralsAndAnyOf;
    /// $ref to the root and to $defs / definitions, recursion
    procedure References;
    /// what the compiler refuses
    procedure Refused;
    /// UTF-8, escapes, surrogates, the caps, nothing after the value
    procedure StringsAndLimits;
    /// Mark / Rollback / Commit
    procedure UndoLog;
    /// TInferJsonTokens.Accepts against the replay of every token
    procedure TokenMask;
    /// a masked draw: only finite logits, top-k beyond the candidates
    procedure SamplerMask;
    /// a parser whose control ids the tokenizer does not list as added
    procedure ControlInventory;
  end;


/// the ids of aText for aTokenizer: every added token written as its content
// becomes its id, the text between is encoded
function StrictIds(aTokenizer: TInferTokenizer; const aText: RawUtf8): TIntegerDynArray;

/// aParser in its strict mode on aSchema, after aPrompt: aIds one after the
// other through a TNativeConstrainedStep (Allowed, Advance,
// Push); returns the index of the first id the step refuses, -1 when it took
// them all - aParser is finished then (cut unless a stop came)
function StrictPush(aParser: TNativeOutputParser; aTokens: TInferJsonTokens;
  const aSchema: RawUtf8; const aPrompt, aIds: TIntegerDynArray): PtrInt;

/// StrictPush with a new aClass parser and the tokens of aTokenizer: returns
// the index of the first refused id of aText then aTail (-1 none) and the
// response
function StrictRefusedAt(aClass: TNativeOutputParserClass;
  aTokenizer: TInferTokenizer; const aPrompt: TIntegerDynArray;
  const aSchema, aText: RawUtf8; out aResponse: TLlmChatResponse;
  const aTail: TIntegerDynArray = nil): PtrInt;

/// aWalks answers of aClass in its strict mode on aSchema, after aPrompt,
// drawn by TNativeConstrainedStep.Choose from random logits (structure and
// control ids favoured); every answer that stops must be a JSON value of the
// schema with finish reason stop and no tool call, every cut one a prefix of
// one - returns '' or what went wrong, aStopped the answers that stopped
function StrictWalks(aClass: TNativeOutputParserClass; aTokenizer: TInferTokenizer;
  const aPrompt: TIntegerDynArray; const aSchema: RawUtf8; aWalks: integer;
  out aStopped: integer; aGreedy: boolean = false): RawUtf8;


implementation

/// raw bytes as RawUtf8 - a #$c3 literal is a UTF-16 character on Unicode
// Delphi, and the bytes it stands for would differ there
function JsonBytes(const aBytes: array of byte): RawUtf8;
begin
  result := '';
  FastSetString(result, @aBytes[0], length(aBytes));
end;

const
  /// the pieces after the 256 bytes: JSON structure, words, whitespace runs,
  // multi-byte characters (19 and 20, set as bytes), string-unsafe pieces
  PIECES: array[0..27] of RawUtf8 = (
    '{"', '":', '","', '"}', '",', ':"', '{}', '[]', '["', '"]', 'true',
    'false', 'null', 'name', 'age', ' hello', ' world', '  ', #10'  ',
    'ae', 'eurx', 'ab"', '\n', '\u00', '12', '-1', '.5', 'e+');
  /// ids of the pieces: 256..283, then the empty id 284, added 285 and 286
  EMPTY_ID = 256 + length(PIECES);
  ADDED_A = EMPTY_ID + 1;
  ADDED_B = EMPTY_ID + 2;

{ TGrammarTestTokenizer }

constructor TGrammarTestTokenizer.CreateTest;
var
  i: PtrInt;
begin
  inherited Create('');
  SetLength(fTokens, ADDED_B + 1);
  for i := 0 to 255 do
    fTokens[i] := AnsiChar(i);
  for i := 0 to high(PIECES) do
    fTokens[256 + i] := PIECES[i];
  // the multi-byte pieces as bytes (see JsonBytes)
  fTokens[256 + 19] := JsonBytes([$c3, $a4]);
  fTokens[256 + 20] := JsonBytes([$e2, $82, $ac, ord('x')]);
  fTokens[EMPTY_ID] := '';
  fTokens[ADDED_A] := '<a>';
  fTokens[ADDED_B] := '<b>';
  SetLength(fAdded, 2);
  fAdded[0] := ADDED_A;
  fAdded[1] := ADDED_B;
end;

function TGrammarTestTokenizer.Encode(const aText: RawUtf8): TIntegerDynArray;
begin
  result := nil;
end;

procedure TGrammarTestTokenizer.EncodeAppend(const aText: RawUtf8;
  var aIds: TIntegerDynArray; var aCount: PtrInt);
begin
end;

function TGrammarTestTokenizer.TokenId(const aContent: RawUtf8): integer;
begin
  // a control name: a piece that is no added token (for the inventory test)
  if (aContent <> '') and (aContent[1] = '<') then
    result := 256 + length(aContent) mod 20
  else
    result := -1;
end;

function TGrammarTestTokenizer.TokenBytes(aId: integer): RawByteString;
begin
  result := fTokens[aId];
end;

function TGrammarTestTokenizer.Decode(const aIds: array of integer): RawUtf8;
begin
  result := '';
end;

function TGrammarTestTokenizer.VocabSize: integer;
begin
  result := length(fTokens);
end;

function TGrammarTestTokenizer.AddedIds: TIntegerDynArray;
begin
  result := copy(fAdded);
end;


{ strict mode helpers }

function StrictIds(aTokenizer: TInferTokenizer; const aText: RawUtf8): TIntegerDynArray;
var
  added: TIntegerDynArray;
  content: TRawUtf8DynArray;
  i, j, p, start, n: PtrInt;
  hit: integer;
begin
  added := aTokenizer.AddedIds;
  SetLength(content, length(added));
  for i := 0 to high(added) do
    content[i] := aTokenizer.TokenBytes(added[i]);
  result := nil;
  n := 0;
  p := 1;
  start := 1;
  while p <= length(aText) do
  begin
    hit := -1;
    for j := 0 to high(added) do
      if (content[j] <> '') and
         (copy(aText, p, length(content[j])) = content[j]) and
         ((hit < 0) or (length(content[j]) > length(content[hit]))) then
        hit := j;
    if hit < 0 then
    begin
      inc(p);
      continue;
    end;
    if p > start then
      aTokenizer.EncodeAppend(copy(aText, start, p - start), result, n);
    if n = length(result) then
      SetLength(result, n * 2 + 16);
    result[n] := added[hit];
    inc(n);
    inc(p, length(content[hit]));
    start := p;
  end;
  if p > start then
    aTokenizer.EncodeAppend(copy(aText, start, p - start), result, n);
  SetLength(result, n);
end;

function StrictPush(aParser: TNativeOutputParser; aTokens: TInferJsonTokens;
  const aSchema: RawUtf8; const aPrompt, aIds: TIntegerDynArray): PtrInt;
var
  step: TNativeConstrainedStep;
  i: PtrInt;
  stopped: boolean;
begin
  result := -1;
  stopped := false;
  step := TNativeConstrainedStep.Create(aParser,
    TInferJsonGrammar.Create(aSchema), aTokens);
  try
    aParser.Prompt(aPrompt);
    for i := 0 to high(aIds) do
    begin
      step.Refresh;
      if not step.Allowed(aIds[i]) then
      begin
        result := i;
        break;
      end;
      step.Advance(aIds[i]);
      if aParser.Push(aIds[i]) then
      begin
        stopped := true;
        break;
      end;
    end;
    if result < 0 then
      aParser.Finish(not stopped, length(aPrompt));
  finally
    step.Free;
  end;
end;

function StrictRefusedAt(aClass: TNativeOutputParserClass;
  aTokenizer: TInferTokenizer; const aPrompt: TIntegerDynArray;
  const aSchema, aText: RawUtf8; out aResponse: TLlmChatResponse;
  const aTail: TIntegerDynArray = nil): PtrInt;
var
  tokens: TInferJsonTokens;
  parser: TNativeOutputParser;
  ids: TIntegerDynArray;
  i, n: PtrInt;
begin
  ids := StrictIds(aTokenizer, aText);
  n := length(ids);
  SetLength(ids, n + length(aTail));
  for i := 0 to high(aTail) do
    ids[n + i] := aTail[i];
  tokens := TInferJsonTokens.Create(aTokenizer, aTokenizer.VocabSize);
  parser := aClass.Create(aTokenizer);
  try
    result := StrictPush(parser, tokens, aSchema, aPrompt, ids);
    if result < 0 then
      aResponse := parser.Response;
  finally
    parser.Free;
    tokens.Free;
  end;
end;

function StrictWalks(aClass: TNativeOutputParserClass; aTokenizer: TInferTokenizer;
  const aPrompt: TIntegerDynArray; const aSchema: RawUtf8; aWalks: integer;
  out aStopped: integer; aGreedy: boolean): RawUtf8;
var
  tokens: TInferJsonTokens;
  check: TInferJsonGrammar;
  m: TInferJsonMatcher;
  parser: TNativeOutputParser;
  step: TNativeConstrainedStep;
  sampler: TInferSampler;
  s: TInferSampling;
  logits: TSingleDynArray;
  bias: TSingleDynArray;
  w, n, i, id: PtrInt;
  stopped: boolean;
  content: RawUtf8;
  b: RawByteString;
  state: cardinal;
begin
  result := '';
  aStopped := 0;
  tokens := TInferJsonTokens.Create(aTokenizer, aTokenizer.VocabSize);
  check := TInferJsonGrammar.Create(aSchema);
  m := TInferJsonMatcher.Create(check);
  try
    SetLength(logits, tokens.Count);
    SetLength(bias, tokens.Count);
    // structure, digits and control ids favoured: the walks end
    for i := 0 to tokens.Count - 1 do
    begin
      b := tokens.Bytes(i);
      if jtfAdded in tokens.Flags(i) then
        bias[i] := 4
      else if (b <> '') and (b[1] in ['"', '{', '}', '[', ']', ',', ':', '0'..'9']) then
        bias[i] := 3;
    end;
    for w := 1 to aWalks do
    begin
      state := cardinal(w) * cardinal(2654435761);
      FillCharFast(s, SizeOf(s), 0);
      if not aGreedy then
        s.Temperature := 1;
      s.TopP := 1;
      s.Seed := w;
      parser := aClass.Create(aTokenizer);
      step := nil;
      sampler := nil;
      try
        step := TNativeConstrainedStep.Create(parser,
          TInferJsonGrammar.Create(aSchema), tokens);
        sampler := TInferSampler.Create(s);
        parser.Prompt(aPrompt);
        stopped := false;
        for n := 1 to 400 do
        begin
          for i := 0 to high(logits) do
          begin
            state := state xor (state shl 13);
            state := state xor (state shr 17);
            state := state xor (state shl 5);
            logits[i] := (state and 1023) * (2 / 1024) + bias[i];
          end;
          id := -1;
          try
            id := step.Choose(sampler, pointer(logits), length(logits));
          except
            on E: Exception do
            begin
              result := FormatUtf8('walk %, token %: %', [w, n, E.Message]);
              exit;
            end;
          end;
          step.Advance(id);
          if parser.Push(id) then
          begin
            stopped := true;
            break;
          end;
        end;
        parser.Finish(not stopped, length(aPrompt));
        content := parser.Response.Content;
        m.Reset;
        if stopped then
        begin
          inc(aStopped);
          if not (m.FeedBytes(pointer(content), length(content)) and
                  m.Accepting) then
            result := FormatUtf8('walk %: % does not match', [w, content])
          else if parser.Response.FinishReason <> lfrStop then
            result := FormatUtf8('walk %: finish reason % after %',
              [w, ord(parser.Response.FinishReason), content])
          else if parser.Response.ToolCalls <> nil then
            result := FormatUtf8('walk %: a tool call', [w]);
        end
        else if not m.FeedBytes(pointer(content), length(content)) then
          result := FormatUtf8('walk % (cut): % is no prefix', [w, content]);
      finally
        sampler.Free;
        step.Free;
        parser.Free;
      end;
      if result <> '' then
        exit;
    end;
  finally
    m.Free;
    check.Free;
    tokens.Free;
  end;
end;


{ TTestInferGrammar }

function TTestInferGrammar.Matches(const aSchema, aText: RawUtf8): boolean;
var
  g: TInferJsonGrammar;
  m: TInferJsonMatcher;
begin
  g := TInferJsonGrammar.Create(aSchema);
  m := TInferJsonMatcher.Create(g);
  try
    result := m.FeedBytes(pointer(aText), length(aText)) and m.Accepting;
  finally
    m.Free;
    g.Free;
  end;
end;

function TTestInferGrammar.PrefixOk(const aSchema, aText: RawUtf8): boolean;
var
  g: TInferJsonGrammar;
  m: TInferJsonMatcher;
begin
  g := TInferJsonGrammar.Create(aSchema);
  m := TInferJsonMatcher.Create(g);
  try
    result := m.FeedBytes(pointer(aText), length(aText));
  finally
    m.Free;
    g.Free;
  end;
end;

procedure TTestInferGrammar.CheckAll(const aSchema: RawUtf8;
  const aGood, aBad: array of RawUtf8; const aLabel: RawUtf8);
var
  i: PtrInt;
begin
  for i := 0 to high(aGood) do
    CheckUtf8(Matches(aSchema, aGood[i]), '% accepts %', [aLabel, aGood[i]]);
  for i := 0 to high(aBad) do
    CheckUtf8(not Matches(aSchema, aBad[i]), '% refuses %', [aLabel, aBad[i]]);
end;

procedure TTestInferGrammar.CheckRefused(const aSchema, aLabel: RawUtf8);
var
  refused: boolean;
begin
  refused := false;
  try
    TInferJsonGrammar.Create(aSchema).Free;
  except
    on E: EInferError do
      refused := true;
  end;
  CheckUtf8(refused, '%', [aLabel]);
end;

const
  PERSON = '{"type":"object","properties":{"name":{"type":"string"},' +
    '"age":{"type":"integer"},"tags":{"type":"array","items":' +
    '{"enum":["a","b"]}}},"required":["name","age"],' +
    '"additionalProperties":false}';

procedure TTestInferGrammar.Objects;
begin
  CheckAll(PERSON, [
    '{"name":"Jo","age":42}',
    '{"name":"","age":-3,"tags":["a","b","a"]}',
    '{ "name" : "x" , "age" : 0 , "tags" : [ ] }',
    '{'#10'  "name": "x",'#10'  "age": 7'#10'}'],
   ['{"age":1,"name":"x"}',            // the order of the schema
    '{"name":"x"}',                    // age is required
    '{"name":"x","age":1.5}',          // an integer
    '{"name":"x","age":1e2}',          // without exponent
    '{"name":"x","age":01}',           // no leading zero
    '{"name":"x","age":1,"z":1}',      // closed
    '{"name":"x","age":1,"tags":["c"]}',
    '{"na' + #92'u006de":"x","age":1}',       // keys in canonical form
    '{"name":"x","age":1,}',
    '[]', '"x"', ''], 'person');
  // the prefix of a valid answer is accepted, the answer not yet
  Check(PrefixOk(PERSON, '{"name":"Jo","ag'), 'a prefix');
  Check(not Matches(PERSON, '{"name":"Jo","ag'), 'not complete');
  // a missing additionalProperties: still only the declared properties
  CheckAll('{"type":"object","properties":{"a":{"type":"integer"}}}',
    ['{"a":1}', '{}'], ['{"b":1}', '{"a":1,"b":2}'], 'open object');
  // an object without properties: any object; additionalProperties:false: {}
  CheckAll('{"type":"object"}', ['{}', '{"x":[1,{"y":null}]}'], ['[]'], 'any object');
  CheckAll('{"type":"object","additionalProperties":false}', ['{}'], ['{"x":1}'],
    'empty object');
  CheckAll('object', ['{}', '{"a":"b"}'], ['[]', '1'], 'json_object');
  CheckAll('any', ['1', '"s"', '[true,{"a":null}]', '-1.5e-3', 'false'],
    ['', 'tru', '{a:1}', '[1,]', '01'], 'any value');
  CheckAll('', ['null', '{}'], ['x'], 'empty schema');
  CheckAll('true', ['null', '[1]', '"x"'], ['x'], 'the schema true');
  CheckAll(' true ', ['1'], [], 'the schema true with spaces');
  // an empty string as a value is no member name
  CheckAll('{"enum":["","a"]}', ['""', '"a"'], ['"b"'], 'an empty literal');
  // optional properties in the middle
  CheckAll('{"type":"object","properties":{"a":{"type":"boolean"},' +
    '"b":{"type":"null"},"c":{"type":"number"}},"required":["c"]}',
    ['{"c":1}', '{"a":true,"c":2.5}', '{"b":null,"c":-0.5e10}',
     '{"a":false,"b":null,"c":0}'],
    ['{"c":1,"a":true}', '{"a":true}', '{"b":1,"c":1}'], 'optional');
end;

procedure TTestInferGrammar.LiteralsAndAnyOf;
begin
  CheckAll('{"enum":[1,"x",null,true,-7]}', ['1', '"x"', 'null', 'true', '-7'],
    ['2', '"y"', 'false', '1.0', '10', '-70', '"x" '], 'enum');
  CheckAll('{"const":"fix"}', ['"fix"'], ['"fi"', '"fixe"'], 'const');
  CheckAll('{"enum":["ab","abc","b"]}', ['"ab"', '"abc"', '"b"'],
    ['"a"', '"abcd"', '"bb"'], 'enum prefixes');
  CheckAll('{"anyOf":[{"type":"string"},{"type":"null"}]}', ['"s"', 'null'],
    ['1', '{}'], 'anyOf string null');
  CheckAll('{"type":["integer","string"]}', ['12', '"12"'], ['1.5', 'null'],
    'type array');
  // merged: number with integer, string with literals
  CheckAll('{"anyOf":[{"type":"integer"},{"type":"number"}]}', ['1', '1.5'],
    ['"1"'], 'number and integer');
  CheckAll('{"anyOf":[{"type":"string"},{"enum":["a"]}]}', ['"a"', '"zz"'],
    ['1'], 'string and literal');
  CheckAll('{"anyOf":[{"enum":[1,2]},{"enum":[2,3]}]}', ['1', '2', '3'],
    ['4'], 'literal sets');
  CheckAll('{"type":"array","items":{"type":"number"}}',
    ['[]', '[1]', '[1, 2.5, -3e2]', '[ 0 ]'], ['[1,]', '[,1]', '["1"]'], 'array');
  CheckAll('{"type":"array"}', ['[]', '[1,"a",[null]]'], ['{}'], 'any array');
end;

procedure TTestInferGrammar.References;
const
  TREE = '{"$defs":{"node":{"type":"object","properties":{"v":{"type":' +
    '"integer"},"kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},' +
    '"required":["v"],"additionalProperties":false}},"$ref":"#/$defs/node"}';
begin
  CheckAll(TREE, ['{"v":1}', '{"v":1,"kids":[{"v":2},{"v":3,"kids":[]}]}',
    '{"v":1,"kids":[{"v":2,"kids":[{"v":4,"kids":[{"v":5}]}]}]}'],
    ['{"v":1,"kids":[{}]}', '{"kids":[]}'], 'tree');
  CheckAll('{"type":"object","properties":{"next":{"$ref":"#"}},' +
    '"additionalProperties":false}', ['{}', '{"next":{"next":{}}}'],
    ['{"next":1}'], 'root ref');
  CheckAll('{"$defs":{"x":true},"$ref":"#/$defs/x"}', ['1', '{"a":[]}'], [],
    'a boolean definition');
  CheckAll('{"type":"array","items":{"$ref":"#/$defs/n"},"$defs":{"n":false}}',
    ['[]'], ['[1]', '[null]'], 'items of a false definition');
  CheckAll('{"definitions":{"s":{"type":"string"}},"type":"object",' +
    '"properties":{"a":{"$ref":"#/definitions/s"}},"required":["a"]}',
    ['{"a":"x"}'], ['{"a":1}'], 'definitions');
  // an optional branch that cannot end is dropped, the rest stays
  CheckAll('{"type":"object","properties":{"a":{"type":"integer"},"loop":' +
    '{"$ref":"#/$defs/l"}},"required":["a"],"$defs":{"l":{"type":"object",' +
    '"properties":{"x":{"$ref":"#/$defs/l"}},"required":["x"]}}}',
    ['{"a":1}'], ['{"a":1,"loop":{}}', '{"a":1,"loop":{"x":{}}}'], 'no finite loop');
end;

procedure TTestInferGrammar.Refused;
begin
  CheckRefused('{"type":"string","pattern":"^a"}', 'pattern');
  CheckRefused('{"type":"string","minLength":1}', 'minLength');
  CheckRefused('{"type":"string","format":"date"}', 'format');
  CheckRefused('{"type":"integer","minimum":0}', 'minimum');
  CheckRefused('{"type":"array","items":{},"maxItems":2}', 'maxItems');
  CheckRefused('{"oneOf":[{"type":"string"}]}', 'oneOf');
  CheckRefused('{"allOf":[{"type":"string"}]}', 'allOf');
  CheckRefused('{"type":"object","patternProperties":{}}', 'patternProperties');
  CheckRefused('{"$ref":"http://example.org/s"}', 'remote ref');
  CheckRefused('{"$ref":"#/$defs/a%20b","$defs":{"a b":{}}}', 'percent ref');
  CheckRefused('{"$ref":"#/$defs/none"}', 'unknown ref');
  CheckRefused('{"enum":[{"a":1}]}', 'composite enum');
  CheckRefused('{"const":[1]}', 'composite const');
  CheckRefused('{"enum":[1.5]}', 'fractional literal');
  CheckRefused('{"const":1.00000000000000001}', 'a literal a double rounds');
  CheckRefused('{"enum":[1.0]}', 'an integral literal with a fraction');
  CheckRefused('{"enum":[1e2]}', 'a literal with an exponent');
  CheckRefused('{"type":"object","properties":{"":{"type":"string"}}}',
    'an empty member name');
  CheckRefused('{"type":"object","properties":{"a":{"type":"string"},' +
    '"a":{"type":"integer"}}}', 'a name twice');
  CheckRefused('{"type":"string","type":"integer"}', 'a keyword twice');
  CheckRefused('false', 'the schema false');
  CheckRefused('{"enum":[9007199254740993]}', 'beyond 2^53');
  CheckRefused('{"type":"objekt"}', 'unknown type');
  CheckRefused('{"anyOf":[{"type":"object","properties":{"a":{}}},' +
    '{"type":"object","properties":{"b":{}}}]}', 'ambiguous anyOf');
  CheckRefused('{"type":"object","properties":{"a":{"$ref":"#"}},' +
    '"required":["a"]}', 'no finite value');
  CheckRefused('{"enum":[]}', 'empty enum');
  CheckRefused('{"type":"object","required":["a"],' +
    '"additionalProperties":false}', 'a required property not declared');
  CheckRefused('[1]', 'no schema object');
  CheckRefused('{"type":', 'no valid JSON');
  CheckRefused('null', 'the schema null');
  CheckRefused(' "x"', 'a string as the schema');
  // escapes not supported
  CheckRefused('{"const":"' + #92'u0000"}', 'the escape of U+0000 in a literal');
  CheckRefused('{"type":"object","properties":{"' + #92'u0000":{}},' +
    '"required":["' + #92'u0000"]}', 'the escape of U+0000 in a name');
  Check(Matches('{"const":"' + #92#92'u0000"}', '"' + #92#92'u0000"'),
    'a backslash, then u0000: no escape');
  // no JSON outside the strings
  CheckRefused('{/*"*/ "a":{}, "":{"type":"integer"}, "required":[""]}',
    'a comment hiding an empty name');
  CheckRefused('{"type":"string" /* c */}', 'a block comment');
  CheckRefused('{"type":"string" // c'#10'}', 'a line comment');
  CheckRefused('{''type'':''string''}', 'quotes ''');
  CheckRefused('{type:"string"}', 'a name without quotes');
  CheckRefused('{'''':{},"required":[""]}', 'an empty name in quotes ''');
  CheckRefused('{"type":"string" //'#10'}', 'an empty line comment');
  Check(Matches('{"type":"integer","default":1E2,"examples":[-1.5e-3]}', '5'),
    'an exponent is no name');
  // no valid UTF-8 in a name or a literal
  CheckRefused('{"enum":["a' + JsonBytes([$ff]) + '"]}', 'a byte FF in a literal');
  CheckRefused('{"enum":["' + JsonBytes([$ed, $a0, $80]) + '"]}', 'an encoded surrogate in a literal');
  CheckRefused('{"type":"object","properties":{"' + JsonBytes([$c0, $80]) + '":{}}}',
    'an overlong name');
  // escapes only as JSON writes them, surrogates only in pairs
  CheckRefused('{"const":"' + #92'uD800x"}', 'a high surrogate, then a letter');
  CheckRefused('{"const":"' + #92'uDC00' + #92'uD800"}', 'a surrogate pair reversed');
  CheckRefused('{"const":"' + #92'uDC00xy"}', 'a low surrogate alone, then letters');
  CheckRefused('{"const":"' + #92'uD800' + #92'u0041"}', 'a high surrogate, then A');
  CheckRefused('{"const":"a' + #92'qb"}', 'an escape that is no JSON');
  CheckRefused('{"const":"' + #92'u00g1"}', 'an escape with a letter g');
  CheckRefused('{"const":"' + #92'u12"}', 'an escape too short');
  CheckRefused('{"const":"a'#9'b"}', 'a TAB in a string');
  CheckRefused('{true:{}}', 'true as a name');
  CheckRefused('{"type":"object","properties":{"a":{"type":"integer"}}},' +
    '"required":["a"]}', 'text after the value');
  CheckRefused('{"type":"string"}'#0'x', 'text after a #0');
  // strict JSON syntax: a comma between all items and members, none after
  // the last, numbers as RFC 8259 writes them, whitespace only space, TAB,
  // LF and CR - else a schema could mean less than its text
  CheckRefused('{"enum":[1 2 3]}', 'items without a comma');
  CheckRefused('{"enum":[true false]}', 'literals without a comma');
  CheckRefused('{"enum":[null "x"]}', 'null and a string without a comma');
  CheckRefused('{"type":"object","properties":{"a":{},"b":{}},' +
    '"required":["a" "b"]}', 'required names without a comma');
  CheckRefused('{"type":"string" "x":1}', 'members without a comma');
  CheckRefused('{"type":"string","x":"y" "z"}', 'a string after a member');
  CheckRefused('{"type":"string",}', 'a comma after the last member');
  CheckRefused('{"enum":[1,]}', 'a comma after the last item');
  CheckRefused('{"enum":[,1]}', 'a comma before the first item');
  CheckRefused('{,"type":"string"}', 'a comma before the first member');
  CheckRefused('{"type":"string","x":1 2}', 'two values for one name');
  CheckRefused('{"type":"string","x"}', 'a name without a value');
  CheckRefused('{"type":"string","x":}', 'a colon without a value');
  CheckRefused('{"enum":[01]}', 'a leading zero');
  CheckRefused('{"enum":[1.]}', 'no digit after the point');
  CheckRefused('{"enum":[1.,2]}', 'no digit after the point, then a comma');
  CheckRefused('{"enum":[1e,2]}', 'no digit in the exponent, then a comma');
  CheckRefused('{"enum":[.5]}', 'no digit before the point');
  CheckRefused('{"enum":[1e]}', 'no digit in the exponent');
  CheckRefused('{"enum":[+1]}', 'a plus sign');
  CheckRefused('{"enum":[-]}', 'a minus alone');
  CheckRefused('{"enum":[1-2]}', 'a minus inside');
  CheckRefused('{"enum":[tru]}', 'a literal cut');
  CheckRefused('{"enum":[1]]', 'an array closed by ]');
  CheckRefused('{"enum":[1}}', 'an array closed by }');
  CheckRefused('{"type":"string"}'#1, 'a control byte after the value');
  CheckRefused('{"type":'#1'"string"}', 'a control byte as whitespace');
  CheckRefused('{"type":'#11'"string"}', 'a vertical tab as whitespace');
  CheckRefused('true'#0, 'true, then a #0');
  CheckRefused(' ', 'only whitespace');
  CheckRefused('{"a":' + RawUtf8OfChar('[', LLM_JSON_MAX_DEPTH) +
    RawUtf8OfChar(']', LLM_JSON_MAX_DEPTH) + '}', 'nested too deep');
  Check(Matches(#9'{'#13#10' "type" :'#9'"integer" , "default":-0.5E+10,' +
    '"examples":[0,-0,1e5,2.25e-3,[],{},{"x":[null,true,false]}]}'#10, '7'),
    'all of the strict syntax');
  Check(Matches('{"examples":' + RawUtf8OfChar('[', LLM_JSON_MAX_DEPTH - 1) +
    RawUtf8OfChar(']', LLM_JSON_MAX_DEPTH - 1) + ',"type":"integer"}', '7'),
    'nested at the limit');
  Check(Matches(' true ', '7'), 'true with whitespace');
  // JSON Pointer escapes in one pass, no other ~
  CheckRefused('{"$defs":{"a~2b":{"const":7}},"$ref":"#/$defs/a~2b"}',
    'a ~ that is no escape');
  CheckRefused('{"$defs":{"a~":{"const":7}},"$ref":"#/$defs/a~"}',
    'a ~ at the end');
  Check(Matches('{"$defs":{"a~1b":{"const":7}},"$ref":"#/$defs/a~01b"}', '7'),
    '~01 is ~1, not /');
  // refused, though the compiler would skip the annotation (backlog B27)
  CheckRefused('{"type":"string","default":1e999}', 'a number beyond a double');
  Check(Matches('{"const":"' + #92'uD83D' + #92'uDE00' + #92'n' + #92'u00e4"}',
    '"' + JsonBytes([$f0, $9f, $98, $80]) + #92'n' + JsonBytes([$c3, $a4]) + '"'), 'a pair and other escapes');
  CheckRefused('{"type":"object","properties":{"' + #92'uDC00":{}}}',
    'a lone surrogate in a name');
end;

procedure TTestInferGrammar.StringsAndLimits;
const
  S = '{"type":"string"}';
  N = '{"type":"number"}';
var
  ws: RawUtf8;
begin
  CheckAll(S, ['""', '"' + JsonBytes([$c3, $a4, $e2, $82, $ac, $f0, $9f, $98, $80]) + '"',
    '"\n\t\"\\\/\b\f\r"', '"' + #92'u00e4' + #92'uD83D' + #92'uDE00"', '"' + #$7f + '"'],
   ['"' + JsonBytes([$c0, $80]) + '"',             // overlong
    '"' + JsonBytes([$ed, $a0, $80]) + '"',         // an encoded surrogate
    '"' + JsonBytes([$f4, $90, $80, $80]) + '"',     // beyond U+10FFFF
    '"' + JsonBytes([$c3]) + '"',                 // cut
    '"' + JsonBytes([$80]) + '"',                 // a lone continuation byte
    '"a'#10'b"',                      // a control character
    '"\x"', '"\u12"', '"\ud800"', '"' + #92'ude00"', '"' + #92'ud800' + #92'u0041"',
    '"x" ', ' "x"x'], 'strings');
  // no prefix that cannot end: the escape after a high surrogate, a low one
  Check(not PrefixOk(S, '"' + #92'uD800' + #92'u0'), 'after a high surrogate: D');
  Check(not PrefixOk(S, '"' + #92'uD800' + #92'uDB'), 'after a high surrogate: DC..DF');
  Check(PrefixOk(S, '"' + #92'uD800' + #92'uD'), 'after a high surrogate: D is fine');
  Check(PrefixOk(S, '"' + #92'uD800' + #92'udc'), 'a low surrogate in lower case');
  Check(not PrefixOk(S, '"' + #92'uDC'), 'a low surrogate alone');
  Check(not PrefixOk(S, '"' + #92'udf'), 'a low surrogate alone, lower case');
  Check(PrefixOk(S, '"' + #92'uDB'), 'a high surrogate may start');
  // whitespace: up to INFER_JSON_WS_MAX per gap, none after the value
  ws := RawUtf8OfChar(' ', INFER_JSON_WS_MAX);
  Check(Matches('any', ws + '[' + ws + '1' + ws + ']'), 'whitespace at the cap');
  Check(not Matches('any', ws + ' 1'), 'whitespace beyond the cap');
  Check(not Matches('any', '1 '), 'nothing after the value');
  Check(not Matches('any', '{} '), 'nothing after an object');
  // digits: up to INFER_JSON_DIGITS_MAX per part
  Check(Matches(N, RawUtf8OfChar('9', INFER_JSON_DIGITS_MAX)), 'digits at the cap');
  Check(not Matches(N, RawUtf8OfChar('9', INFER_JSON_DIGITS_MAX + 1)),
    'digits beyond the cap');
  Check(Matches(N, '1.' + RawUtf8OfChar('0', INFER_JSON_DIGITS_MAX) + 'e-' +
    RawUtf8OfChar('1', INFER_JSON_DIGITS_MAX)), 'each part capped');
  CheckAll(N, ['0', '-0', '0.5', '1E+3', '1e-0'],
    ['-', '1.', '.5', '1e', '+1', '00', '1.e3', 'NaN', 'Infinity'], 'numbers');
end;

procedure TTestInferGrammar.UndoLog;
var
  g: TInferJsonGrammar;
  m: TInferJsonMatcher;
  i, j, mark: PtrInt;
  ok: boolean;
  t: RawUtf8;
begin
  t := '{"name":"J' + JsonBytes([$c3, $a4]) + #92'u00e4","age":12,"tags":["a"]}';
  g := TInferJsonGrammar.Create(PERSON);
  m := TInferJsonMatcher.Create(g);
  try
    Check(m.AtStart, 'at start');
    // at every position: feed the rest, roll back, then the next byte only
    ok := true;
    for i := 1 to length(t) do
    begin
      mark := m.Mark;
      for j := i to length(t) do
        if not m.Feed(ord(t[j])) then
          ok := false;
      if not m.Accepting then
        ok := false;
      m.Rollback(mark);
      // a byte the grammar refuses changes nothing either
      m.Feed(ord('#'));
      m.Rollback(mark);
      if not m.Feed(ord(t[i])) then
        ok := false;
      m.Commit;
    end;
    Check(ok, 'every rest from every position after a rollback');
    Check(m.Accepting and m.Done, 'the whole answer');
    Check(not m.AtStart, 'no longer at start');
    m.Reset;
    Check(m.AtStart and not m.Accepting, 'reset');
    Check(m.FeedBytes(pointer(t), length(t)) and m.Accepting, 'again');
  finally
    m.Free;
    g.Free;
  end;
end;

procedure TTestInferGrammar.Walk(aGrammar: TInferJsonGrammar;
  aTokens: TInferJsonTokens; aSeed: cardinal; const aLabel: RawUtf8;
  out aText: RawUtf8; out aStopped: boolean);
var
  m, r: TInferJsonMatcher;
  step, id, n, pick, mismatch: PtrInt;
  allowed: TIntegerDynArray;
  ok: boolean;
  b: RawByteString;
  state: cardinal;

  function Rand(aMax: PtrInt): PtrInt; // xorshift32: the same walk every run
  begin
    state := state xor (state shl 13);
    state := state xor (state shr 17);
    state := state xor (state shl 5);
    result := state mod cardinal(aMax);
  end;

begin
  state := aSeed or 1;
  aText := '';
  aStopped := false;
  mismatch := 0;
  m := TInferJsonMatcher.Create(aGrammar);
  r := TInferJsonMatcher.Create(aGrammar);
  try
    SetLength(allowed, aTokens.Count);
    for step := 1 to 120 do
    begin
      // the answer may stop: then sometimes it does
      if m.Accepting and (Rand(4) = 0) then
      begin
        aStopped := true;
        break;
      end;
      n := 0;
      for id := 0 to aTokens.Count - 1 do
      begin
        // the reference: the whole answer and the token from a fresh state
        r.Reset;
        b := aTokens.Bytes(id);
        ok := (aTokens.Flags(id) * [jtfEmpty, jtfAdded] = []) and
          r.FeedBytes(pointer(aText), length(aText)) and
          r.FeedBytes(pointer(b), length(b));
        if ok <> aTokens.Accepts(m, id) then
          inc(mismatch);
        if ok then
        begin
          allowed[n] := id;
          inc(n);
        end;
      end;
      if n = 0 then
        break; // Done: nothing may follow
      // the structural pieces more often: the walks end
      pick := allowed[Rand(n)];
      if (Rand(2) = 0) then
        for id := 0 to n - 1 do
          if (aTokens.Bytes(allowed[id]) <> '') and
             (aTokens.Bytes(allowed[id])[1] in ['"', '}', ']', ',', '0'..'9']) and
             (Rand(3) = 0) then
          begin
            pick := allowed[id];
            break;
          end;
      b := aTokens.Bytes(pick);
      if not m.FeedBytes(pointer(b), length(b)) then
        inc(mismatch);
      m.Commit;
      aText := aText + b;
    end;
    if m.Done then
      aStopped := true;
  finally
    r.Free;
    m.Free;
  end;
  CheckEqual(mismatch, 0, aLabel + ': Accepts = the replay');
end;

procedure TTestInferGrammar.TokenMask;
const
  SCHEMAS: array[0..5] of RawUtf8 = (
    PERSON, 'any', 'object',
    '{"type":"array","items":{"anyOf":[{"type":"string"},{"type":"integer"},' +
      '{"type":"null"}]}}',
    '{"enum":["true","false",true,12,-1]}',
    '{"type":"object","properties":{"t":{"type":"string"},"n":{"type":' +
      '"number"},"b":{"type":"boolean"}},"required":["t","n","b"]}');
var
  tok: TGrammarTestTokenizer;
  tokens: TInferJsonTokens;
  g: TInferJsonGrammar;
  s, w, stopped: PtrInt;
  text: RawUtf8;
  stop: boolean;
  valid: boolean;
begin
  tok := TGrammarTestTokenizer.CreateTest;
  tokens := TInferJsonTokens.Create(tok, tok.VocabSize);
  try
    Check(jtfEmpty in tokens.Flags(EMPTY_ID), 'the empty id');
    Check(jtfAdded in tokens.Flags(ADDED_A), 'an added id');
    Check(not (jtfStringSafe in tokens.Flags(ADDED_A)), 'added: never safe');
    Check(jtfStringSafe in tokens.Flags(256 + 15), 'a word is safe');
    Check(not (jtfStringSafe in tokens.Flags(256 + 21)), 'a quote is not');
    Check(not (jtfStringSafe in tokens.Flags(256 + 22)), 'a backslash is not');
    Check(not (jtfStringSafe in tokens.Flags($c3)), 'a lead byte alone is not');
    Check(jtfStringSafe in tokens.Flags(256 + 19), 'a whole character is');
    for s := 0 to high(SCHEMAS) do
    begin
      g := TInferJsonGrammar.Create(SCHEMAS[s]);
      try
        stopped := 0;
        valid := true;
        for w := 1 to 12 do
        begin
          Walk(g, tokens, s * 1000 + w, FormatUtf8('schema % walk %', [s, w]),
            text, stop);
          if stop then
          begin
            inc(stopped);
            if not IsValidJson(text, true) then
            begin
              valid := false;
              AddConsole('invalid: %', [text]);
            end;
          end;
        end;
        CheckUtf8(stopped > 0, 'schema %: some walks stop', [s]);
        CheckUtf8(valid, 'schema %: stopped walks are JSON', [s]);
      finally
        g.Free;
      end;
    end;
  finally
    tokens.Free;
    tok.Free;
  end;
end;

procedure TTestInferGrammar.SamplerMask;
var
  s: TInferSampling;
  sampler: TInferSampler;
  logits: array[0..199] of single;
  i, k, seed, id: PtrInt;
  only, inside: boolean;
begin
  for i := 0 to high(logits) do
    PCardinal(@logits[i])^ := $ff800000; // -Inf
  logits[17] := 3;
  for k := 0 to 3 do
  begin
    FillCharFast(s, SizeOf(s), 0);
    s.Temperature := 0.8;
    s.TopP := 1;
    case k of
      0: s.TopK := 50;   // more than the candidates
      1: s.TopK := 1;
      2: s.TopP := 0.9;
      3: s.MinP := 0.1;
    end;
    // one finite logit: always that one
    only := true;
    for seed := 1 to 200 do
    begin
      s.Seed := seed;
      sampler := TInferSampler.Create(s);
      try
        if sampler.Next(@logits, length(logits)) <> 17 then
          only := false;
      finally
        sampler.Free;
      end;
    end;
    CheckUtf8(only, 'setting %: the one finite logit', [k]);
  end;
  // 51 finite logits, top-k 60: never a masked one
  for i := 100 to 150 do
    logits[i] := (i mod 7) * 0.25;
  FillCharFast(s, SizeOf(s), 0);
  s.Temperature := 1;
  s.TopP := 1;
  s.TopK := 60;
  inside := true;
  for seed := 1 to 300 do
  begin
    s.Seed := seed;
    sampler := TInferSampler.Create(s);
    try
      id := sampler.Next(@logits, length(logits));
      if (id <> 17) and ((id < 100) or (id > 150)) then
        inside := false;
    finally
      sampler.Free;
    end;
  end;
  Check(inside, 'top-k beyond the finite logits: only those');
end;


procedure TTestInferGrammar.ControlInventory;
var
  tok: TGrammarTestTokenizer;
  tokens: TInferJsonTokens;
  parser: TNativeOutputParser;
  refused: boolean;
begin
  tok := TGrammarTestTokenizer.CreateTest;
  tokens := TInferJsonTokens.Create(tok, tok.VocabSize);
  parser := TQwen3OutputParser.Create(tok);
  try
    refused := false;
    try
      TNativeConstrainedStep.Create(parser, TInferJsonGrammar.Create('any'),
        tokens).Free;
    except
      on ELlmClient do
        refused := true;
    end;
    Check(refused, 'a stop id the tokenizer does not mark: refused');
  finally
    parser.Free;
    tokens.Free;
    tok.Free;
  end;
end;


end.
