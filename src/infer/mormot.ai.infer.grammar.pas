/// native inference engine - constrained decoding to a JSON Schema
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - TInferJsonGrammar compiles a JSON Schema (a subset) into a table of
//   nodes; TInferJsonMatcher feeds the bytes of an
//   answer into it, as a pushdown automaton with an undo log, and tells which
//   bytes may follow; TInferJsonTokens holds the bytes of every token, so a
//   caller masks the logits of every token whose bytes the matcher refuses
// - the output is narrower than the schema allows, never wider: properties
//   come in the order of the schema, an optional one may be left out at its
//   place; only the declared properties are written (a missing
//   additionalProperties allows more, false allows no more); strings and
//   literals are written in one canonical form (literals exactly as given,
//   integers without fraction or exponent); whitespace is allowed between the
//   tokens of JSON, at most INFER_JSON_WS_MAX bytes per gap, none after the
//   value; digits at most INFER_JSON_DIGITS_MAX per part of a number
// - supported: type (a name or an array), properties, required,
//   additionalProperties (true, false or {}), items, enum and const (scalars;
//   numbers only integral within +-2^53), anyOf, $ref to "#", "#/$defs/NAME" and
//   "#/definitions/NAME" (recursion through objects and arrays), $defs and
//   definitions; annotations are ignored (title, description, examples, default,
//   $comment, deprecated, readOnly, writeOnly, $schema and $id at the root);
//   every other keyword is refused: a constraint the output could break must
//   not pass silently
// - anyOf (and a type array) chooses its branch by the first byte of the value;
//   branches with the same first byte are merged when one contains the other
//   (a string and string literals, number and integer and integral literals,
//   any object and an object, literal sets), else refused as ambiguous
// - a property or items without a finite value (an object that requires
//   itself) is dropped; anyOf branches are merged before that, so two object
//   branches are refused as ambiguous even when one of them has no value; a
//   schema left without any value is refused
unit mormot.ai.infer.grammar;

{
  *****************************************************************************

    - TInferJsonGrammar: a JSON Schema compiled into nodes
    - TInferJsonMatcher: the bytes of an answer through a grammar, with undo
    - TInferJsonTokens: the bytes and classes of the tokens of a tokenizer

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.data,
  mormot.core.text,
  mormot.core.variants,
  mormot.core.json,
  mormot.ai.llm.types,
  mormot.ai.infer.tensor,
  mormot.ai.infer.unicode,
  mormot.ai.infer.tokenizer;

const
  /// the whitespace bytes allowed in one gap between JSON tokens: enough for
  // indentation, not for the endless whitespace a constrained model may fall
  // into
  INFER_JSON_WS_MAX = 24;
  /// the digits allowed in one part of a number (integer, fraction, exponent)
  INFER_JSON_DIGITS_MAX = 32;

type
  /// the first byte of a JSON value: { [ " - or digit t f n
  TInferJsonClass = (
    jcObject,
    jcArray,
    jcString,
    jcNumber,
    jcTrue,
    jcFalse,
    jcNull);

  /// what a base node of one class accepts
  TInferJsonBaseKind = (
    jbObject,
    jbAnyObject,
    jbArray,
    jbString,
    jbLiterals,
    jbNumber,
    jbInteger);

  /// a property of an object base node
  TInferJsonProp = record
    /// the name as it is written: a canonical JSON string, quotes included
    Key: RawUtf8;
    /// the node of its value
    Node: integer;
    /// false: may be left out
    Required: boolean;
  end;
  TInferJsonProps = array of TInferJsonProp;

  /// one way of writing a value whose first byte is of one class
  TInferJsonBase = record
    Kind: TInferJsonBaseKind;
    /// jbObject: the properties in the order of the schema
    Props: TInferJsonProps;
    /// jbObject: per next property p (0..length(Props)), the indexes of the
    // properties that may come next, sorted by their key bytes
    Keys: array of TIntegerDynArray;
    /// jbObject: per p, true when no required property is left from p on
    CanClose: TBooleanDynArray;
    /// jbArray: the node of the items, -1 when no item has a value (only [])
    Items: integer;
    /// jbLiterals: the canonical JSON texts, sorted by their bytes
    Literals: TRawUtf8DynArray;
  end;
  TInferJsonBases = array of TInferJsonBase;

  /// a node: which base writes a value starting with which class (-1 none)
  TInferJsonNode = record
    Cls: array[TInferJsonClass] of integer;
  end;
  TInferJsonNodes = array of TInferJsonNode;

  /// a JSON Schema compiled into nodes - immutable once created, so one
  // grammar may serve several matchers on several threads
  TInferJsonGrammar = class
  protected
    fBases: TInferJsonBases;
    fNodes: TInferJsonNodes;
    fRoot: integer;
    fAny: integer;
  public
    /// compile aSchema (a JSON Schema as JSON text); aSchema = '' or 'any'
    // stands for any JSON value, 'object' for any JSON object
    // - raises EInferError for a keyword outside the subset, a reference that
    // cannot be resolved, an ambiguous anyOf or a schema without any value
    constructor Create(const aSchema: RawUtf8);
    /// the node of the answer
    property Root: integer
      read fRoot;
    /// the nodes
    property Nodes: TInferJsonNodes
      read fNodes;
    /// the base nodes
    property Bases: TInferJsonBases
      read fBases;
  end;

  /// one level of the stack of a TInferJsonMatcher: no managed field, so a
  // frame is copied as bytes into the undo log
  TInferJsonFrame = record
    /// the node of a value not started yet (Phase = 0), else the base
    Node, Base: integer;
    Phase: integer;
    /// literal or key: the range of candidates still possible, the bytes read
    Lo, Hi, Off: integer;
    /// whitespace bytes in the current gap, digits of the current number part
    // or hex digits of an escape
    Cnt: integer;
    /// object: the next property; key: the property chosen
    Prop: integer;
    /// string: UTF-8 bytes still expected, the code point of an escape, the
    // sub-state of a number
    U: integer;
    /// string: the lowest second byte allowed after a lead byte, the highest
    Lo2, Hi2: integer;
  end;
  PInferJsonFrame = ^TInferJsonFrame;

  /// an entry of the undo log
  TInferJsonUndo = record
    Index, Depth: integer;
    Frame: TInferJsonFrame;
  end;

  /// the bytes of one answer through a TInferJsonGrammar
  // - Feed appends; Mark / Rollback undo what was fed since the mark, so a
  // caller tries the bytes of every token from the same state; Commit drops
  // the undo log once a token was chosen
  // - not thread-safe: one per answer
  TInferJsonMatcher = class
  protected
    fGrammar: TInferJsonGrammar;
    fStack: array of TInferJsonFrame;
    fDepth: integer;
    fLog: array of TInferJsonUndo;
    fLogLen: integer;
    procedure Save(aIndex: integer);
    procedure Push(const aFrame: TInferJsonFrame);
    procedure Pop;
    function StartValue(aNode: integer; b: byte): boolean;
    function FeedTop(b: byte; out aRefeed: boolean): boolean;
    function LitStep(var f: TInferJsonFrame; const aList: TRawUtf8DynArray;
      const aIdx: TIntegerDynArray; b: byte; out aComplete: boolean): boolean;
    function LitComplete(const f: TInferJsonFrame; const aList: TRawUtf8DynArray;
      const aIdx: TIntegerDynArray): boolean;
    procedure ChildDone(const aChild: TInferJsonFrame);
  public
    /// a matcher at the start of a value of aGrammar.Root (aGrammar not owned)
    constructor Create(aGrammar: TInferJsonGrammar);
    /// back to the start
    procedure Reset;
    /// one more byte: false (and nothing changed but the undo log) when the
    // grammar refuses it
    function Feed(b: byte): boolean;
    /// FeedBytes of aLen bytes: false at the first refused one (Rollback to a
    // Mark undoes the ones before)
    function FeedBytes(p: PByteArray; aLen: PtrInt): boolean;
    /// the undo position now
    function Mark: integer;
    /// undo every byte fed since aMark
    procedure Rollback(aMark: integer);
    /// forget the undo log: the bytes fed stay
    procedure Commit;
    /// true when the answer may end here: the value is complete
    function Accepting: boolean;
    /// true when the value is complete and nothing may follow
    function Done: boolean;
    /// true when nothing but whitespace was fed yet
    function AtStart: boolean;
    /// true when the next byte is inside a free string, not inside a UTF-8
    // sequence or an escape: a token of complete UTF-8 characters without ",
    // \ and control characters keeps the state as it is
    function InFreeString: boolean;
    /// the grammar
    property Grammar: TInferJsonGrammar
      read fGrammar;
  end;

  /// the class of a token for the matcher
  TInferJsonTokenFlag = (
    /// no bytes: never chosen
    jtfEmpty,
    /// an added (control) token: never text of the answer
    jtfAdded,
    /// complete UTF-8 characters without ", \ and control characters: free
    // inside a string body (TInferJsonMatcher.InFreeString)
    jtfStringSafe);
  TInferJsonTokenFlags = set of TInferJsonTokenFlag;

  /// the bytes of the tokens 0..Count-1 of a tokenizer and their classes
  // - immutable once created: one per client, shared by its requests
  TInferJsonTokens = class
  protected
    fBytes: array of RawByteString;
    fFlags: array of TInferJsonTokenFlags;
    fCount: integer;
  public
    /// the ids 0..aCount-1 of aTokenizer (aCount <= its VocabSize)
    constructor Create(aTokenizer: TInferTokenizer; aCount: integer);
    /// the bytes of token aId
    function Bytes(aId: integer): RawByteString;
      {$ifdef HASINLINE}inline;{$endif}
    /// the classes of token aId
    function Flags(aId: integer): TInferJsonTokenFlags;
      {$ifdef HASINLINE}inline;{$endif}
    /// true when the bytes of aId are accepted by aMatcher from its state now
    // (the state is left as it was)
    function Accepts(aMatcher: TInferJsonMatcher; aId: integer): boolean;
    /// the ids
    property Count: integer
      read fCount;
  end;

/// the canonical JSON text of a string: quotes, \" \\ and control characters
// as \u00XX (\b \f \n \r \t as such), every other byte as it is
function InferJsonQuote(const aText: RawUtf8): RawUtf8;


implementation

const
  // phases of a frame
  PH_VALUE = 0;      // a value of Node, not started (whitespace allowed)
  PH_OBJ_FIRST = 1;  // after {: whitespace, a key or }
  PH_OBJ_WAITKEY = 2; // a key child runs
  PH_OBJ_COLON = 3;  // after the key: whitespace, then :
  PH_OBJ_WAITVAL = 4; // a value child runs
  PH_OBJ_AFTER = 5;  // after a value: whitespace, then , or }
  PH_OBJ_NEXT = 6;   // after ,: whitespace, then a key
  PH_ARR_FIRST = 7;  // after [: whitespace, an item or ]
  PH_ARR_WAITVAL = 8; // an item child runs
  PH_ARR_AFTER = 9;  // after an item: whitespace, then , or ]
  PH_ARR_NEXT = 10;  // after ,: whitespace, then an item
  PH_STR = 11;       // inside a free string
  PH_STR_ESC = 12;   // after \
  PH_STR_HEX = 13;   // \u and Cnt hex digits so far, U the value
  PH_STR_LOW1 = 14;  // a high surrogate read: \ must follow
  PH_STR_LOW2 = 15;  // then u
  PH_STR_LOWHEX = 16; // then the low surrogate's hex digits
  PH_LIT = 17;       // a literal of Base, Lo..Hi still possible
  PH_KEY = 18;       // a key of the object Base at property Prop
  PH_NUM = 19;       // a number, sub-state in U

  // sub-states of a number
  NS_START = 0;  // nothing yet
  NS_MINUS = 1;  // after -
  NS_ZERO = 2;   // a leading 0 (end allowed)
  NS_INT = 3;    // integer digits (end allowed)
  NS_DOT = 4;    // after .
  NS_FRAC = 5;   // fraction digits (end allowed)
  NS_E = 6;      // after e or E
  NS_ESIGN = 7;  // after the sign of the exponent
  NS_EXP = 8;    // exponent digits (end allowed)

  /// a number literal must be integral within this range: a double holds it
  // exactly, so its text is the value
  MAX_EXACT = 9007199254740992;

function IsWs(b: byte): boolean;
  {$ifdef HASINLINE}inline;{$endif}
begin
  result := (b = 32) or (b = 10) or (b = 13) or (b = 9);
end;

function ClassOf(b: byte; out aClass: TInferJsonClass): boolean;
begin
  result := true;
  case b of
    ord('{'):
      aClass := jcObject;
    ord('['):
      aClass := jcArray;
    ord('"'):
      aClass := jcString;
    ord('-'), ord('0')..ord('9'):
      aClass := jcNumber;
    ord('t'):
      aClass := jcTrue;
    ord('f'):
      aClass := jcFalse;
    ord('n'):
      aClass := jcNull;
  else
    result := false;
  end;
end;

function InferJsonQuote(const aText: RawUtf8): RawUtf8;
const
  HEX: array[0..15] of AnsiChar = '0123456789abcdef';
var
  i: PtrInt;
  c: AnsiChar;
begin
  result := '"';
  for i := 1 to length(aText) do
  begin
    c := aText[i];
    case c of
      '"':
        result := result + '\"';
      '\':
        result := result + '\\';
      #8:
        result := result + '\b';
      #9:
        result := result + '\t';
      #10:
        result := result + '\n';
      #12:
        result := result + '\f';
      #13:
        result := result + '\r';
      #0..#7, #11, #14..#31:
        begin
          // char by char: a char added to a RawUtf8 is no string on Delphi
          Append(result, '\u00');
          Append(result, HEX[ord(c) shr 4]);
          Append(result, HEX[ord(c) and 15]);
        end;
    else
      Append(result, c);
    end;
  end;
  result := result + '"';
end;

/// bytewise order of two literals (a prefix first)
function LitCompare(const a, b: RawUtf8): integer;
var
  i, n: PtrInt;
begin
  n := length(a);
  if length(b) < n then
    n := length(b);
  for i := 1 to n do
    if a[i] <> b[i] then
    begin
      result := ord(a[i]) - ord(b[i]);
      exit;
    end;
  result := length(a) - length(b);
end;

procedure SortLiterals(var a: TRawUtf8DynArray);
var
  i, j: PtrInt;
  t: RawUtf8;
begin
  // insertion sort: a schema has few literals; duplicates dropped
  for i := 1 to high(a) do
  begin
    t := a[i];
    j := i - 1;
    while (j >= 0) and (LitCompare(a[j], t) > 0) do
    begin
      a[j + 1] := a[j];
      dec(j);
    end;
    a[j + 1] := t;
  end;
  j := 0;
  for i := 0 to high(a) do
    if (i = 0) or (a[i] <> a[j - 1]) then
    begin
      a[j] := a[i];
      inc(j);
    end;
  SetLength(a, j);
end;


{ ************ TInferJsonGrammar: the compiler }

type
  /// a JSON Schema type name
  TSchemaType = (
    stObject,
    stArray,
    stString,
    stNumber,
    stInteger,
    stBoolean,
    stNull);
  TSchemaTypes = set of TSchemaType;

  /// a node while compiling: its own bases and the nodes it refers to
  TDraftNode = record
    Bases: TIntegerDynArray;
    Refs: TIntegerDynArray;
    State: integer; // 0 not resolved, 1 resolving, 2 resolved
  end;

  /// the compiler: a TDocVariantData walk, with the root kept for $ref
  TSchemaCompiler = class
  public
    Root: TDocVariantData;
    Bases: TInferJsonBases;
    Drafts: array of TDraftNode;
    Nodes: TInferJsonNodes;
    RefNames: TRawUtf8DynArray;
    RefNodes: TIntegerDynArray;
    AnyNode: integer;
    procedure Refuse(const aFmt: RawUtf8; const aArgs: array of const);
    function NewNode: integer;
    function NewBase(aKind: TInferJsonBaseKind): integer;
    procedure AddBase(aNode, aBase: integer);
    procedure AddRef(aNode, aRef: integer);
    function MakeAny: integer;
    function CompileValue(const aValue: variant; const aPath: RawUtf8;
      aAtRoot: boolean): integer;
    function CompileObject(aSchema: PDocVariantData; const aPath: RawUtf8;
      aAtRoot: boolean): integer;
    function ResolveRef(const aRef, aPath: RawUtf8): integer;
    function Literal(const aValue: variant; const aPath: RawUtf8;
      out aText: RawUtf8; out aType: TSchemaType): boolean;
    procedure Resolve(aNode: integer);
    function Merge(aClass: TInferJsonClass; const aList: TIntegerDynArray): integer;
    procedure Finish;
  end;

const
  SCHEMA_TYPE_NAME: array[TSchemaType] of RawUtf8 = (
    'object', 'array', 'string', 'number', 'integer', 'boolean', 'null');
  CLASS_NAME: array[TInferJsonClass] of RawUtf8 = (
    'object', 'array', 'string', 'number', 'true', 'false', 'null');

procedure TSchemaCompiler.Refuse(const aFmt: RawUtf8; const aArgs: array of const);
begin
  EInferError.RaiseUtf8('JSON Schema: ' + aFmt, aArgs);
end;

function TSchemaCompiler.NewNode: integer;
begin
  result := length(Drafts);
  SetLength(Drafts, result + 1);
end;

function TSchemaCompiler.NewBase(aKind: TInferJsonBaseKind): integer;
begin
  result := length(Bases);
  SetLength(Bases, result + 1);
  Bases[result].Kind := aKind;
  Bases[result].Items := -1;
end;

procedure TSchemaCompiler.AddBase(aNode, aBase: integer);
var
  n: integer;
begin
  n := length(Drafts[aNode].Bases);
  SetLength(Drafts[aNode].Bases, n + 1);
  Drafts[aNode].Bases[n] := aBase;
end;

procedure TSchemaCompiler.AddRef(aNode, aRef: integer);
var
  n: integer;
begin
  n := length(Drafts[aNode].Refs);
  SetLength(Drafts[aNode].Refs, n + 1);
  Drafts[aNode].Refs[n] := aRef;
end;

function TSchemaCompiler.MakeAny: integer;
var
  b: integer;

  procedure Lit(const aText: RawUtf8);
  begin
    b := NewBase(jbLiterals);
    SetLength(Bases[b].Literals, 1);
    Bases[b].Literals[0] := aText;
    AddBase(result, b);
  end;

begin
  // any JSON value: any object, any array, string, number, true, false, null
  result := NewNode;
  AddBase(result, NewBase(jbAnyObject));
  b := NewBase(jbArray);
  Bases[b].Items := result;
  AddBase(result, b);
  AddBase(result, NewBase(jbString));
  AddBase(result, NewBase(jbNumber));
  Lit('true');
  Lit('false');
  Lit('null');
end;

function TSchemaCompiler.Literal(const aValue: variant; const aPath: RawUtf8;
  out aText: RawUtf8; out aType: TSchemaType): boolean;
var
  d: double;
  i: Int64;
  vt: cardinal;
begin
  // a scalar of enum or const as its canonical JSON text
  result := true;
  vt := TVarData(aValue).VType;
  if VarIsEmptyOrNull(aValue) then
  begin
    aText := 'null';
    aType := stNull;
  end
  else if vt = varBoolean then
  begin
    if TVarData(aValue).VBoolean then
      aText := 'true'
    else
      aText := 'false';
    aType := stBoolean;
  end
  else if VarIsString(aValue) then
  begin
    aText := InferJsonQuote(VariantToUtf8(aValue));
    aType := stString;
  end
  else if (vt <> varDouble) and (vt <> varSingle) and (vt <> varCurrency) and
          VariantToInt64(aValue, i) then
  begin
    if (i > MAX_EXACT) or (i < -MAX_EXACT) then
      Refuse('% holds an integer beyond +-2^53, not supported', [aPath]);
    aText := Int64ToUtf8(i);
    aType := stInteger;
  end
  else if VariantToDouble(aValue, d) then
    // a fraction, an exponent or beyond Int64: the double may differ from the
    // number written (1.00000000000000001 is 1), so no literal of it
    Refuse('% holds a number with a fraction, an exponent or beyond +-2^53, ' +
      'not supported', [aPath])
  else
    result := false; // an object or an array
end;

function TSchemaCompiler.ResolveRef(const aRef, aPath: RawUtf8): integer;
var
  i, j: PtrInt;
  name, key, plain: RawUtf8;
  defs: PDocVariantData;
  target: PVariant;
begin
  for i := 0 to high(RefNames) do
    if RefNames[i] = aRef then
    begin
      result := RefNodes[i];
      exit;
    end;
  target := nil;
  if aRef = '#' then
    key := ''
  else
  begin
    if PosEx('%', aRef) > 0 then
      Refuse('% has the $ref "%" with a percent escape, not supported', [aPath, aRef]);
    if copy(aRef, 1, 8) = '#/$defs/' then
    begin
      key := '$defs';
      name := copy(aRef, 9, maxInt);
    end
    else if copy(aRef, 1, 14) = '#/definitions/' then
    begin
      key := 'definitions';
      name := copy(aRef, 15, maxInt);
    end
    else
      Refuse('% has the $ref "%": only "#", "#/$defs/NAME" and ' +
        '"#/definitions/NAME" are supported', [aPath, aRef]);
    if PosEx('/', name) > 0 then
      Refuse('% has the $ref "%" into a definition, not supported', [aPath, aRef]);
    // JSON Pointer: ~1 is /, ~0 is ~, in one pass; any other ~ is refused
    plain := '';
    j := 1;
    while j <= length(name) do
    begin
      if name[j] <> '~' then
        Append(plain, name[j])
      else if (j < length(name)) and (name[j + 1] = '0') then
      begin
        Append(plain, '~');
        inc(j);
      end
      else if (j < length(name)) and (name[j + 1] = '1') then
      begin
        Append(plain, '/');
        inc(j);
      end
      else
        Refuse('% has the $ref "%" with a ~ that is no escape', [aPath, aRef]);
      inc(j);
    end;
    name := plain;
    defs := nil;
    for i := 0 to Root.Count - 1 do
      if Root.Names[i] = key then
        defs := _Safe(Root.Values[i]);
    if (defs <> nil) and defs^.IsObject then
      for i := 0 to defs^.Count - 1 do
        if defs^.Names[i] = name then
          target := @defs^.Values[i]; // an object or a boolean
    if target = nil then
      Refuse('% has the $ref "%", which is not defined', [aPath, aRef]);
  end;
  // the node first, so a recursive reference finds it
  result := NewNode;
  i := length(RefNames);
  SetLength(RefNames, i + 1);
  SetLength(RefNodes, i + 1);
  RefNames[i] := aRef;
  RefNodes[i] := result;
  if aRef = '#' then
    AddRef(result, CompileObject(@Root, '#', true))
  else if _Safe(target^)^.Kind = dvObject then
    AddRef(result, CompileObject(_Safe(target^), aRef, false))
  else
    AddRef(result, CompileValue(target^, aRef, false));
end;

function TSchemaCompiler.CompileValue(const aValue: variant; const aPath: RawUtf8;
  aAtRoot: boolean): integer;
var
  d: PDocVariantData;
begin
  // a schema is an object or a boolean: true any value, false none
  if TVarData(aValue).VType = varBoolean then
  begin
    if TVarData(aValue).VBoolean then
      result := AnyNode
    else
      result := NewNode; // no base: no value
    exit;
  end;
  d := _Safe(aValue);
  if d^.Kind <> dvObject then
    Refuse('% is no schema (an object or a boolean)', [aPath]);
  result := CompileObject(d, aPath, aAtRoot);
end;

function TSchemaCompiler.CompileObject(aSchema: PDocVariantData;
  const aPath: RawUtf8; aAtRoot: boolean): integer;
var
  i, j, b, n: PtrInt;
  name: RawUtf8;
  v: PVariant;
  types: TSchemaTypes;
  t: TSchemaType;
  found, hasEnum, hasConst, hasAnyOf, hasRef, hasOther, closed: boolean;
  enumV, constV, anyOfV, propsV, reqV, itemsV, addV, typeV: PVariant;
  lits, consts: TRawUtf8DynArray;
  litTypes: array of TSchemaType;
  txt, ref: RawUtf8;
  lt: TSchemaType;
  props, req, arr: PDocVariantData;
  reqNames: TRawUtf8DynArray;

  function SchemaTypeOf(const aName: RawUtf8): TSchemaType;
  var
    k: TSchemaType;
  begin
    for k := low(k) to high(k) do
      if SCHEMA_TYPE_NAME[k] = aName then
      begin
        result := k;
        exit;
      end;
    Refuse('% has the unknown type "%"', [aPath, aName]);
    result := stNull;
  end;

  function InReq(const aName: RawUtf8): boolean;
  var
    k: PtrInt;
  begin
    for k := 0 to high(reqNames) do
      if reqNames[k] = aName then
      begin
        result := true;
        exit;
      end;
    result := false;
  end;

  function LitAllowed(aType: TSchemaType): boolean;
  begin
    // an integral literal is both an integer and a number
    result := (aType in types) or ((aType = stInteger) and (stNumber in types));
  end;

  procedure AddLiteral(const aText: RawUtf8; aType: TSchemaType);
  var
    c, c2: TInferJsonClass;
    k: PtrInt;
  begin
    if not ClassOf(ord(aText[1]), c) then
      exit;
    // one literal base per class (true / false / null alike)
    for k := 0 to high(Drafts[result].Bases) do
      if (Bases[Drafts[result].Bases[k]].Kind = jbLiterals) and
         (Bases[Drafts[result].Bases[k]].Literals <> nil) and
         ClassOf(ord(Bases[Drafts[result].Bases[k]].Literals[0][1]), c2) and
         (c2 = c) then
      begin
        AddRawUtf8(Bases[Drafts[result].Bases[k]].Literals, aText);
        exit;
      end;
    b := NewBase(jbLiterals);
    AddRawUtf8(Bases[b].Literals, aText);
    AddBase(result, b);
  end;

begin
  result := NewNode;
  enumV := nil;
  constV := nil;
  anyOfV := nil;
  propsV := nil;
  reqV := nil;
  itemsV := nil;
  addV := nil;
  typeV := nil;
  ref := '';
  hasRef := false;
  hasOther := false;
  for i := 0 to aSchema^.Count - 1 do
  begin
    name := aSchema^.Names[i];
    v := @aSchema^.Values[i];
    if name = 'type' then
      typeV := v
    else if name = 'enum' then
      enumV := v
    else if name = 'const' then
      constV := v
    else if name = 'anyOf' then
      anyOfV := v
    else if name = 'properties' then
      propsV := v
    else if name = 'required' then
      reqV := v
    else if name = 'items' then
      itemsV := v
    else if name = 'additionalProperties' then
      addV := v
    else if name = '$ref' then
    begin
      hasRef := true;
      if not VarIsString(v^) then
        Refuse('% has a $ref that is no string', [aPath]);
      ref := VariantToUtf8(v^);
    end
    else if (name = '$defs') or (name = 'definitions') then
    begin
      if not aAtRoot then
        Refuse('% has % below the root, not supported', [aPath, name]);
    end
    else if (name = 'title') or (name = 'description') or (name = 'examples') or
            (name = 'default') or (name = '$comment') or (name = 'deprecated') or
            (name = 'readOnly') or (name = 'writeOnly') then
      // annotations: no constraint
    else if (name = '$schema') and aAtRoot then
    begin
      txt := VariantToUtf8(v^);
      if (txt <> 'http://json-schema.org/draft-07/schema#') and
         (txt <> 'http://json-schema.org/draft-07/schema') and
         (txt <> 'https://json-schema.org/draft/2019-09/schema') and
         (txt <> 'https://json-schema.org/draft/2020-12/schema') then
        Refuse('% has the $schema "%": only draft-07, 2019-09 and 2020-12', [aPath, txt]);
    end
    else if (name = '$id') and aAtRoot then
      // the base of the document: every $ref here is a fragment of it
    else
      Refuse('% has the keyword "%", not supported by the native engine',
        [aPath, name]);
    if (name <> '$ref') and (name <> 'anyOf') and (name <> '$defs') and
       (name <> 'definitions') and (name <> 'title') and (name <> 'description') and
       (name <> 'examples') and (name <> 'default') and (name <> '$comment') and
       (name <> 'deprecated') and (name <> 'readOnly') and (name <> 'writeOnly') and
       (name <> '$schema') and (name <> '$id') then
      hasOther := true;
  end;
  hasAnyOf := anyOfV <> nil;
  // $ref and anyOf: alone (beside annotations and the definitions) - their
  // siblings would apply as well (allOf), which is not supported
  if hasRef or hasAnyOf then
  begin
    if hasOther or (hasRef and hasAnyOf) then
      Refuse('% has $ref or anyOf beside other constraints, not supported', [aPath]);
    if hasRef then
      AddRef(result, ResolveRef(ref, aPath))
    else
    begin
      arr := _Safe(anyOfV^);
      if (arr^.Kind <> dvArray) or (arr^.Count = 0) then
        Refuse('% has an anyOf that is no array of schemas', [aPath]);
      for i := 0 to arr^.Count - 1 do
        AddRef(result, CompileValue(arr^.Values[i],
          FormatUtf8('%/anyOf/%', [aPath, i]), false));
    end;
    exit;
  end;
  // the types: all without "type"
  if typeV = nil then
    types := [low(TSchemaType)..high(TSchemaType)]
  else if VarIsString(typeV^) then
    types := [SchemaTypeOf(VariantToUtf8(typeV^))]
  else
  begin
    arr := _Safe(typeV^);
    if (arr^.Kind <> dvArray) or (arr^.Count = 0) then
      Refuse('% has a type that is no name nor array of names', [aPath]);
    types := [];
    for i := 0 to arr^.Count - 1 do
    begin
      if not VarIsString(arr^.Values[i]) then
        Refuse('% has a type that is no name nor array of names', [aPath]);
      include(types, SchemaTypeOf(VariantToUtf8(arr^.Values[i])));
    end;
  end;
  hasEnum := enumV <> nil;
  hasConst := constV <> nil;
  if hasEnum or hasConst then
  begin
    // literals: the enum (or the const), each one checked against the const
    // and the types - composite values are not supported
    lits := nil;
    litTypes := nil;
    consts := nil;
    if hasConst then
    begin
      if not Literal(constV^, aPath + '/const', txt, lt) then
        Refuse('% has an object or array const, not supported', [aPath]);
      AddRawUtf8(consts, txt);
    end;
    if hasEnum then
    begin
      arr := _Safe(enumV^);
      if arr^.Kind <> dvArray then
        Refuse('% has an enum that is no array', [aPath]);
      for i := 0 to arr^.Count - 1 do
      begin
        if not Literal(arr^.Values[i], FormatUtf8('%/enum/%', [aPath, i]), txt, lt) then
          Refuse('% has an object or array in its enum, not supported', [aPath]);
        if hasConst and (txt <> consts[0]) then
          continue;
        n := length(lits);
        SetLength(lits, n + 1);
        SetLength(litTypes, n + 1);
        lits[n] := txt;
        litTypes[n] := lt;
      end;
    end
    else
    begin
      SetLength(lits, 1);
      SetLength(litTypes, 1);
      lits[0] := consts[0];
      litTypes[0] := lt;
    end;
    for i := 0 to high(lits) do
      if LitAllowed(litTypes[i]) then
        AddLiteral(lits[i], litTypes[i]);
    for i := 0 to high(Drafts[result].Bases) do
      SortLiterals(Bases[Drafts[result].Bases[i]].Literals);
    exit; // no base when no literal is left: no value
  end;
  for t := low(t) to high(t) do
    if t in types then
      case t of
        stObject:
          begin
            // the declared properties in their order, then the required ones
            // not declared (any value) - unless additionalProperties is false
            closed := false;
            if addV <> nil then
              if TVarData(addV^).VType = varBoolean then
                closed := not TVarData(addV^).VBoolean
              else if (_Safe(addV^)^.Kind = dvObject) and (_Safe(addV^)^.Count = 0) then
                closed := false
              else
                Refuse('% has an additionalProperties schema, only true, false ' +
                  'or {} are supported', [aPath]);
            reqNames := nil;
            if reqV <> nil then
            begin
              req := _Safe(reqV^);
              if req^.Kind <> dvArray then
                Refuse('% has a required that is no array', [aPath]);
              for i := 0 to req^.Count - 1 do
              begin
                if not VarIsString(req^.Values[i]) then
                  Refuse('% has a required name that is no string', [aPath]);
                txt := VariantToUtf8(req^.Values[i]);
                if not InReq(txt) then
                  AddRawUtf8(reqNames, txt);
              end;
            end;
            props := nil;
            if propsV <> nil then
            begin
              props := _Safe(propsV^);
              if props^.Kind <> dvObject then
                Refuse('% has properties that are no object', [aPath]);
            end;
            if ((props = nil) or (props^.Count = 0)) and (reqNames = nil) then
            begin
              if closed then
                b := NewBase(jbObject) // {} only
              else
                b := NewBase(jbAnyObject);
              AddBase(result, b);
              continue;
            end;
            b := NewBase(jbObject);
            AddBase(result, b);
            if props <> nil then
              for i := 0 to props^.Count - 1 do
              begin
                for j := 0 to i - 1 do
                  if props^.Names[j] = props^.Names[i] then
                    Refuse('% declares the property "%" twice', [aPath, props^.Names[i]]);
                n := length(Bases[b].Props);
                SetLength(Bases[b].Props, n + 1);
                Bases[b].Props[n].Key := InferJsonQuote(props^.Names[i]);
                Bases[b].Props[n].Required := InReq(props^.Names[i]);
                Bases[b].Props[n].Node := CompileValue(props^.Values[i],
                  FormatUtf8('%/properties/%', [aPath, props^.Names[i]]), false);
              end;
            for i := 0 to high(reqNames) do
            begin
              found := false;
              if props <> nil then
                for j := 0 to props^.Count - 1 do
                  if props^.Names[j] = reqNames[i] then
                    found := true;
              if found then
                continue;
              if closed then
              begin
                // a required property that may not be written: no object
                Bases[b].Kind := jbLiterals; // a base without any literal
                Bases[b].Props := nil;
                break;
              end;
              n := length(Bases[b].Props);
              SetLength(Bases[b].Props, n + 1);
              Bases[b].Props[n].Key := InferJsonQuote(reqNames[i]);
              Bases[b].Props[n].Required := true;
              Bases[b].Props[n].Node := AnyNode;
            end;
          end;
        stArray:
          begin
            b := NewBase(jbArray);
            AddBase(result, b);
            // the node first: CompileValue may grow (and move) Bases
            if itemsV = nil then
              n := AnyNode
            else
              n := CompileValue(itemsV^, aPath + '/items', false);
            Bases[b].Items := n;
          end;
        stString:
          AddBase(result, NewBase(jbString));
        stNumber:
          AddBase(result, NewBase(jbNumber));
        stInteger:
          if not (stNumber in types) then
            AddBase(result, NewBase(jbInteger));
        stBoolean:
          begin
            AddLiteral('true', stBoolean);
            AddLiteral('false', stBoolean);
          end;
        stNull:
          AddLiteral('null', stNull);
      end;
end;

function BaseClass(const aBase: TInferJsonBase; out aClass: TInferJsonClass): boolean;
begin
  result := true;
  case aBase.Kind of
    jbObject, jbAnyObject:
      aClass := jcObject;
    jbArray:
      aClass := jcArray;
    jbString:
      aClass := jcString;
    jbNumber, jbInteger:
      aClass := jcNumber;
  else
    // literals: by their first byte; none (an impossible object) no class
    result := (aBase.Literals <> nil) and ClassOf(ord(aBase.Literals[0][1]), aClass);
  end;
end;

function TSchemaCompiler.Merge(aClass: TInferJsonClass;
  const aList: TIntegerDynArray): integer;
var
  i, j: PtrInt;
  k: TInferJsonBaseKind;
  all: boolean;
begin
  // one base for the values of one class from several branches - only where
  // one branch contains the others (or literal sets), else ambiguous
  result := aList[0];
  all := true;
  for i := 1 to high(aList) do
    if aList[i] <> result then
      all := false;
  if all then
    exit;
  case aClass of
    jcString, jcNumber:
      begin
        // free > (number > integer) > literals
        for k := jbString to jbInteger do
          if k <> jbLiterals then
            for i := 0 to high(aList) do
              if Bases[aList[i]].Kind = k then
              begin
                result := aList[i];
                exit;
              end;
      end;
    jcObject:
      for i := 0 to high(aList) do
        if Bases[aList[i]].Kind = jbAnyObject then
        begin
          result := aList[i];
          exit;
        end;
    jcArray:
      for i := 0 to high(aList) do
        if Bases[aList[i]].Items = AnyNode then
        begin
          result := aList[i];
          exit;
        end;
  end;
  if aClass in [jcObject, jcArray] then
    EInferError.RaiseUtf8('JSON Schema: an anyOf (or type array) with two ' +
      'different %s, not supported (ambiguous)', [CLASS_NAME[aClass]]);
  // literal sets only: their union
  result := NewBase(jbLiterals);
  for i := 0 to high(aList) do
    for j := 0 to high(Bases[aList[i]].Literals) do
      AddRawUtf8(Bases[result].Literals, Bases[aList[i]].Literals[j]);
  SortLiterals(Bases[result].Literals);
end;

procedure TSchemaCompiler.Resolve(aNode: integer);
var
  lists: array[TInferJsonClass] of TIntegerDynArray;
  c: TInferJsonClass;
  i, n: PtrInt;
  r: integer;

  procedure Add(aBase: integer);
  var
    k: PtrInt;
    cl: TInferJsonClass;
  begin
    if not BaseClass(Bases[aBase], cl) then
      exit;
    for k := 0 to high(lists[cl]) do
      if lists[cl][k] = aBase then
        exit;
    n := length(lists[cl]);
    SetLength(lists[cl], n + 1);
    lists[cl][n] := aBase;
  end;

begin
  if Drafts[aNode].State = 2 then
    exit;
  if Drafts[aNode].State = 1 then
    Refuse('a $ref or anyOf refers to itself without an object or array ' +
      'between', []);
  Drafts[aNode].State := 1;
  FillCharFast(lists, SizeOf(lists), 0);
  for i := 0 to high(Drafts[aNode].Bases) do
    Add(Drafts[aNode].Bases[i]);
  for i := 0 to high(Drafts[aNode].Refs) do
  begin
    r := Drafts[aNode].Refs[i];
    Resolve(r);
    for c := low(c) to high(c) do
      if Nodes[r].Cls[c] >= 0 then
        Add(Nodes[r].Cls[c]);
  end;
  for c := low(c) to high(c) do
    if lists[c] = nil then
      Nodes[aNode].Cls[c] := -1
    else
      Nodes[aNode].Cls[c] := Merge(c, lists[c]);
  Drafts[aNode].State := 2;
end;

procedure TSchemaCompiler.Finish;
var
  i, j, p, n, k, m: PtrInt;
  c: TInferJsonClass;
  live: TBooleanDynArray;
  changed, ok: boolean;
  t: integer;

  function NodeLive(aNode: integer): boolean;
  var
    cc: TInferJsonClass;
  begin
    for cc := low(cc) to high(cc) do
      if (Nodes[aNode].Cls[cc] >= 0) and live[Nodes[aNode].Cls[cc]] then
      begin
        result := true;
        exit;
      end;
    result := false;
  end;

begin
  SetLength(Nodes, length(Drafts));
  for i := 0 to high(Drafts) do
    Resolve(i);
  // the bases with a finite value: every one but an object whose required
  // properties have none (a fixpoint: objects may require each other)
  SetLength(live, length(Bases));
  for i := 0 to high(Bases) do
    live[i] := (Bases[i].Kind <> jbObject) and
      ((Bases[i].Kind <> jbLiterals) or (Bases[i].Literals <> nil));
  repeat
    changed := false;
    for i := 0 to high(Bases) do
      if not live[i] and (Bases[i].Kind = jbObject) then
      begin
        ok := true;
        for p := 0 to high(Bases[i].Props) do
          if Bases[i].Props[p].Required and not NodeLive(Bases[i].Props[p].Node) then
            ok := false;
        if ok then
        begin
          live[i] := true;
          changed := true;
        end;
      end;
  until not changed;
  // drop what has no value: such a class of a node, an optional property,
  // the items of an array (then only [])
  for i := 0 to high(Nodes) do
    for c := low(c) to high(c) do
      if (Nodes[i].Cls[c] >= 0) and not live[Nodes[i].Cls[c]] then
        Nodes[i].Cls[c] := -1;
  for i := 0 to high(Bases) do
  begin
    if (Bases[i].Kind = jbArray) and (Bases[i].Items >= 0) and
       not NodeLive(Bases[i].Items) then
      Bases[i].Items := -1;
    if Bases[i].Kind <> jbObject then
      continue;
    n := 0;
    for p := 0 to high(Bases[i].Props) do
      if NodeLive(Bases[i].Props[p].Node) then
      begin
        Bases[i].Props[n] := Bases[i].Props[p];
        inc(n);
      end;
    SetLength(Bases[i].Props, n);
    // the keys that may come at each position, sorted; the close allowed
    // where no required property is left
    SetLength(Bases[i].Keys, n + 1);
    SetLength(Bases[i].CanClose, n + 1);
    for p := 0 to n do
    begin
      Bases[i].CanClose[p] := true;
      for j := p to n - 1 do
        if Bases[i].Props[j].Required then
          Bases[i].CanClose[p] := false;
      m := 0;
      SetLength(Bases[i].Keys[p], n - p);
      for j := p to n - 1 do
      begin
        Bases[i].Keys[p][m] := j;
        inc(m);
        if Bases[i].Props[j].Required then
          break;
      end;
      SetLength(Bases[i].Keys[p], m);
      // insertion sort by key bytes
      for j := 1 to m - 1 do
      begin
        t := Bases[i].Keys[p][j];
        k := j - 1;
        while (k >= 0) and
              (LitCompare(Bases[i].Props[Bases[i].Keys[p][k]].Key,
                Bases[i].Props[t].Key) > 0) do
        begin
          Bases[i].Keys[p][k + 1] := Bases[i].Keys[p][k];
          dec(k);
        end;
        Bases[i].Keys[p][k + 1] := t;
      end;
    end;
  end;
end;


{ TInferJsonGrammar }

/// why the strings of aJson - one strict JSON value (LlmJsonIsOneValue) -
// are not supported, '' when they are: a surrogate escape out of its pair,
// the escape of U+0000 and an empty member name
// - the strings are found by their quotes, right for strict JSON
function LexicalRefusal(const aJson: RawUtf8): RawUtf8;
var
  i, n, start: PtrInt;
  u, lo: integer;

  // the four hex digits at aJson[aAt..aAt + 3] as a value, -1 when they are not
  function Hex4(aAt: PtrInt): integer;
  var
    k, h: integer;
  begin
    result := -1;
    if aAt + 3 > n then
      exit;
    h := 0;
    for k := 0 to 3 do
    begin
      case aJson[aAt + k] of
        '0'..'9':
          h := h * 16 + ord(aJson[aAt + k]) - ord('0');
        'a'..'f':
          h := h * 16 + ord(aJson[aAt + k]) - ord('a') + 10;
        'A'..'F':
          h := h * 16 + ord(aJson[aAt + k]) - ord('A') + 10;
      else
        exit;
      end;
    end;
    result := h;
  end;

  function SkipSpace(aAt: PtrInt): PtrInt;
  begin
    result := aAt;
    while (result <= n) and (aJson[result] in [#9, #10, #13, ' ']) do
      inc(result);
  end;

begin
  result := '';
  n := length(aJson);
  i := 1;
  while i <= n do
    if aJson[i] = '"' then
    begin
      start := i;
      inc(i);
      while (i <= n) and (aJson[i] <> '"') do
        if aJson[i] = '\' then
        begin
          if aJson[i + 1] <> 'u' then
            inc(i, 2) // one of the other JSON escapes
          else
          begin
            u := Hex4(i + 2); // four hex digits in strict JSON
            if u = 0 then
            begin
              result := 'the escape of U+0000, not supported';
              exit;
            end;
            if (u >= $dc00) and (u <= $dfff) then
            begin
              result := 'a low surrogate escape without its high one';
              exit;
            end;
            if (u >= $d800) and (u <= $dbff) then
            begin
              // the low one must follow as the next escape
              lo := -1;
              if (i + 7 <= n) and (aJson[i + 6] = '\') and
                 (aJson[i + 7] = 'u') then
                lo := Hex4(i + 8);
              if (lo < $dc00) or (lo > $dfff) then
              begin
                result := 'a high surrogate escape without its low one';
                exit;
              end;
              inc(i, 12);
            end
            else
              inc(i, 6);
          end;
        end
        else
          inc(i);
      inc(i); // after the closing quote
      if i - start = 2 then
      begin
        // an empty string: a name when a colon follows
        if (SkipSpace(i) <= n) and (aJson[SkipSpace(i)] = ':') then
        begin
          result := 'an empty member name, not supported';
          exit;
        end;
      end;
    end
    else
      inc(i);
end;

/// the first member name aDoc (or an object or array in it) holds twice, ''
// when none - the meaning of such a schema is not defined
function TwiceName(aDoc: PDocVariantData): RawUtf8;
var
  i, j: PtrInt;
begin
  result := '';
  if aDoc^.Kind = dvObject then
    for i := 1 to aDoc^.Count - 1 do
      for j := 0 to i - 1 do
        if aDoc^.Names[i] = aDoc^.Names[j] then
        begin
          result := aDoc^.Names[i];
          exit;
        end;
  for i := 0 to aDoc^.Count - 1 do
    if _Safe(aDoc^.Values[i])^.Kind <> dvUndefined then
    begin
      result := TwiceName(_Safe(aDoc^.Values[i]));
      if result <> '' then
        exit;
    end;
end;

/// true when a member name or a string value of aDoc (or of an object or array
// in it) is no valid UTF-8 - such bytes written in the schema would go as they
// are into a key or a literal of the answer
function HasBadUtf8(aDoc: PDocVariantData): boolean;
var
  i: PtrInt;
  txt: RawUtf8;
begin
  result := true;
  for i := 0 to aDoc^.Count - 1 do
  begin
    if (aDoc^.Kind = dvObject) and not IsStrictUtf8(pointer(aDoc^.Names[i]), length(aDoc^.Names[i])) then
      exit;
    if VarIsString(aDoc^.Values[i]) then
    begin
      txt := VariantToUtf8(aDoc^.Values[i]);
      if not IsStrictUtf8(pointer(txt), length(txt)) then
        exit;
    end
    else if (_Safe(aDoc^.Values[i])^.Kind <> dvUndefined) and
            HasBadUtf8(_Safe(aDoc^.Values[i])) then
      exit;
  end;
  result := false;
end;

constructor TInferJsonGrammar.Create(const aSchema: RawUtf8);
var
  c: TSchemaCompiler;
  any: TInferJsonNode;
  cl: TInferJsonClass;
  twice, refusal: RawUtf8;
begin
  inherited Create;
  c := TSchemaCompiler.Create;
  try
    c.AnyNode := c.MakeAny;
    if (aSchema = '') or (aSchema = 'any') then
      fRoot := c.AnyNode
    else if aSchema = 'object' then
    begin
      fRoot := c.NewNode;
      c.AddBase(fRoot, c.NewBase(jbAnyObject));
    end
    else if not LlmJsonIsOneValue(aSchema) then
      // anything else is refused before the document parser reads it
      c.Refuse('no single strict JSON value', [])
    else if TrimU(aSchema) = 'true' then // only JSON whitespace around it
      fRoot := c.AnyNode
    else if TrimU(aSchema) = 'false' then
      c.Refuse('the schema false has no value', [])
    else
    begin
      // a schema is an object (or true or false, above)
      if GotoNextNotSpace(pointer(aSchema))^ <> '{' then
        c.Refuse('the schema % is no object', [aSchema]);
      refusal := LexicalRefusal(aSchema);
      if refusal <> '' then
        c.Refuse('%', [refusal]);
      // names compared exactly (A and a apart); integers stay integers, any
      // other number becomes a double (refused as a literal)
      if not c.Root.InitJson(aSchema, JSON_FAST_FLOAT + [dvoNameCaseSensitive]) then
        c.Refuse('no valid JSON', []);
      twice := TwiceName(@c.Root);
      if twice <> '' then
        c.Refuse('the member name "%" twice in one object', [twice]);
      if HasBadUtf8(@c.Root) then
        c.Refuse('a name or a string that is no valid UTF-8', []);
      fRoot := c.CompileObject(@c.Root, '#', true);
    end;
    c.Finish;
    fBases := c.Bases;
    fNodes := c.Nodes;
    fAny := c.AnyNode;
  finally
    c.Free;
  end;
  any := fNodes[fRoot];
  for cl := low(cl) to high(cl) do
    if any.Cls[cl] >= 0 then
      exit;
  EInferError.RaiseUtf8('JSON Schema: no value satisfies the schema', []);
end;


{ ************ TInferJsonMatcher }

constructor TInferJsonMatcher.Create(aGrammar: TInferJsonGrammar);
begin
  inherited Create;
  fGrammar := aGrammar;
  SetLength(fStack, 16);
  SetLength(fLog, 64);
  Reset;
end;

procedure TInferJsonMatcher.Reset;
begin
  FillCharFast(fStack[0], SizeOf(fStack[0]), 0);
  fStack[0].Node := fGrammar.Root;
  fStack[0].Phase := PH_VALUE;
  fDepth := 1;
  fLogLen := 0;
end;

procedure TInferJsonMatcher.Save(aIndex: integer);
begin
  if fLogLen = length(fLog) then
    SetLength(fLog, fLogLen * 2);
  fLog[fLogLen].Index := aIndex;
  fLog[fLogLen].Depth := fDepth;
  if aIndex >= 0 then
    fLog[fLogLen].Frame := fStack[aIndex];
  inc(fLogLen);
end;

procedure TInferJsonMatcher.Push(const aFrame: TInferJsonFrame);
begin
  if fDepth = length(fStack) then
    SetLength(fStack, fDepth * 2);
  Save(fDepth); // the slot may hold a frame of an earlier state
  fStack[fDepth] := aFrame;
  inc(fDepth);
end;

procedure TInferJsonMatcher.Pop;
begin
  Save(-1);
  dec(fDepth);
end;

function TInferJsonMatcher.Mark: integer;
begin
  result := fLogLen;
end;

procedure TInferJsonMatcher.Rollback(aMark: integer);
var
  i: PtrInt;
begin
  for i := fLogLen - 1 downto aMark do
  begin
    if fLog[i].Index >= 0 then
      fStack[fLog[i].Index] := fLog[i].Frame;
    fDepth := fLog[i].Depth;
  end;
  fLogLen := aMark;
end;

procedure TInferJsonMatcher.Commit;
begin
  fLogLen := 0;
end;

function TInferJsonMatcher.AtStart: boolean;
begin
  result := (fDepth = 1) and (fStack[0].Phase = PH_VALUE);
end;

function TInferJsonMatcher.Done: boolean;
begin
  result := fDepth = 0;
end;

function TInferJsonMatcher.InFreeString: boolean;
begin
  result := (fDepth > 0) and (fStack[fDepth - 1].Phase = PH_STR) and
    (fStack[fDepth - 1].U = 0);
end;

function TInferJsonMatcher.LitComplete(const f: TInferJsonFrame;
  const aList: TRawUtf8DynArray; const aIdx: TIntegerDynArray): boolean;
begin
  // the range is sorted: a candidate that ends here comes first
  if aIdx = nil then
    result := length(aList[f.Lo]) = f.Off
  else
    result := false; // a key ends with its quote: never a prefix of another
end;

function TInferJsonMatcher.LitStep(var f: TInferJsonFrame;
  const aList: TRawUtf8DynArray; const aIdx: TIntegerDynArray; b: byte;
  out aComplete: boolean): boolean;
var
  i, lo, hi: integer;
  s: PRawUtf8;
begin
  // narrow Lo..Hi to the candidates with byte b at Off
  lo := -1;
  hi := -2;
  for i := f.Lo to f.Hi do
  begin
    if aIdx = nil then
      s := @aList[i]
    else
      s := @fGrammar.fBases[f.Base].Props[aIdx[i]].Key;
    if (length(s^) > f.Off) and (ord(s^[f.Off + 1]) = b) then
    begin
      if lo < 0 then
        lo := i;
      hi := i;
    end
    else if lo >= 0 then
      break; // sorted: the matching ones are contiguous
  end;
  result := lo >= 0;
  aComplete := false;
  if not result then
    exit;
  f.Lo := lo;
  f.Hi := hi;
  inc(f.Off);
  // complete and nothing longer possible: done
  if aIdx = nil then
    s := @aList[lo]
  else
    s := @fGrammar.fBases[f.Base].Props[aIdx[lo]].Key;
  aComplete := (length(s^) = f.Off) and (lo = hi);
end;

procedure TInferJsonMatcher.ChildDone(const aChild: TInferJsonFrame);
var
  p: PInferJsonFrame;
begin
  // the child was popped: its parent goes on
  if fDepth = 0 then
    exit; // the root value is complete
  Save(fDepth - 1);
  p := @fStack[fDepth - 1];
  case p^.Phase of
    PH_OBJ_WAITKEY:
      begin
        p^.Phase := PH_OBJ_COLON;
        p^.Cnt := 0;
        if aChild.Phase = PH_KEY then
          p^.Prop := fGrammar.fBases[p^.Base].Keys[aChild.Prop][aChild.Lo];
      end;
    PH_OBJ_WAITVAL:
      begin
        p^.Phase := PH_OBJ_AFTER;
        p^.Cnt := 0;
      end;
    PH_ARR_WAITVAL:
      begin
        p^.Phase := PH_ARR_AFTER;
        p^.Cnt := 0;
      end;
  end;
end;

function TInferJsonMatcher.StartValue(aNode: integer; b: byte): boolean;
var
  c: TInferJsonClass;
  base: integer;
  f: TInferJsonFrame;
  dummy: boolean;
  pb: ^TInferJsonBase;
begin
  // the top frame is PH_VALUE of aNode: b is the first byte of the value
  result := false;
  if not ClassOf(b, c) then
    exit;
  base := fGrammar.fNodes[aNode].Cls[c];
  if base < 0 then
    exit;
  Save(fDepth - 1);
  FillCharFast(f, SizeOf(f), 0);
  f.Node := aNode;
  f.Base := base;
  pb := @fGrammar.fBases[base];
  case pb^.Kind of
    jbObject, jbAnyObject:
      f.Phase := PH_OBJ_FIRST;
    jbArray:
      f.Phase := PH_ARR_FIRST;
    jbString:
      f.Phase := PH_STR;
    jbNumber, jbInteger:
      begin
        f.Phase := PH_NUM;
        if b = ord('-') then
          f.U := NS_MINUS
        else if b = ord('0') then
          f.U := NS_ZERO
        else
        begin
          f.U := NS_INT;
          f.Cnt := 1;
        end;
      end;
    jbLiterals:
      begin
        f.Phase := PH_LIT;
        f.Lo := 0;
        f.Hi := high(pb^.Literals);
        f.Off := 0;
        if not LitStep(f, pb^.Literals, nil, b, dummy) then
          exit;
        fStack[fDepth - 1] := f;
        if dummy then
        begin
          // a literal of one byte: complete
          f := fStack[fDepth - 1];
          Pop;
          ChildDone(f);
        end;
        result := true;
        exit;
      end;
  end;
  fStack[fDepth - 1] := f;
  result := true;
end;

function TInferJsonMatcher.FeedTop(b: byte; out aRefeed: boolean): boolean;
var
  f, child: TInferJsonFrame;
  complete: boolean;
  t: integer;
  bs: ^TInferJsonBase;

  function Ws: boolean;
  begin
    // one more whitespace byte of the gap, at most INFER_JSON_WS_MAX
    result := f.Cnt < INFER_JSON_WS_MAX;
    if result then
      inc(f.Cnt);
  end;

  procedure Store;
  begin
    Save(fDepth - 1);
    fStack[fDepth - 1] := f;
  end;

  function StartKey: boolean;
  begin
    // b = '"' opens a key of the object f at property f.Prop
    result := false;
    if b <> ord('"') then
      exit;
    FillCharFast(child, SizeOf(child), 0);
    if bs^.Kind = jbAnyObject then
    begin
      child.Phase := PH_STR;
      child.Base := -1;
    end
    else
    begin
      if bs^.Keys[f.Prop] = nil then
        exit; // no property left
      child.Phase := PH_KEY;
      child.Base := f.Base;
      child.Prop := f.Prop;
      child.Lo := 0;
      child.Hi := high(bs^.Keys[f.Prop]);
      child.Off := 0;
      if not LitStep(child, nil, bs^.Keys[f.Prop], b, complete) then
        exit;
    end;
    f.Phase := PH_OBJ_WAITKEY;
    Store;
    Push(child);
    result := true;
  end;

  function StartItem: boolean;
  begin
    // b opens an item of the array f
    result := false;
    if bs^.Items < 0 then
      exit;
    f.Phase := PH_ARR_WAITVAL;
    Store;
    FillCharFast(child, SizeOf(child), 0);
    child.Node := bs^.Items;
    child.Phase := PH_VALUE;
    Push(child);
    result := StartValue(bs^.Items, b);
  end;

  function OpenValue: boolean;
  begin
    // after the colon: the value of the property chosen
    f.Phase := PH_OBJ_WAITVAL;
    Store;
    FillCharFast(child, SizeOf(child), 0);
    if bs^.Kind = jbAnyObject then
      child.Node := fGrammar.fAny
    else
      child.Node := bs^.Props[f.Prop].Node;
    child.Phase := PH_VALUE;
    Push(child);
    result := true;
  end;

  function Finish: boolean;
  begin
    // the value of the top frame is complete
    Pop;
    ChildDone(f);
    result := true;
  end;

  function HexVal(c: byte; out v: integer): boolean;
  begin
    result := true;
    case c of
      ord('0')..ord('9'):
        v := c - ord('0');
      ord('a')..ord('f'):
        v := c - ord('a') + 10;
      ord('A')..ord('F'):
        v := c - ord('A') + 10;
    else
      result := false;
    end;
  end;

var
  h: integer;
begin
  aRefeed := false;
  result := false;
  f := fStack[fDepth - 1];
  if f.Base >= 0 then
    bs := @fGrammar.fBases[f.Base]
  else
    bs := nil;
  case f.Phase of
    PH_VALUE:
      if IsWs(b) then
      begin
        result := Ws;
        if result then
          Store;
      end
      else
        result := StartValue(f.Node, b);
    PH_OBJ_FIRST, PH_OBJ_NEXT:
      if IsWs(b) then
      begin
        result := Ws;
        if result then
          Store;
      end
      else if (b = ord('}')) and (f.Phase = PH_OBJ_FIRST) and
              ((bs^.Kind = jbAnyObject) or bs^.CanClose[f.Prop]) then
        result := Finish
      else
      begin
        f.Cnt := 0;
        result := StartKey;
      end;
    PH_OBJ_COLON:
      if IsWs(b) then
      begin
        result := Ws;
        if result then
          Store;
      end
      else if b = ord(':') then
        result := OpenValue;
    PH_OBJ_AFTER:
      if IsWs(b) then
      begin
        result := Ws;
        if result then
          Store;
      end
      else
      begin
        if bs^.Kind = jbObject then
          t := f.Prop + 1 // the property after the one written
        else
          t := 0;
        if b = ord('}') then
        begin
          if (bs^.Kind = jbAnyObject) or bs^.CanClose[t] then
            result := Finish;
        end
        else if b = ord(',') then
          if (bs^.Kind = jbAnyObject) or (t < length(bs^.Props)) then
          begin
            f.Prop := t;
            f.Phase := PH_OBJ_NEXT;
            f.Cnt := 0;
            Store;
            result := true;
          end;
      end;
    PH_ARR_FIRST, PH_ARR_NEXT:
      if IsWs(b) then
      begin
        result := Ws;
        if result then
          Store;
      end
      else if (b = ord(']')) and (f.Phase = PH_ARR_FIRST) then
        result := Finish
      else
      begin
        f.Cnt := 0;
        result := StartItem;
      end;
    PH_ARR_AFTER:
      if IsWs(b) then
      begin
        result := Ws;
        if result then
          Store;
      end
      else if b = ord(']') then
        result := Finish
      else if b = ord(',') then
      begin
        f.Phase := PH_ARR_NEXT;
        f.Cnt := 0;
        Store;
        result := true;
      end;
    PH_STR:
      if f.U > 0 then
      begin
        // a continuation byte, the second one within Lo2..Hi2
        if (b < f.Lo2) or (b > f.Hi2) then
          exit;
        dec(f.U);
        f.Lo2 := $80;
        f.Hi2 := $bf;
        Store;
        result := true;
      end
      else
        case b of
          ord('"'):
            result := Finish;
          ord('\'):
            begin
              f.Phase := PH_STR_ESC;
              Store;
              result := true;
            end;
          0..31:
            exit; // a control character must be escaped
          32..33, 35..91, 93..127: // but " and \
            result := true; // the state does not change
          $c2..$df:
            begin
              f.U := 1;
              f.Lo2 := $80;
              f.Hi2 := $bf;
              Store;
              result := true;
            end;
          $e0..$ef:
            begin
              // no overlong form (E0 A0..), no surrogate (ED ..9F)
              f.U := 2;
              f.Lo2 := $80;
              f.Hi2 := $bf;
              if b = $e0 then
                f.Lo2 := $a0
              else if b = $ed then
                f.Hi2 := $9f;
              Store;
              result := true;
            end;
          $f0..$f4:
            begin
              // no overlong form (F0 90..), nothing beyond U+10FFFF (F4 ..8F)
              f.U := 3;
              f.Lo2 := $80;
              f.Hi2 := $bf;
              if b = $f0 then
                f.Lo2 := $90
              else if b = $f4 then
                f.Hi2 := $8f;
              Store;
              result := true;
            end;
        end;
    PH_STR_ESC:
      case b of
        ord('"'), ord('\'), ord('/'), ord('b'), ord('f'), ord('n'), ord('r'), ord('t'):
          begin
            f.Phase := PH_STR;
            Store;
            result := true;
          end;
        ord('u'):
          begin
            f.Phase := PH_STR_HEX;
            f.Cnt := 0;
            f.Off := 0;
            f.U := 0;
            Store;
            result := true;
          end;
      end;
    PH_STR_HEX, PH_STR_LOWHEX:
      if HexVal(b, h) then
      begin
        // in the frame: Cnt digits read, the value in Off (U is the UTF-8
        // count of PH_STR and must be 0 when back there)
        f.Off := f.Off * 16 + h;
        inc(f.Cnt);
        // no prefix without a valid end: the escape after a high surrogate
        // only DC00..DFFF, and DC00..DFFF never alone
        if f.Phase = PH_STR_LOWHEX then
        begin
          if ((f.Cnt = 1) and (f.Off <> $d)) or
             ((f.Cnt = 2) and (f.Off < $dc)) then
            exit;
        end
        else if (f.Cnt = 2) and (f.Off >= $dc) and (f.Off <= $df) then
          exit;
        if f.Cnt = 4 then
        begin
          if f.Phase = PH_STR_LOWHEX then
          begin
            if (f.Off < $dc00) or (f.Off > $dfff) then
              exit; // a high surrogate must be followed by a low one
            f.Phase := PH_STR;
          end
          else if (f.Off >= $d800) and (f.Off <= $dbff) then
            f.Phase := PH_STR_LOW1
          else if (f.Off >= $dc00) and (f.Off <= $dfff) then
            exit // a low surrogate alone
          else
            f.Phase := PH_STR;
          f.Off := 0;
          f.Cnt := 0;
          f.U := 0;
        end;
        Store;
        result := true;
      end;
    PH_STR_LOW1:
      if b = ord('\') then
      begin
        f.Phase := PH_STR_LOW2;
        Store;
        result := true;
      end;
    PH_STR_LOW2:
      if b = ord('u') then
      begin
        f.Phase := PH_STR_LOWHEX;
        f.Cnt := 0;
        f.Off := 0;
        Store;
        result := true;
      end;
    PH_LIT:
      if LitStep(f, bs^.Literals, nil, b, complete) then
      begin
        Store;
        if complete then
          Finish;
        result := true;
      end
      else if LitComplete(f, bs^.Literals, nil) then
      begin
        // a literal that ended here (a shorter one beside a longer one):
        // the byte belongs to the parent
        Finish;
        aRefeed := true;
        result := true;
      end;
    PH_KEY:
      if LitStep(f, nil, bs^.Keys[f.Prop], b, complete) then
      begin
        Store;
        if complete then
          Finish;
        result := true;
      end;
    PH_NUM:
      begin
        result := true;
        case f.U of
          NS_MINUS:
            if b = ord('0') then
              f.U := NS_ZERO
            else if (b >= ord('1')) and (b <= ord('9')) then
            begin
              f.U := NS_INT;
              f.Cnt := 1;
            end
            else
              result := false;
          NS_ZERO, NS_INT:
            if (b >= ord('0')) and (b <= ord('9')) and (f.U = NS_INT) and
               (f.Cnt < INFER_JSON_DIGITS_MAX) then
              inc(f.Cnt)
            else if (b = ord('.')) and (bs^.Kind = jbNumber) then
              f.U := NS_DOT
            else if ((b = ord('e')) or (b = ord('E'))) and (bs^.Kind = jbNumber) then
              f.U := NS_E
            else if (b >= ord('0')) and (b <= ord('9')) then
              result := false // 01, or too many digits
            else
            begin
              Finish;
              aRefeed := true;
              exit;
            end;
          NS_DOT:
            if (b >= ord('0')) and (b <= ord('9')) then
            begin
              f.U := NS_FRAC;
              f.Cnt := 1;
            end
            else
              result := false;
          NS_FRAC:
            if (b >= ord('0')) and (b <= ord('9')) then
              if f.Cnt < INFER_JSON_DIGITS_MAX then
                inc(f.Cnt)
              else
                result := false
            else if (b = ord('e')) or (b = ord('E')) then
              f.U := NS_E
            else
            begin
              Finish;
              aRefeed := true;
              exit;
            end;
          NS_E:
            if (b = ord('+')) or (b = ord('-')) then
              f.U := NS_ESIGN
            else if (b >= ord('0')) and (b <= ord('9')) then
            begin
              f.U := NS_EXP;
              f.Cnt := 1;
            end
            else
              result := false;
          NS_ESIGN:
            if (b >= ord('0')) and (b <= ord('9')) then
            begin
              f.U := NS_EXP;
              f.Cnt := 1;
            end
            else
              result := false;
          NS_EXP:
            if (b >= ord('0')) and (b <= ord('9')) then
              if f.Cnt < INFER_JSON_DIGITS_MAX then
                inc(f.Cnt)
              else
                result := false
            else
            begin
              Finish;
              aRefeed := true;
              exit;
            end;
        else
          result := false;
        end;
        if result then
          Store;
      end;
  end;
end;

function TInferJsonMatcher.Feed(b: byte): boolean;
var
  refeed: boolean;
  m: integer;
begin
  result := false;
  m := fLogLen;
  repeat
    if fDepth = 0 then
    begin
      result := false; // the value is complete: nothing may follow
      break;
    end;
    result := FeedTop(b, refeed);
  until not (result and refeed);
  if not result then
    Rollback(m); // a refused byte leaves the state as it was
end;

function TInferJsonMatcher.FeedBytes(p: PByteArray; aLen: PtrInt): boolean;
var
  i: PtrInt;
begin
  for i := 0 to aLen - 1 do
    if not Feed(p^[i]) then
    begin
      result := false;
      exit;
    end;
  result := true;
end;

function TInferJsonMatcher.Accepting: boolean;
var
  f: PInferJsonFrame;
begin
  // the root value complete, or a root number or literal that may end here
  result := fDepth = 0;
  if result or (fDepth <> 1) then
    exit;
  f := @fStack[0];
  case f^.Phase of
    PH_NUM:
      result := f^.U in [NS_ZERO, NS_INT, NS_FRAC, NS_EXP];
    PH_LIT:
      result := LitComplete(f^, fGrammar.fBases[f^.Base].Literals, nil);
  end;
end;


{ ************ TInferJsonTokens }

function StringSafe(const aBytes: RawByteString): boolean;
var
  i, n, need: PtrInt;
  b: byte;
begin
  // complete UTF-8 characters (as PH_STR checks them), no ", \ or control
  result := false;
  need := 0;
  i := 1;
  n := length(aBytes);
  if n = 0 then
    exit;
  while i <= n do
  begin
    b := ord(aBytes[i]);
    inc(i);
    case b of
      0..31, ord('"'), ord('\'):
        exit;
      32..33, 35..91, 93..127:
        continue;
      $c2..$df:
        need := 1;
      $e0..$ef:
        begin
          need := 2;
          if i > n then
            exit;
          if ((b = $e0) and (ord(aBytes[i]) < $a0)) or
             ((b = $ed) and (ord(aBytes[i]) > $9f)) then
            exit;
        end;
      $f0..$f4:
        begin
          need := 3;
          if i > n then
            exit;
          if ((b = $f0) and (ord(aBytes[i]) < $90)) or
             ((b = $f4) and (ord(aBytes[i]) > $8f)) then
            exit;
        end;
    else
      exit;
    end;
    while need > 0 do
    begin
      if (i > n) or (ord(aBytes[i]) and $c0 <> $80) then
        exit;
      inc(i);
      dec(need);
    end;
  end;
  result := true;
end;

constructor TInferJsonTokens.Create(aTokenizer: TInferTokenizer; aCount: integer);
var
  i: PtrInt;
  added: TIntegerDynArray;
begin
  inherited Create;
  if aCount > aTokenizer.VocabSize then
    aCount := aTokenizer.VocabSize;
  fCount := aCount;
  SetLength(fBytes, aCount);
  SetLength(fFlags, aCount);
  for i := 0 to aCount - 1 do
  begin
    fBytes[i] := aTokenizer.TokenBytes(i);
    if fBytes[i] = '' then
      include(fFlags[i], jtfEmpty)
    else if StringSafe(fBytes[i]) then
      include(fFlags[i], jtfStringSafe);
  end;
  added := aTokenizer.AddedIds;
  for i := 0 to high(added) do
    if (added[i] >= 0) and (added[i] < aCount) then
    begin
      include(fFlags[added[i]], jtfAdded);
      exclude(fFlags[added[i]], jtfStringSafe);
    end;
end;

function TInferJsonTokens.Bytes(aId: integer): RawByteString;
begin
  result := fBytes[aId];
end;

function TInferJsonTokens.Flags(aId: integer): TInferJsonTokenFlags;
begin
  result := fFlags[aId];
end;

function TInferJsonTokens.Accepts(aMatcher: TInferJsonMatcher; aId: integer): boolean;
var
  m: integer;
begin
  if fFlags[aId] * [jtfEmpty, jtfAdded] <> [] then
  begin
    result := false;
    exit;
  end;
  if (jtfStringSafe in fFlags[aId]) and aMatcher.InFreeString then
  begin
    result := true;
    exit;
  end;
  m := aMatcher.Mark;
  result := aMatcher.FeedBytes(pointer(fBytes[aId]), length(fBytes[aId]));
  aMatcher.Rollback(m);
end;


end.
