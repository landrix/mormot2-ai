/// LandrixAI LLM Client - structured (typed) output
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - constrains a completion to a record's JSON-Schema and loads the answer back
//   into that record, reusing the very RTTI schema generator the MCP tools use
//   (mormot.ai.mcp) - the same machine describes a tool's input and a model's output
// - clean-room from the OpenAI Structured Outputs spec
unit mormot.ai.llm.structured;

{
  *****************************************************************************

    - RecordJsonSchema: a record type -> JSON-Schema (via TMcpSchemaGenerator)
    - OpenAIJsonSchemaFormat / OpenAIJsonObjectFormat: response_format builders
    - ChatStructured: run a completion bound to a record schema and parse the
      JSON answer into that record with RecordLoadJson

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  mormot.core.base,
  mormot.core.text, // VariantToUtf8 for the required-field check
  mormot.core.rtti,
  mormot.core.variants,
  mormot.ai.llm.types,
  mormot.ai.llm,
  mormot.ai.mcp;

const
  /// a response_format value asking the provider for any valid JSON object
  // - the broadest-compatible mode (OpenAI and Ollama); pair it with a prompt
  //   that describes the fields, then parse with RecordLoadJson
  LLM_JSON_OBJECT_FORMAT = '{"type":"json_object"}';

/// the JSON-Schema (as raw JSON) of a record type, via the shared RTTI generator
// - the record's RTTI must be available (e.g. Rtti.RegisterFromText for a packed
//   record of simple fields), exactly as for an MCP tool parameter record
// - aOptional names the fields a caller may leave out; everything else is
//   published as required, exactly as for an MCP tool parameter record
function RecordJsonSchema(aTypeInfo: PRttiInfo;
  const aOptional: TRawUtf8DynArray = nil): RawUtf8;

/// build an OpenAI response_format value for a named json_schema
// - aStrict=false (default) is the broadly-compatible mode: the schema guides the
//   model but is not strictly enforced; accepted by OpenAI and Ollama as-is
// - aStrict=true is OpenAI's strict mode: it requires additionalProperties:false
//   and all properties in "required", so it injects additionalProperties:false on
//   the top-level schema - only safe for a record with no nested record: the
//   generated schema describes those too, but does not close them
// - the schema text goes into the value as written (only that one member set);
//   raises ELlmClient when it is not one strict JSON value (LlmJsonIsOneValue;
//   '' stands for null), or in strict mode gives additionalProperties twice
function OpenAIJsonSchemaFormat(const aName, aSchemaJson: RawUtf8;
  aStrict: boolean = false): RawUtf8;

/// run a chat completion constrained to a record's schema and parse the result
// - generates the schema from aTypeInfo, sets aRequest.ResponseFormat to a
//   json_schema, calls ChatComplete and loads the JSON answer into aResult
// - aResult/aTypeInfo follow the RecordLoadJson convention: pass TypeInfo(TMyRec)
//   and a matching record variable; the record's RTTI must be registered (e.g.
//   Rtti.RegisterFromText) or the schema is empty
// - aResult is always CLEARED first, and left cleared when this returns
//   false: a caller that forgets to check the result gets zeros rather than
//   a half-filled record or the previous extraction
// - returns false unless the answer is a JSON object carrying every field the
//   generated schema declares required (see aOptional): '{}' and a wrapper
//   object both parse without error and would otherwise pass for a successful
//   extraction - the fields of a nested record are published as required too,
//   but not demanded back
// - aStrict defaults to false for cross-provider compatibility; pass true only
//   for a record with no nested record talking to an OpenAI strict endpoint
// - aOptional names the fields the model may omit. RTTI carries no notion of
//   an optional field, so without it EVERY field is published as required AND
//   demanded back - which would make a record with a genuinely optional field
//   (a middle name, an address line 2) unusable: every otherwise-correct
//   extraction would be discarded. Same escape hatch MCP tools get from
//   TMcpToolBase.MarkOptional, and the published schema follows it, so the
//   contract we advertise and the one we enforce stay the same
function ChatStructured(const aClient: ILlmClient; var aRequest: TLlmChatRequest;
  aTypeInfo: PRttiInfo; var aResult; const aSchemaName: RawUtf8 = 'result';
  aStrict: boolean = false;
  const aOptional: TRawUtf8DynArray = nil): boolean;


implementation

uses
  mormot.core.unicode,
  mormot.core.json;

function RecordJsonSchema(aTypeInfo: PRttiInfo;
  const aOptional: TRawUtf8DynArray): RawUtf8;
begin
  result :=
    _Safe(TMcpSchemaGenerator.GenerateSchema(aTypeInfo, aOptional))^.ToJson;
end;

function OpenAIJsonSchemaFormat(const aName, aSchemaJson: RawUtf8;
  aStrict: boolean): RawUtf8;
const
  STRICT_TEXT: array[boolean] of RawUtf8 = ('false', 'true');
var
  schema: RawUtf8;
  p, v, ve: PUtf8Char;
begin
  // the schema goes into the format as written: a number read into a double
  // may change (1.00000000000000001 is 1 as a double) - the native engine
  // reads the caller's text (the remote request still writes it again, see
  // TLlmClient); it must be one strict JSON value, checked before anything
  // is trimmed, so it cannot end the format's object early
  if aSchemaJson = '' then
    schema := 'null'
  else if LlmJsonIsOneValue(aSchemaJson) then
    schema := TrimU(aSchemaJson) // only JSON whitespace around the value
  else
    ELlmClient.RaiseUtf8('OpenAIJsonSchemaFormat: the schema of % is no ' +
      'single strict JSON value', [aName]);
  // OpenAI strict mode additionally requires additionalProperties:false; the
  // RTTI schema generator does not emit it, so set it on the top-level object
  // - replaced where the schema gives it, added as the first member
  // otherwise; any other text is left as it is; given twice, it is refused
  if aStrict then
    case LlmJsonMember(pointer(schema), 'additionalProperties', v, ve) of
      0:
        begin
          p := GotoNextNotSpace(pointer(schema)); // the '{'
          if GotoNextNotSpace(p + 1)^ = '}' then
            insert('"additionalProperties":false', schema,
              p - PUtf8Char(pointer(schema)) + 2)
          else
            insert('"additionalProperties":false,', schema,
              p - PUtf8Char(pointer(schema)) + 2);
        end;
      -1:
        ; // no object: sent as it is, the provider tells
      1:
      begin
        while ve[-1] in [#9, #10, #13, ' '] do
          dec(ve); // the whitespace after the value stays
        schema := copy(schema, 1, v - PUtf8Char(pointer(schema))) + 'false' +
          copy(schema, ve - PUtf8Char(pointer(schema)) + 1, MaxInt);
      end;
    else
      ELlmClient.RaiseUtf8('OpenAIJsonSchemaFormat: the schema of % gives ' +
        'additionalProperties twice', [aName]);
    end;
  result := '{"type":"json_schema","json_schema":{"name":' +
    QuotedStrJson(aName) + ',"strict":' + STRICT_TEXT[aStrict] +
    ',"schema":' + schema + '}}';
end;

function ChatStructured(const aClient: ILlmClient; var aRequest: TLlmChatRequest;
  aTypeInfo: PRttiInfo; var aResult; const aSchemaName: RawUtf8;
  aStrict: boolean; const aOptional: TRawUtf8DynArray): boolean;
var
  resp: TLlmChatResponse;
  schemaJson, field: RawUtf8;
  av, schemaV: variant;
  answer, required: PDocVariantData;
  i: PtrInt;
begin
  schemaJson := RecordJsonSchema(aTypeInfo, aOptional);
  aRequest.ResponseFormat :=
    OpenAIJsonSchemaFormat(aSchemaName, schemaJson, aStrict);
  resp := aClient.ChatComplete(aRequest);
  // Clear first. RecordLoadJson leaves fields it did not parse untouched
  // (jpoClearValues is in neither default option set), so a partial answer
  // used to blend into whatever the caller's variable happened to hold - and
  // for a caller that ignores the result, into the PREVIOUS extraction.
  RecordZero(@aResult, aTypeInfo);
  result := false;
  av := _JsonFastFloat(resp.Content);
  answer := _Safe(av);
  if not answer^.IsObject then
    exit; // prose, an empty answer, or a JSON array: not an extraction
  // Every field the schema declared required has to actually be there. '{}'
  // parses happily and a wrapper object like {"result":{...}} loses its
  // payload to jpoIgnoreUnknownProperty - both used to be reported as a
  // successful extraction with a record full of zeros. We publish the
  // contract in the request; enforcing it on the way back is the other half.
  // The parsed schema lives in a local: `required` points into it, and a
  // pointer into a function result's temporary would outlive that value.
  schemaV := _JsonFastFloat(schemaJson);
  required := _Safe(schemaV)^.A['required'];
  for i := 0 to required^.Count - 1 do
  begin
    VariantToUtf8(required^.Values[i], field);
    if answer^.GetValueIndex(field) < 0 then
      exit;
  end;
  result := RecordLoadJson(aResult, resp.Content, aTypeInfo);
  if not result then
    // a type mismatch the presence check cannot catch: leave nothing behind
    RecordZero(@aResult, aTypeInfo);
end;

end.
