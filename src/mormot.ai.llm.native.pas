/// LandrixAI LLM Client - local ILlmClient on the native inference engine
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - runs a decoder model (src/infer, docs/native-inference.md phase 2) behind
//   the same ILlmClient contract as the HTTP providers: the agent loop, the MCP
//   tool bridge and RAG work unchanged against a model on this machine
// - a decoder family registers its model, tokenizer, chat template and output
//   parser classes (RegisterNativeFamily); the client picks them by the
//   model_type of config.json or the architecture of a GGUF file - Qwen3,
//   Qwen2.5, gpt-oss, Gemma 4 and Qwen3.5 are registered here; a family
//   registered twice for one model class is told apart by the chat template
//   the files carry (TChatTemplate.Recognizes): Qwen3.8 is the model class of
//   Qwen3.5 with its own template and parser
// - the prompt is the model's chat template (TChatTemplate); the answer is
//   parsed token by token (TNativeOutputParser) - for Qwen3 a leading <think>
//   block becomes reasoning (returned like vLLM does, as reasoning_content in
//   Raw, never in Content), every <tool_call> block a TLlmToolCall, the rest
//   the content; for gpt-oss the Harmony messages (THarmonyOutputParser):
//   the analysis channel becomes reasoning, a message to functions.NAME a tool
//   call, the final channel the content; for Gemma 4 the thought channel
//   becomes reasoning, every <|tool_call> block a tool call
//   (TGemma4OutputParser); for Qwen3.5 the <think> block reasoning, every
//   <tool_call><function=...> block a tool call (TQwen35OutputParser), for
//   Qwen3.8 as well, the reasoning also ended by a <tool_call>
//   (TQwen38OutputParser)
// - ChatComplete and ChatStream share one decoding path, so a streamed answer
//   is the complete answer cut into pieces - nothing else
// - only the ids the tokenizer knows are drawn: a padded embedding (gpt-oss
//   has 201088 rows for 200019 tokens, Qwen3 151936 for 151669) never yields
//   an id without text
// - sampling (mormot.ai.infer.sampler): the defaults of the model's
//   generation_config.json, as vLLM takes them; a request overrides them with
//   Temperature (0 = greedy) and Extra top_p, top_k, min_p and seed - the wire
//   names of OpenAI and vLLM
// - a JSON ResponseFormat (json_object, json_schema) binds the answer:
//   TNativeConstrainedStep masks every token the schema (a subset of JSON
//   Schema, mormot.ai.infer.grammar) or the strict parser refuses, so the
//   content is a JSON value of the schema once the answer stops; refused
//   rather than silently dropped: images (text model), a schema outside the
//   subset, a JSON format beside Tools
unit mormot.ai.llm.native;

{
  *****************************************************************************

    - TNativeOutputParser: generated token ids to content, reasoning, tool calls
    - TQwen3OutputParser: the parser of Qwen3
    - TQwen2OutputParser: the parser of Qwen2.5 (no reasoning)
    - THarmonyOutputParser: the parser of gpt-oss (Harmony)
    - TGemma4OutputParser: the parser of Gemma 4
    - TQwen35OutputParser: the parser of Qwen3.5
    - TQwen38OutputParser: the parser of Qwen3.8
    - NativeChatPrompt: a TLlmChatRequest as prompt ids
    - RegisterNativeFamily: the classes of a decoder family
    - TNativeLlmClient: ILlmClient over a model folder or a GGUF file

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.data,
  mormot.core.variants,
  mormot.core.json,
  mormot.core.search,
  mormot.ai.llm.types,
  mormot.ai.llm.sse,
  mormot.ai.llm,
  mormot.ai.infer.tensor,
  mormot.ai.infer.unicode,
  mormot.ai.infer.tokenizer,
  mormot.ai.infer.tokenizer.bpe,
  mormot.ai.infer.tokenizer.spbpe,
  mormot.ai.infer.chat,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.cpu,
  mormot.ai.infer.decoder,
  mormot.ai.infer.model.qwen3,
  mormot.ai.infer.model.gptoss,
  mormot.ai.infer.model.gemma4,
  mormot.ai.infer.model.qwen35,
  mormot.ai.infer.sampler,
  mormot.ai.infer.grammar;

const
  /// the answer cap when a request leaves MaxTokens at 0
  // - the reasoning of a thinking model counts: a cap that cuts the think
  // block leaves an empty Content with finish reason length
  NATIVE_LLM_DEFAULT_MAX_TOKENS = 4096;

type
  /// the bytes of one kind of output text on their way to UTF-8 deltas
  // - a token may end inside a multi-byte character: those bytes wait for the
  // next token; newlines at the very start are dropped, newlines at the end
  // wait until text follows or Flush decides - the chat template strips them
  // around <think> blocks and writes its own before a tool call, but renders
  // the content of a plain answer verbatim
  // - invalid UTF-8 becomes U+FFFD, one per invalid byte
  TNativeTextChannel = object
  public
    /// bytes not given out yet: a cut character, or trailing newlines
    Pending: RawUtf8;
    /// true once some text was given out
    Started: boolean;
    /// everything given out so far
    Text: RawUtf8;
    /// append aBytes; returns the text that can be given out now
    function Add(const aBytes: RawUtf8): RawUtf8;
    /// the end of the text (or of a piece of it): returns what is left, a cut
    // character as U+FFFD (dropped when aDropCut), trailing newlines dropped
    // when aDropNewlines
    function Flush(aDropNewlines: boolean; aDropCut: boolean = false): RawUtf8;
  end;

  /// what a token does to the answer in the strict mode of a parser (an answer
  // bound to a JSON schema, TNativeConstrainedStep)
  TNativeTokenUse = (
    /// never chosen here
    ntuForbidden,
    /// no effect on the content: reasoning, a header, a change of state
    ntuFree,
    /// its bytes (TokenBytes) are appended to the content, nothing else
    ntuContent,
    /// it ends the answer
    ntuStop,
    /// a text token whose bytes the parser checks (TextAllowed): free or
    // forbidden
    ntuCheck);

  /// turns the token ids a model generates into a TLlmChatResponse
  // - Push one id after the other, then Finish; with aOnDelta assigned every
  // piece is also given out as a TLlmStreamDelta as soon as it is known
  // - a family overrides Token (and FlushOpen) for the grammar of its answers:
  // which ids stop, open reasoning or a tool call; the response is assembled
  // here - content, reasoning (Reasoning and ReasoningDelta, and as vLLM
  // returns it: reasoning_content in Raw), tool calls, finish reason and usage
  TNativeOutputParser = class
  protected
    fTokenizer: TInferTokenizer;
    fOnDelta: TLlmStreamDeltaEvent;
    fContent, fReasoning: TNativeTextChannel;
    fCalls: TLlmToolCallDynArray;
    fCount: integer;
    fRoleSent, fFinished: boolean;
    fResponse: TLlmChatResponse;
    fTools: TLlmToolDynArray;
    fStrict, fJsonStarted: boolean;
    procedure Send(var aDelta: TLlmStreamDelta);
    procedure SendContent(const aText: RawUtf8);
    /// text that becomes content only outside the strict mode: a block that
    // is no tool call, a channel line that is no thought channel, text between
    // messages - in the strict mode only the content tokens write content
    procedure FallbackContent(const aBytes: RawUtf8);
    procedure SendReasoning(const aText: RawUtf8);
    /// a tool call parsed from the answer: the content before it ends (its
    // trailing newlines dropped), then the call gets an id and goes out
    procedure AddToolCall(const aName, aArguments: RawUtf8);
    /// the bytes of a token as RawUtf8 - copied, so no code page is involved
    function Bytes(aId: integer): RawUtf8;
    /// one generated id (inside the tokenizer, counted): true for a stop
    // token, which adds no text
    function Token(aId: integer): boolean; virtual; abstract;
    /// the answer ends: give out what is still open (a cut reasoning or tool
    // call) - nothing by default
    procedure FlushOpen; virtual;
  public
    /// aTokenizer (not owned); a family looks up its control tokens here and
    // raises EInferError when one is missing
    constructor Create(aTokenizer: TInferTokenizer;
      const aOnDelta: TLlmStreamDeltaEvent = nil); virtual;
    /// the prompt the answer follows, before the first Push (NativeDecode
    // calls it) - nothing by default; a family whose prompt may end inside a
    // block (Gemma 4: an open thought channel) starts there
    procedure Prompt(const aIds: TIntegerDynArray); virtual;
    /// one generated id; returns true for a stop token, which adds no text
    // - raises ELlmClient for an id outside the tokenizer, or after Finish
    function Push(aId: integer): boolean;
    /// the answer is complete: aLength = true when it was cut by the token cap
    // or the context, false when it stopped on a stop token
    // - gives out the final delta (finish reason and usage), then the Done one
    procedure Finish(aLength: boolean; aPromptTokens: integer);
    /// the answer, after Finish
    property Response: TLlmChatResponse
      read fResponse;
    /// the tools of the request, set before the first Push (the client does
    // it) - a family whose calls carry their values as text (Qwen3.5) reads
    // their types from the schemas
    property Tools: TLlmToolDynArray
      read fTools write fTools;
    /// the reasoning text (also Response.Reasoning, and in Response.Raw as
    // reasoning_content)
    property Reasoning: RawUtf8
      read fReasoning.Text;
    /// the ids pushed so far, stop token included
    property Count: integer
      read fCount;
    /// the tokenizer of the ids
    property Tokenizer: TInferTokenizer
      read fTokenizer;
    /// true when the family has a strict mode (TextUse, ControlUse)
    class function SupportsStrict: boolean; virtual;
    /// strict mode: the use of a text token (any id but an added one) in the
    // state now - ntuForbidden by default
    function TextUse: TNativeTokenUse; virtual;
    /// strict mode, TextUse = ntuCheck: true when a text token of aBytes may
    // come now (it is then free)
    function TextAllowed(const aBytes: RawByteString): boolean; virtual;
    /// strict mode: the use of the added (control) token aId in the state now
    // - ntuForbidden by default; a stop is only taken when the JSON is
    // complete (TNativeConstrainedStep), whatever the state
    function ControlUse(aId: integer): TNativeTokenUse; virtual;
    /// strict mode: the control ids the family reads (nil by default) - the
    // tokenizer must mark each one as added, or its bytes would pass as text
    // (TNativeConstrainedStep checks)
    function ControlIds: TIntegerDynArray; virtual;
    /// the answer is bound to a JSON schema (set before Prompt): the content
    // comes from content tokens only (FallbackContent writes nothing), a cut
    // character at the end is dropped
    property Strict: boolean
      read fStrict write fStrict;
    /// strict mode: true once the content holds a byte of the JSON value (the
    // step sets it before each choice) - no reasoning opens after it
    property JsonStarted: boolean
      read fJsonStarted write fJsonStarted;
  end;

  /// an output parser class, as a decoder family registers it
  TNativeOutputParserClass = class of TNativeOutputParser;

  /// where the parser is inside the generated answer
  TQwen3ParserState = (
    qpsStart,
    qpsReasoning,
    qpsContent,
    qpsToolCall);

  /// turns the token ids a Qwen3 model generates into a TLlmChatResponse
  // - Push one id after the other, then Finish; with aOnDelta assigned every
  // piece is also given out as a TLlmStreamDelta as soon as it is known
  // - <think> as the first token opens the reasoning, </think> closes it; a
  // <tool_call> ... </tool_call> block whose JSON is {"name": string,
  // "arguments": object} and nothing else becomes a tool call, its arguments
  // written like Python json.dumps (as the chat template renders them back),
  // only a float json.dumps would round kept as the model wrote it;
  // any other block stays in the content as text, like vLLM's hermes parser
  // - control tokens anywhere else are text: their content goes out verbatim
  // - newlines: dropped at the start of reasoning and content, at the end of
  // the reasoning and before a tool call (the template writes them itself);
  // kept at the end of a plain answer, which the template renders verbatim
  TQwen3OutputParser = class(TNativeOutputParser)
  protected
    fStop, fEndOfText, fThink, fThinkEnd, fToolCall, fToolCallEnd: integer;
    fState: TQwen3ParserState;
    fToolBody: RawUtf8;
    /// the block between <tool_call> and </tool_call> is complete
    procedure EndToolCall; virtual;
    /// stop on <|im_end|> or <|endoftext|>
    function Token(aId: integer): boolean; override;
    procedure FlushOpen; override;
    /// true: the model may open its answer with <think> (Qwen3)
    class function Thinks: boolean; virtual;
  public
    /// aTokenizer (not owned) must know <|im_end|>, <tool_call> and
    // </tool_call>, and <think> and </think> when Thinks - raises EInferError
    // otherwise
    constructor Create(aTokenizer: TInferTokenizer;
      const aOnDelta: TLlmStreamDeltaEvent = nil); override;
    /// strict mode: text is content at the start and in the content, free
    // in the reasoning; <think> free at the start, </think> in the
    // reasoning, <|im_end|> and <|endoftext|> stop - no tool call
    class function SupportsStrict: boolean; override;
    function TextUse: TNativeTokenUse; override;
    function ControlUse(aId: integer): TNativeTokenUse; override;
    function ControlIds: TIntegerDynArray; override;
  end;

  /// the output parser of Qwen3.5: that of Qwen3 with its own calls - a
  // <tool_call> block holds <function=NAME> with one <parameter=KEY> block per
  // argument, its value as text (ParseQwen35ToolCall, typed by the schemas of
  // the request's Tools)
  // - the prompt opens the <think> block itself: an answer after a prompt that
  // ends in an open one (thinking on) starts in the reasoning, after a closed
  // one (thinking off) in the content (Prompt)
  TQwen35OutputParser = class(TQwen3OutputParser)
  protected
    procedure EndToolCall; override;
  public
    /// start in the reasoning when the last <think> or </think> of the last
    // turn of aIds is an open <think>
    procedure Prompt(const aIds: TIntegerDynArray); override;
  end;

  /// the output parser of Qwen3.8: that of Qwen3.5, as the response_template
  // of its tokenizer_config.json reads an answer - a <tool_call> also ends
  // the reasoning (a model that skips </think>), and one also ends the
  // call before it (a model that skips </tool_call>: that block is parsed
  // as it stands); a value may end without </parameter> (before the next
  // <parameter= or </function>, ParseQwen35ToolCall with aOpenEnd)
  TQwen38OutputParser = class(TQwen35OutputParser)
  protected
    function Token(aId: integer): boolean; override;
    /// ParseQwen35ToolCall with aOpenEnd: a value may end without </parameter>
    procedure EndToolCall; override;
  end;

  /// the output parser of Qwen2.5: that of Qwen3 without reasoning - the same
  // <tool_call> blocks, no <think> (the tokenizer has none)
  TQwen2OutputParser = class(TQwen3OutputParser)
  protected
    class function Thinks: boolean; override;
  end;

  /// where the Harmony parser is inside the generated answer
  THarmonyParserState = (
    hpsHeader,
    hpsBody,
    hpsBetween);

  /// what the body of a Harmony message becomes
  THarmonyTarget = (
    htContent,
    htReasoning,
    htToolCall);

  /// turns the token ids gpt-oss generates into a TLlmChatResponse
  // - the prompt ends with <|start|>assistant: the answer is a sequence of
  // messages, each a header up to <|message|> (<|channel|> and the channel,
  // optionally to= a recipient and a content type, <|constrain|> included,
  // before or after the channel), then its body up to <|end|> (another message
  // follows after <|start|>), <|call|> or <|return|> - both stop, as does
  // <|endoftext|>
  // - the analysis channel becomes reasoning (reasoning_content in Raw), the
  // final and the commentary channel without a recipient the content; a
  // message to functions.NAME a tool call when its body is a JSON object
  // (written like Python json.dumps, as the template renders the arguments
  // back; only a float json.dumps would round kept as the model wrote it),
  // else its body stays in the content as text; a message to another
  // recipient (a built-in tool of OpenAI, none is offered) goes to the
  // reasoning
  // - text is verbatim, but for the newlines at the very start of the content
  // and of the reasoning (TNativeTextChannel); control tokens inside a body are
  // text, their content verbatim; text between messages is content
  THarmonyOutputParser = class(TNativeOutputParser)
  protected
    fStart, fChannel, fMessage, fEnd, fCall, fReturn, fConstrain,
    fEndOfText: integer;
    fState: THarmonyParserState;
    fTarget: THarmonyTarget;
    fHeader, fBody, fRecipient: RawUtf8;
    /// strict mode: the header follows a <|start|> the model wrote (then it
    // begins with "assistant"), it holds the <|channel|> token
    fGenStart, fHeaderChannel: boolean;
    /// the header is complete: where its body goes
    procedure EndHeader;
    /// the body is complete: a tool call is parsed
    procedure EndBody;
    function Token(aId: integer): boolean; override;
    procedure FlushOpen; override;
  public
    /// aTokenizer (not owned) must know the Harmony control tokens - raises
    // EInferError otherwise
    constructor Create(aTokenizer: TInferTokenizer;
      const aOnDelta: TLlmStreamDeltaEvent = nil); override;
    /// the channel and the recipient of a Harmony header (the text of its
    // tokens, control tokens as their content): the word after <|channel|>,
    // the word after "to=" - '' when absent
    class procedure ParseHeader(const aHeader: RawUtf8;
      out aChannel, aRecipient: RawUtf8);
    /// strict mode: a header is ["assistant" after a <|start|> the model
    // wrote] <|channel|> "analysis" or "final" <|message|>; the analysis body
    // is free up to <|end|>, then only <|start|>; the final body is the
    // content up to <|return|> or <|endoftext|> (no <|end|>, <|call|>,
    // <|start|>)
    class function SupportsStrict: boolean; override;
    function TextUse: TNativeTokenUse; override;
    function TextAllowed(const aBytes: RawByteString): boolean; override;
    function ControlUse(aId: integer): TNativeTokenUse; override;
    function ControlIds: TIntegerDynArray; override;
  end;

  /// where the Gemma 4 parser is inside the generated answer
  TGemma4ParserState = (
    gpsContent,
    gpsChannelHeader,
    gpsReasoning,
    gpsToolCall);

  /// turns the token ids Gemma 4 generates into a TLlmChatResponse
  // - <|channel>thought and a newline open the reasoning (the line is
  // dropped), the text up to <channel|> is the reasoning (the trailing newline
  // is the template's); another or a cut channel line stays content, as
  // transformers reads only the thought channel; a
  // prompt that ends in an open channel (the template's generation prompt
  // after tool results with thinking on) starts in the reasoning (Prompt)
  // - <|tool_call>call:NAME{...}<tool_call|> becomes a tool call when the
  // arguments parse as transformers' gemma4 dialect does (ParseGemma4ToolCall);
  // any other block stays in the content as text
  // - <turn|>, <|tool_response> (the model waits for the results) and <eos>
  // stop; control tokens anywhere else are text, their content verbatim
  // - newlines: dropped at the start of reasoning and content, at the end of
  // the reasoning and before a tool call (TNativeTextChannel) - only newlines,
  // where transformers strips all white space around them (the template trims
  // them anyway when the answer comes back)
  TGemma4OutputParser = class(TNativeOutputParser)
  protected
    fEos, fTurnEnd, fChannel, fChannelEnd, fToolCall, fToolCallEnd,
    fToolResponse, fQuote: integer;
    fState: TGemma4ParserState;
    fHeader: RawUtf8;
    /// the call body with #1 for each <|"|> token, and as text
    fBody, fBodyText: RawUtf8;
    /// a #1 or #2 byte in the text of the body: no call (the markers)
    fBodyBad: boolean;
    procedure EndToolCall;
    function Token(aId: integer): boolean; override;
    procedure FlushOpen; override;
  public
    /// aTokenizer (not owned) must know the control tokens of Gemma 4 -
    // raises EInferError otherwise
    constructor Create(aTokenizer: TInferTokenizer;
      const aOnDelta: TLlmStreamDeltaEvent = nil); override;
    /// start in the reasoning when aIds ends in an open <|channel>
    procedure Prompt(const aIds: TIntegerDynArray); override;
    /// strict mode: text is content in the content, free in the reasoning;
    // in a channel line only text that keeps it "thought\n" (or a prefix);
    // <|channel> free before the JSON, <channel|> in the reasoning, <turn|>
    // and <eos> stop - no tool call, no tool response
    class function SupportsStrict: boolean; override;
    function TextUse: TNativeTokenUse; override;
    function TextAllowed(const aBytes: RawByteString): boolean; override;
    function ControlUse(aId: integer): TNativeTokenUse; override;
    function ControlIds: TIntegerDynArray; override;
  end;

  /// one answer bound to a JSON schema: the parser in its strict mode, a
  // matcher of the grammar and the bytes of the tokens - Choose masks before
  // each choice what the schema or the parser refuses, Advance feeds the
  // content of the chosen token into the matcher
  // - the content is then exactly the bytes the matcher accepted (but the
  // newlines TNativeTextChannel drops at its start): a JSON value of the
  // schema once the answer stops, a prefix of one when it is cut
  // (finish reason length)
  TNativeConstrainedStep = class
  protected
    fParser: TNativeOutputParser;
    fGrammar: TInferJsonGrammar;
    fMatcher: TInferJsonMatcher;
    fTokens: TInferJsonTokens;
    fTextUse: TNativeTokenUse;
    function UseOf(aId: integer): TNativeTokenUse;
  public
    /// aParser and aTokens (not owned), aGrammar (owned, freed here even when
    // this raises): sets aParser.Strict; raises ELlmClient for a family
    // without a strict mode
    constructor Create(aParser: TNativeOutputParser; aGrammar: TInferJsonGrammar;
      aTokens: TInferJsonTokens);
    destructor Destroy; override;
    /// takes the state of the parser and of the matcher now: before Allowed
    // (Choose calls it)
    procedure Refresh;
    /// true when aId may come now (the state of the last Refresh)
    function Allowed(aId: integer): boolean;
    /// the next id among aLogits[0..aCount-1]: what aSampler draws once every
    // id the schema or the parser refuses is -Inf - greedy takes the argmax
    // when it is allowed, without a mask; raises ELlmClient when no allowed
    // id has a finite logit
    function Choose(aSampler: TInferSampler; aLogits: PSingleArray;
      aCount: PtrInt): integer;
    /// aId was chosen, before aParser.Push: its bytes go into the matcher when
    // they are content
    procedure Advance(aId: integer);
    /// the bytes of the answer so far
    property Matcher: TInferJsonMatcher
      read fMatcher;
  end;

/// the enable_thinking switch of a request: Extra.chat_template_kwargs.
// enable_thinking as vLLM and SGLang read it, else aDefault
// - raises ELlmClient when the value is there but no boolean
function NativeEnableThinking(const aRequest: TLlmChatRequest;
  aDefault: boolean): boolean;

/// the template options of a request: enable_thinking (NativeEnableThinking);
// reasoning_effort as OpenAI sends it (a field of the request: Extra) or as
// vLLM reads it (Extra.chat_template_kwargs), else aDefaultEffort;
// model_identity of chat_template_kwargs; an empty string is no value (the
// default stays - transformers would write it as it is); preserve_thinking of
// chat_template_kwargs (Gemma 4, Qwen3.8), a boolean, else aDefaultPreserve
// - raises ELlmClient for a value that is no string (no boolean for
// preserve_thinking), or two efforts that differ,
// whatever the family (Qwen ignores both options, but refuses such a request
// too, as vLLM does)
function NativeTemplateOptions(const aRequest: TLlmChatRequest;
  aDefaultThinking: boolean; const aDefaultEffort: RawUtf8 = '';
  aDefaultPreserve: boolean = false): TChatTemplateOptions;

/// the prompt ids of a request: its messages and tools through aTemplate, with
// the assistant turn opened and the options of NativeTemplateOptions
// (preserve_thinking by default as aTemplate.DefaultPreserveThinking)
// - raises ELlmClient for what the engine cannot honour (no messages, images,
// a ResponseFormat NativeResponseSchema refuses, a JSON ResponseFormat beside
// Tools) and for a tool or an option the template refuses
function NativeChatPrompt(aTemplate: TChatTemplate;
  const aRequest: TLlmChatRequest; aDefaultThinking: boolean;
  const aDefaultEffort: RawUtf8 = ''): TIntegerDynArray;

/// parse the text between <tool_call> and </tool_call>
// - true when it is strict JSON (see PythonJson) and an object with exactly
// the keys "name" (a non-empty string) and "arguments" (an object);
// aArguments is then that object as Python json.dumps writes it, except a
// float of more than 15 digits or beyond the double range: kept verbatim, so
// a tool that reads its arguments as doubles rounds or refuses that value
function ParseQwen3ToolCall(const aBody: RawUtf8;
  out aName, aArguments: RawUtf8): boolean;

/// parse the body of a Qwen3.5 tool call (between <tool_call> and
// </tool_call>): <function=NAME> (no white space or "<" in NAME), then
// <parameter=KEY> VALUE </parameter> blocks, then </function>, white space
// between them; one newline at both ends of a VALUE is the template's
// - the values typed by the schema of tool NAME in aTools, modelled on vLLM's
// qwen3_coder parser (stricter: a "null" of a string and an invalid boolean
// stay strings): "integer" and "number" a JSON number of that
// kind, "boolean" true or false (any case), "object" and "array" a JSON text
// of that kind - white space around them ignored; null or None (any case,
// None as the template writes it) is null where the schema allows "null" or
// names a type that is no "string"; a value
// that is no such text, a "string", an unknown type and a key or tool without
// schema stay a string, as written; the type is "type" (of a list the first
// that is not "null") or that of the "anyOf" / "oneOf" variants
// - a value ends at a </parameter> that another <parameter= or the end
// follows, so it may hold that text itself: of an "object" or "array" the
// first such end where the value is that JSON, else the first such end (a
// string value that holds "</parameter>" and then "<parameter=" is cut there:
// the format has no escape for it)
// - aArguments is the object as Python json.dumps writes it, a float of more
// than 15 digits or beyond the double range kept verbatim
// - aOpenEnd (Qwen3.8, as the response_template of the model reads a call): a
// value may also end without </parameter>, before the next <parameter= or
// the final </function> - a </parameter> after the next <parameter= does not
// end it, so a value holding "<parameter=" is cut there, as the model's own
// parser cuts it; the layout stays strict (a </function> inside an open value
// leaves text after it: no call, where the model's parser drops that text)
// - false (the block stays text) for any other layout, an empty name or key,
// white space or "<" in one, or a key twice
function ParseQwen35ToolCall(const aBody: RawUtf8; const aTools: TLlmToolDynArray;
  out aName, aArguments: RawUtf8; aOpenEnd: boolean = false): boolean;

/// parse the body of a Gemma 4 tool call (between <|tool_call> and
// <tool_call|>), each <|"|> token as a #1 byte
// - as transformers' gemma4 dialect reads it: "call:" NAME (\w+), then the
// arguments - the strings between the #1 pairs taken out, a \w+ key right
// after "{" or "," quoted, then strict JSON (see PythonJson) that must be an
// object; aArguments is that object as Python json.dumps writes it, a float
// of more than 15 digits or beyond the double range kept verbatim
// - stricter than transformers, never laxer: a duplicate key, NaN or Infinity
// (json.loads takes them) and a \w outside the subset of IsRegexWord make no
// call - the block then stays text
function ParseGemma4ToolCall(const aBody: RawUtf8;
  out aName, aArguments: RawUtf8): boolean;

/// parse the body of a Harmony message to functions.NAME
// - true when it is strict JSON (see PythonJson) and an object; aArguments is
// then that object as Python json.dumps writes it, a float of more than 15
// digits or beyond the double range kept verbatim
function ParseHarmonyArguments(const aBody: RawUtf8; out aArguments: RawUtf8): boolean;

/// the sampling of a request: aDefaults, overridden by Temperature (when >= 0)
// and by Extra top_p, top_k, min_p and seed; without a seed a random one
// - the filters only shape a sampled draw: with greedy defaults (a model
// without generation_config.json) a request must set a Temperature above 0,
// top_p alone keeps it greedy - unlike vLLM, which samples at 1 then
// - raises ELlmClient for a value of the wrong kind or out of range
function NativeSampling(const aRequest: TLlmChatRequest;
  const aDefaults: TInferSampling): TInferSampling;

/// decoding of aPrompt into aParser, which is finished afterwards
// - every token drawn by a TInferSampler of aSampling (greedy at temperature 0)
// among the ids of aParser.Tokenizer: a row of a padded embedding beyond them
// is never drawn
// - at most aMaxNew tokens, and never more than the context holds: the last
// token is not fed back, so a prompt of P tokens leaves C - P + 1, C the
// model's MaxPositions or aMaxContext when that is smaller (and above 0)
// - raises ELlmClient for an empty prompt, one longer than the context, or
// aMaxNew <= 0
// - aContext: nil decodes in a context of its own; else the tokens it caches
// at the start of aPrompt are not computed again (a prompt cache), and it
// holds the prompt and the drawn tokens afterwards (but the last one); after
// an exception, free or Reset it
// - aCancel and aDeadline (a GetTickCount64 value, 0 = none) are checked
// before the prompt is computed and before each new token: a cancel raises
// lekCancelled, a passed deadline lekTimeoutTotal; computing the prompt
// itself is not interrupted
// - returns how many prompt tokens came from aContext
function NativeDecode(aModel: TDecoderModel; const aPrompt: TIntegerDynArray;
  aMaxNew: PtrInt; aParser: TNativeOutputParser; const aSampling: TInferSampling;
  aContext: TDecoderContext = nil; aMaxContext: PtrInt = 0;
  aStep: TNativeConstrainedStep = nil; const aCancel: ILlmCancel = nil;
  aDeadline: Int64 = 0): PtrInt;

/// the JSON Schema a TLlmChatRequest.ResponseFormat binds the answer to:
// '' and {"type":"text"} none (false); {"type":"json_object"} any object
// (aSchema = 'object'); {"type":"json_schema","json_schema":{"schema":S}} S
// (as JSON, aSchema = 'any' when S is missing) - for TInferJsonGrammar.Create
// - raises ELlmClient for any other value
function NativeResponseSchema(const aResponseFormat: RawUtf8;
  out aSchema: RawUtf8): boolean;

const
  /// how many finished requests a TNativeLlmClient keeps the KV cache of
  NATIVE_LLM_DEFAULT_CACHE_SLOTS = 1;

type
  /// contexts of the prompt cache
  TDecoderContextDynArray = array of TDecoderContext;
  /// the former name of TDecoderContextDynArray
  TQwen3ContextDynArray = TDecoderContextDynArray;

  /// the KV caches of finished requests, kept for the next request whose
  // prompt starts with the same tokens - an agent loop or a chat sends the
  // whole conversation again, one turn longer: only the new turn is computed
  // - thread-safe; a context serves one request at a time (Acquire, Release)
  // - memory: a context keeps 2 x Layers x KvHeads x HeadDim singles per token
  // of its capacity (its longest sequence, grown by doubling, at least
  // DECODER_MIN_CACHE = 256 tokens) - 224 KB per token for Qwen3-0.6B, 57 MB
  // for 256, 896 MB for 4096 - and scratch buffers for its
  // longest prompt (about 60 KB per token more)
  // tokens - so few slots, and none on a small device
  TNativePromptCache = class
  protected
    fSafe: TLightLock;
    fModel: TDecoderModel;
    fIdle: TDecoderContextDynArray; // the least recently used first
    fSlots: integer;
    fRequests, fHits, fReused: Int64;
    procedure SetSlots(aSlots: integer);
    function GetRequests: Int64;
    function GetHits: Int64;
    function GetReused: Int64;
  public
    /// keep at most aSlots idle contexts (0: none, every request starts empty)
    constructor Create(aSlots: integer = NATIVE_LLM_DEFAULT_CACHE_SLOTS);
    /// free the idle contexts
    destructor Destroy; override;
    /// a context for aPrompt, out of the cache: the idle one caching the most
    // of its first tokens; when none caches any, the least recently used one
    // if the cache is full, else a new one
    function Acquire(const aPrompt: TIntegerDynArray): TDecoderContext;
    /// give back the context of a finished request, which took aReused prompt
    // tokens from it: kept as the most recently used, the least recently used
    // one freed beyond Slots
    // - the context of a failed request is freed instead, not given back
    procedure Release(aContext: TDecoderContext; aReused: PtrInt);
    /// forget every cached sequence
    procedure Clear;
    /// remove the idle contexts and return them, to be freed by the caller
    // (e.g. outside a lock of its own: freeing a large cache takes a while)
    function Take: TDecoderContextDynArray;
    /// where Acquire makes a new context: Model.NewContext (on Model.Device
    // when it has one), a TDecoderContext when nil (not owned)
    // - set before the first Acquire, and Clear when Model.Device changes
    property Model: TDecoderModel
      read fModel write fModel;
    /// how many idle contexts are kept
    property Slots: integer
      read fSlots write SetSlots;
    /// the requests given back so far (a failed one is not given back)
    property Requests: Int64
      read GetRequests;
    /// how many of them took prompt tokens from the cache
    property Hits: Int64
      read GetHits;
    /// prompt tokens not computed again, over every request
    property ReusedTokens: Int64
      read GetReused;
  end;

  /// the classes of a decoder family, as TNativeLlmClient creates them
  TNativeFamily = record
    Model: TDecoderModelClass;
    Tokenizer: TInferTokenizerClass;
    Template: TChatTemplateClass;
    Parser: TNativeOutputParserClass;
  end;

  /// a local ILlmClient: a model folder or GGUF file run by the native engine
  // - thread-safe: the model is immutable, every request decodes in its own
  // context (KV cache) with its own parser
  // - prompt cache: the context of a finished request is kept (Cache), and a
  // request that starts with the same tokens - the next turn of the same
  // conversation - only computes the rest; the answer stays the same
  TNativeLlmClient = class(TInterfacedObject, ILlmClient)
  protected
    fBackend: TInferBackend;
    fOwnBackend: boolean;
    fFamily: TNativeFamily;
    fTokenizer: TInferTokenizer;
    fTemplate: TChatTemplate;
    fModel: TDecoderModel;
    fDevice: TDecoderDevice;
    fSafe: TLightLock; // fActive, and Device against Generate
    fActive: integer;  // requests running
    fCache: TNativePromptCache;
    fConfig: TLlmProviderConfig;
    fMaxTokens, fMaxContext: integer;
    fEnableThinking: boolean;
    fReasoningEffort: RawUtf8;
    fSampling: TInferSampling;
    fJsonTokens: TInferJsonTokens; // built for the first JSON ResponseFormat
    procedure Generate(const aRequest: TLlmChatRequest; aParser: TNativeOutputParser);
    procedure DoGenerate(const aRequest: TLlmChatRequest;
      aParser: TNativeOutputParser);
    /// the bytes of the tokens, for a TNativeConstrainedStep (thread-safe)
    function JsonTokens: TInferJsonTokens;
    procedure SetDevice(aDevice: TDecoderDevice);
    procedure SetFamily(aModel: TDecoderModelClass; const aSource: TFileName;
      const aJinja: RawUtf8);
  public
    /// load tokenizer.json, config.json and model.safetensors of aFolder, with
    // the family its config.json names (model_type)
    // - aModelName: the name in Config and in every response, the folder name
    // when ''; aBackend: nil computes on a TInferCpuFastBackend of its own,
    // else on aBackend (not owned)
    // - aWeights: idtQ8_0 (default) quantizes every matrix at load - a quarter
    // of the memory of idtF32 and about twice its decoding speed, but rounding
    // the weights can flip a close decision (with Q8_0, Qwen3-0.6B answers the
    // weather question of the reference itself instead of calling the tool);
    // idtF32 keeps the model's own decisions - Qwen3-0.6B greedy is
    // token-identical to transformers - for tests and comparisons
    constructor Create(const aFolder: TFileName; const aModelName: RawUtf8 = '';
      aBackend: TInferBackend = nil; aWeights: TInferDType = idtQ8_0); reintroduce;
    /// one llama.cpp GGUF file: weights, settings and the tokenizer from it,
    // with the family its general.architecture names
    // (NewDecoderModelFromGguf, then the family's tokenizer CreateFromGguf)
    // - aModelName: the name in Config and in every response, the file name
    // without extension when ''; aBackend as for Create
    // - a GGUF file has no generation_config.json: Sampling is greedy until set
    constructor CreateFromGguf(const aFileName: TFileName;
      const aModelName: RawUtf8 = ''; aBackend: TInferBackend = nil);
    destructor Destroy; override;
    function ChatComplete(const aRequest: TLlmChatRequest): TLlmChatResponse;
    procedure ChatStream(const aRequest: TLlmChatRequest;
      const aOnDelta: TLlmStreamDeltaEvent);
    function Config: TLlmProviderConfig;
    /// the answer cap of a request without MaxTokens (default 4096, the
    // reasoning included)
    property MaxTokens: integer
      read fMaxTokens write fMaxTokens;
    /// the most tokens of a conversation, prompt and answer: 0 (the default)
    // for the model's MaxPositions (40960 for Qwen3), else the smaller one
    // - the KV cache grows with the conversation, by doubling from
    // DECODER_MIN_CACHE (256) tokens: the cap keeps it below about twice its
    // size, or 256 tokens for a smaller cap (Qwen3-0.6B: 224 KB per token in floats,
    // keys and values; half that on a GPU device with KvF16);
    // a longer prompt raises ELlmClient, a longer answer stops with finish
    // reason length
    // - set it before the first request: lowering it later does not shrink the
    // contexts the prompt cache already holds (Cache.Slots := 0 frees them)
    property MaxContext: integer
      read fMaxContext write fMaxContext;
    /// time limit of a whole request in milliseconds, checked before each
    // new token (0 = none, the default); a passed one raises lekTimeoutTotal
    property TotalTimeoutMs: integer
      read fConfig.TotalTimeoutMs write fConfig.TotalTimeoutMs;
    /// whether the model reasons before it answers when a request does not
    // say (Qwen3: a <think> block, Gemma 4: the thought channel)
    // (default: the template's own - true for Qwen3, false for Gemma 4)
    property EnableThinking: boolean
      read fEnableThinking write fEnableThinking;
    /// the reasoning effort of a request that does not say (gpt-oss: 'low',
    // 'medium' or 'high'; '' = the template's medium)
    property ReasoningEffort: RawUtf8
      read fReasoningEffort write fReasoningEffort;
    /// the sampling of a request that does not say otherwise: from the
    // model's generation_config.json (greedy without one); its Seed is unused,
    // every request draws its own unless Extra.seed is given
    property Sampling: TInferSampling
      read fSampling write fSampling;
    /// the prompt cache (NATIVE_LLM_DEFAULT_CACHE_SLOTS slots); Cache.Slots :=
    // 0 frees the memory and turns it off
    property Cache: TNativePromptCache
      read fCache;
    /// the model
    property Model: TDecoderModel
      read fModel;
    /// the classes of the model's family
    property Family: TNativeFamily
      read fFamily;
    /// where the model computes: nil (the default) on the backend of Create,
    // else a TDecoderDevice of Model - e.g. TQwen3Vulkan.Create(Model, gpu)
    // decodes on a GPU - owned: freed with the client or when replaced
    // - raises ELlmClient while a request runs or for a device of another
    // model (aDevice is then not taken over); the prompt cache is cleared
    // - a context taken with Cache.Acquire outside of a request must be given
    // back before: the old device is freed here
    property Device: TDecoderDevice
      read fDevice write SetDevice;
    /// the chat template, and through it the tokenizer
    property Template: TChatTemplate
      read fTemplate;
  end;


/// make a decoder family known to TNativeLlmClient: the tokenizer, chat
// template and output parser classes of its model class
// - call it from an initialization section: the list is not locked; a model
// class registered twice is listed twice, NativeFamily finds the first entry,
// NativeFamilyForTemplate the first whose template recognizes the template of
// the files: register
// the family of the model class first, then its variants
procedure RegisterNativeFamily(aModel: TDecoderModelClass;
  aTokenizer: TInferTokenizerClass; aTemplate: TChatTemplateClass;
  aParser: TNativeOutputParserClass);

/// the registered classes of a model class - false when it has none
// - the first family registered for it
function NativeFamily(aModel: TDecoderModelClass;
  out aFamily: TNativeFamily): boolean;

/// the registered classes of a model class whose chat template the files
// carry as aJinja: the first family of aModel whose Template recognizes it
// (TChatTemplate.Recognizes), else the first family of aModel - false when it
// has none
function NativeFamilyForTemplate(aModel: TDecoderModelClass;
  const aJinja: RawUtf8; out aFamily: TNativeFamily): boolean;

/// the chat template a model folder carries: chat_template.jinja, else the
// chat_template of tokenizer_config.json (a string, or of a list of named
// templates the one named "default") - '' when there is none, also for a
// tokenizer_config.json that is no JSON (the client then takes the first
// family of the model class, as for an unknown template)
function NativeChatTemplateOfFolder(const aFolder: TFileName): RawUtf8;


implementation

{ TNativeTextChannel }

/// append aLen bytes to aDest, no code page conversion on any compiler
procedure AppendBytes(var aDest: RawUtf8; p: pointer; aLen: PtrInt);
var
  n: PtrInt;
begin
  if aLen <= 0 then
    exit;
  n := length(aDest);
  SetLength(aDest, n + aLen);
  MoveFast(p^, PByteArray(aDest)^[n], aLen);
end;

/// how many bytes at the end of p[0..aLen-1] start a character that is not
// complete yet
function IncompleteTail(p: PByteArray; aLen: PtrInt): PtrInt;
var
  i, need: PtrInt;
  b: byte;
begin
  result := 0;
  i := aLen - 1;
  // back over at most three continuation bytes to the lead byte
  while (i >= 0) and (i >= aLen - 4) and (p^[i] and $c0 = $80) do
    dec(i);
  if (i < 0) or (i < aLen - 4) then
    exit;
  b := p^[i];
  if (b >= $c2) and (b <= $df) then
    need := 2
  else if (b >= $e0) and (b <= $ef) then
    need := 3
  else if (b >= $f0) and (b <= $f4) then
    need := 4
  else
    exit; // ASCII or an invalid lead: nothing to wait for
  if aLen - i < need then
    result := aLen - i;
end;

/// aText as valid UTF-8: every invalid byte becomes U+FFFD
function ValidUtf8(const aText: RawUtf8): RawUtf8;
var
  cp: TCardinalDynArray;
  n: PtrInt;
begin
  if IsStrictUtf8(pointer(aText), length(aText)) then
  begin
    result := aText;
    exit;
  end;
  n := Utf8ToCodePoints(pointer(aText), length(aText), cp);
  result := CodePointsToUtf8(pointer(cp), n);
end;

function TNativeTextChannel.Add(const aBytes: RawUtf8): RawUtf8;
var
  n, lead: PtrInt;
begin
  result := '';
  AppendBytes(Pending, pointer(aBytes), length(aBytes));
  if not Started then
  begin
    lead := 0;
    while (lead < length(Pending)) and (Pending[lead + 1] = #10) do
      inc(lead);
    if lead > 0 then
      delete(Pending, 1, lead);
  end;
  n := length(Pending) - IncompleteTail(pointer(Pending), length(Pending));
  while (n > 0) and (Pending[n] = #10) do
    dec(n); // held back until text follows or Flush decides
  if n = 0 then
    exit;
  result := ValidUtf8(copy(Pending, 1, n));
  delete(Pending, 1, n);
  Started := true;
  AppendBytes(Text, pointer(result), length(result));
end;

function TNativeTextChannel.Flush(aDropNewlines, aDropCut: boolean): RawUtf8;
var
  n: PtrInt;
begin
  if aDropCut then
    SetLength(Pending, length(Pending) -
      IncompleteTail(pointer(Pending), length(Pending)));
  result := ValidUtf8(Pending);
  Pending := '';
  n := length(result);
  if aDropNewlines then
    while (n > 0) and (result[n] = #10) do
      dec(n);
  SetLength(result, n);
  if not Started then
  begin
    n := 0;
    while (n < length(result)) and (result[n + 1] = #10) do
      inc(n);
    delete(result, 1, n);
  end;
  if result <> '' then
    Started := true;
  AppendBytes(Text, pointer(result), length(result));
end;


{ TNativeOutputParser }

function FinishReasonText(aReason: TLlmFinishReason): RawUtf8;
begin
  case aReason of
    lfrStop:
      result := 'stop';
    lfrLength:
      result := 'length';
    lfrToolCalls:
      result := 'tool_calls';
    lfrContentFilter:
      result := 'content_filter';
  else
    result := '';
  end;
end;

constructor TNativeOutputParser.Create(aTokenizer: TInferTokenizer;
  const aOnDelta: TLlmStreamDeltaEvent);
begin
  inherited Create;
  if aTokenizer = nil then
    EInferError.RaiseUtf8('%.Create: no tokenizer', [self]);
  fTokenizer := aTokenizer;
  fOnDelta := aOnDelta;
end;

procedure TNativeOutputParser.FlushOpen;
begin
end;

procedure TNativeOutputParser.Prompt(const aIds: TIntegerDynArray);
begin
end;

function TNativeOutputParser.Bytes(aId: integer): RawUtf8;
var
  b: RawByteString;
begin
  b := fTokenizer.TokenBytes(aId);
  result := '';
  FastSetString(result, pointer(b), length(b));
end;

procedure TNativeOutputParser.Send(var aDelta: TLlmStreamDelta);
begin
  if not Assigned(fOnDelta) then
    exit;
  if not fRoleSent then
  begin
    aDelta.Role := 'assistant';
    fRoleSent := true;
  end;
  fOnDelta(aDelta);
end;

procedure TNativeOutputParser.SendContent(const aText: RawUtf8);
var
  d: TLlmStreamDelta;
begin
  if (aText = '') or not Assigned(fOnDelta) then
    exit;
  Finalize(d);
  FillCharFast(d, SizeOf(d), 0);
  d.ContentDelta := aText;
  Send(d);
end;

procedure TNativeOutputParser.SendReasoning(const aText: RawUtf8);
var
  d: TLlmStreamDelta;
begin
  if (aText = '') or not Assigned(fOnDelta) then
    exit;
  Finalize(d);
  FillCharFast(d, SizeOf(d), 0);
  d.ReasoningDelta := aText;
  // the chunk shape of vLLM's reasoning parser
  d.Raw := _ObjFast(['choices', _Arr([_ObjFast(['index', 0,
    'delta', _ObjFast(['reasoning_content', aText])])])]);
  Send(d);
end;

procedure TNativeOutputParser.AddToolCall(const aName, aArguments: RawUtf8);
var
  call: TLlmToolCall;
  d: TLlmStreamDelta;
  n: PtrInt;
begin
  // the newlines before a call are the template's, which writes its own
  SendContent(fContent.Flush(true));
  call.Name := aName;
  call.ArgumentsJson := aArguments;
  call.Id := 'call_' + CardinalToHexLower(Random32) + CardinalToHexLower(Random32);
  n := length(fCalls);
  SetLength(fCalls, n + 1);
  fCalls[n] := call;
  if not Assigned(fOnDelta) then
    exit;
  Finalize(d);
  FillCharFast(d, SizeOf(d), 0);
  d.HasToolCall := true;
  d.ToolCallIndex := n;
  d.ToolCallId := call.Id;
  d.ToolCallName := call.Name;
  d.ToolCallArgsDelta := call.ArgumentsJson; // complete: parsed as a whole
  Send(d);
end;

procedure TNativeOutputParser.FallbackContent(const aBytes: RawUtf8);
begin
  if not fStrict then
    SendContent(fContent.Add(aBytes));
end;

class function TNativeOutputParser.SupportsStrict: boolean;
begin
  result := false;
end;

function TNativeOutputParser.TextUse: TNativeTokenUse;
begin
  result := ntuForbidden;
end;

function TNativeOutputParser.TextAllowed(const aBytes: RawByteString): boolean;
begin
  result := false;
end;

function TNativeOutputParser.ControlUse(aId: integer): TNativeTokenUse;
begin
  result := ntuForbidden;
end;

function TNativeOutputParser.ControlIds: TIntegerDynArray;
begin
  result := nil;
end;

/// the ids of aIds that exist (>= 0)
function KnownIds(const aIds: array of integer): TIntegerDynArray;
var
  i, n: PtrInt;
begin
  result := nil;
  SetLength(result, length(aIds));
  n := 0;
  for i := 0 to high(aIds) do
    if aIds[i] >= 0 then
    begin
      result[n] := aIds[i];
      inc(n);
    end;
  SetLength(result, n);
end;

function TNativeOutputParser.Push(aId: integer): boolean;
begin
  if fFinished then
    ELlmClient.RaiseUtf8('%.Push after Finish', [self]);
  if (aId < 0) or (aId >= fTokenizer.VocabSize) then
    ELlmClient.RaiseUtf8('%.Push: the model generated id %, outside the ' +
      'tokenizer (0..%)', [self, aId, fTokenizer.VocabSize - 1]);
  inc(fCount);
  result := Token(aId);
end;

procedure TNativeOutputParser.Finish(aLength: boolean; aPromptTokens: integer);
var
  d: TLlmStreamDelta;
begin
  if fFinished then
    ELlmClient.RaiseUtf8('%.Finish called twice', [self]);
  fFinished := true;
  FlushOpen;
  // after tool calls, trailing newlines only separated them; in the strict
  // mode a character cut by the token cap is dropped (no U+FFFD in the JSON)
  SendContent(fContent.Flush(fCalls <> nil, fStrict));
  Finalize(fResponse);
  FillCharFast(fResponse, SizeOf(fResponse), 0);
  fResponse.Content := fContent.Text;
  fResponse.ToolCalls := fCalls;
  if aLength then
    fResponse.FinishReason := lfrLength
  else if fCalls <> nil then
    fResponse.FinishReason := lfrToolCalls
  else
    fResponse.FinishReason := lfrStop;
  fResponse.Usage.PromptTokens := aPromptTokens;
  fResponse.Usage.CompletionTokens := fCount;
  fResponse.Usage.TotalTokens := aPromptTokens + fCount;
  fResponse.Reasoning := fReasoning.Text;
  if fReasoning.Text <> '' then
    // the message shape of vLLM's reasoning parser
    fResponse.Raw := _ObjFast(['choices', _Arr([_ObjFast(['index', 0,
      'message', _ObjFast(['role', 'assistant',
        'reasoning_content', fReasoning.Text])])])]);
  if not Assigned(fOnDelta) then
    exit;
  Finalize(d);
  FillCharFast(d, SizeOf(d), 0);
  d.FinishReason := FinishReasonText(fResponse.FinishReason);
  d.HasUsage := true;
  d.Usage := fResponse.Usage;
  Send(d);
  Finalize(d);
  FillCharFast(d, SizeOf(d), 0);
  d.Done := true;
  Send(d);
end;


{ TQwen3OutputParser }

function NeedToken(aTokenizer: TInferTokenizer; const aContent: RawUtf8): integer;
begin
  result := aTokenizer.TokenId(aContent);
  if result < 0 then
    EInferError.RaiseUtf8('TQwen3OutputParser: no % token', [aContent]);
end;

constructor TQwen3OutputParser.Create(aTokenizer: TInferTokenizer;
  const aOnDelta: TLlmStreamDeltaEvent);
begin
  inherited Create(aTokenizer, aOnDelta);
  fStop := NeedToken(aTokenizer, '<|im_end|>');
  fEndOfText := aTokenizer.TokenId('<|endoftext|>'); // -1 when absent
  fThink := -1; // no id: never matched
  fThinkEnd := -1;
  if Thinks then
  begin
    fThink := NeedToken(aTokenizer, '<think>');
    fThinkEnd := NeedToken(aTokenizer, '</think>');
  end;
  fToolCall := NeedToken(aTokenizer, '<tool_call>');
  fToolCallEnd := NeedToken(aTokenizer, '</tool_call>');
end;

class function TQwen3OutputParser.Thinks: boolean;
begin
  result := true;
end;

class function TQwen2OutputParser.Thinks: boolean;
begin
  result := false;
end;

procedure TQwen3OutputParser.EndToolCall;
var
  name, args: RawUtf8;
begin
  if ParseQwen3ToolCall(fToolBody, name, args) then
    AddToolCall(name, args)
  else
    // not a call the agent could run: keep it visible as text
    FallbackContent(Bytes(fToolCall) + fToolBody + Bytes(fToolCallEnd));
end;

function TQwen3OutputParser.Token(aId: integer): boolean;
begin
  result := (aId = fStop) or ((fEndOfText >= 0) and (aId = fEndOfText));
  if result then
    exit;
  if fState = qpsStart then
    if aId = fThink then
    begin
      fState := qpsReasoning;
      exit;
    end
    else
      fState := qpsContent;
  case fState of
    qpsReasoning:
      if aId = fThinkEnd then
      begin
        SendReasoning(fReasoning.Flush(true));
        fState := qpsContent;
      end
      else
        SendReasoning(fReasoning.Add(Bytes(aId)));
    qpsContent:
      if aId = fToolCall then
      begin
        fToolBody := '';
        fState := qpsToolCall;
      end
      else
        SendContent(fContent.Add(Bytes(aId)));
    qpsToolCall:
      if aId = fToolCallEnd then
      begin
        EndToolCall;
        fState := qpsContent;
      end
      else
        fToolBody := fToolBody + Bytes(aId);
  end;
end;

class function TQwen3OutputParser.SupportsStrict: boolean;
begin
  result := true;
end;

function TQwen3OutputParser.TextUse: TNativeTokenUse;
begin
  case fState of
    qpsStart, qpsContent:
      result := ntuContent;
    qpsReasoning:
      result := ntuFree;
  else
    result := ntuForbidden;
  end;
end;

function TQwen3OutputParser.ControlUse(aId: integer): TNativeTokenUse;
begin
  result := ntuForbidden;
  if (aId = fStop) or ((fEndOfText >= 0) and (aId = fEndOfText)) then
    result := ntuStop
  else if (fState = qpsStart) and (aId = fThink) then
    // qpsStart: before the first id - no JSON byte yet
    result := ntuFree
  else if (fState = qpsReasoning) and (aId = fThinkEnd) then
    result := ntuFree;
end;

function TQwen3OutputParser.ControlIds: TIntegerDynArray;
begin
  result := KnownIds([fStop, fEndOfText, fThink, fThinkEnd, fToolCall,
    fToolCallEnd]);
end;

procedure TQwen3OutputParser.FlushOpen;
begin
  case fState of
    qpsReasoning:
      SendReasoning(fReasoning.Flush(true));
    qpsToolCall:
      // cut before </tool_call>: no call, the text stays
      FallbackContent(Bytes(fToolCall) + fToolBody);
  end;
end;


{ TQwen35OutputParser }

procedure TQwen35OutputParser.Prompt(const aIds: TIntegerDynArray);
var
  i: PtrInt;
begin
  // the last <think> / </think> of the generation prompt, not before its turn
  for i := high(aIds) downto 0 do
    if aIds[i] = fThink then
    begin
      fState := qpsReasoning;
      exit;
    end
    else if aIds[i] = fThinkEnd then
    begin
      fState := qpsContent;
      exit;
    end
    else if aIds[i] = fStop then
      exit;
end;

procedure TQwen35OutputParser.EndToolCall;
var
  name, args: RawUtf8;
begin
  if ParseQwen35ToolCall(fToolBody, fTools, name, args) then
    AddToolCall(name, args)
  else
    // not a call the agent could run: keep it visible as text
    FallbackContent(Bytes(fToolCall) + fToolBody + Bytes(fToolCallEnd));
end;


{ TQwen38OutputParser }

function TQwen38OutputParser.Token(aId: integer): boolean;
var
  name, args: RawUtf8;
begin
  result := false;
  if aId = fToolCall then
    case fState of
      qpsReasoning:
        begin
          // the model skipped </think>: the reasoning ends, the call begins
          SendReasoning(fReasoning.Flush(true));
          fToolBody := '';
          fState := qpsToolCall;
          exit;
        end;
      qpsToolCall:
        begin
          // the model skipped </tool_call>: the block so far is that call -
          // or text as it was written, without an end it did not write
          if ParseQwen35ToolCall(fToolBody, fTools, name, args, {openend=}true) then
            AddToolCall(name, args)
          else
            FallbackContent(Bytes(fToolCall) + fToolBody);
          fToolBody := '';
          exit;
        end;
    end;
  result := inherited Token(aId);
end;

procedure TQwen38OutputParser.EndToolCall;
var
  name, args: RawUtf8;
begin
  if ParseQwen35ToolCall(fToolBody, fTools, name, args, {openend=}true) then
    AddToolCall(name, args)
  else
    // not a call the agent could run: keep it visible as text
    FallbackContent(Bytes(fToolCall) + fToolBody + Bytes(fToolCallEnd));
end;


{ THarmonyOutputParser }

function ParseHarmonyArguments(const aBody: RawUtf8; out aArguments: RawUtf8): boolean;
var
  body: RawUtf8;
begin
  result := false;
  aArguments := '';
  body := TrimU(aBody);
  if (body = '') or (body[1] <> '{') then
    exit;
  try
    // strict JSON, one object and nothing after it, in json.dumps formatting
    aArguments := PythonJson(body, {keepinexactfloats=}true);
  except
    on EInferError do
    begin
      aArguments := '';
      exit;
    end;
  end;
  result := true;
end;

function NeedHarmonyToken(aTokenizer: TInferTokenizer; const aContent: RawUtf8): integer;
begin
  result := aTokenizer.TokenId(aContent);
  if result < 0 then
    EInferError.RaiseUtf8('THarmonyOutputParser: no % token', [aContent]);
end;

constructor THarmonyOutputParser.Create(aTokenizer: TInferTokenizer;
  const aOnDelta: TLlmStreamDeltaEvent);
begin
  inherited Create(aTokenizer, aOnDelta);
  fStart := NeedHarmonyToken(aTokenizer, '<|start|>');
  fChannel := NeedHarmonyToken(aTokenizer, '<|channel|>');
  fMessage := NeedHarmonyToken(aTokenizer, '<|message|>');
  fEnd := NeedHarmonyToken(aTokenizer, '<|end|>');
  fCall := NeedHarmonyToken(aTokenizer, '<|call|>');
  fReturn := NeedHarmonyToken(aTokenizer, '<|return|>');
  fConstrain := NeedHarmonyToken(aTokenizer, '<|constrain|>');
  fEndOfText := aTokenizer.TokenId('<|endoftext|>'); // -1 when absent
  // the prompt ends with <|start|>assistant: the first header follows
  fState := hpsHeader;
end;

class procedure THarmonyOutputParser.ParseHeader(const aHeader: RawUtf8;
  out aChannel, aRecipient: RawUtf8);
var
  h, w: RawUtf8;
  p: PUtf8Char;
  nextIsChannel: boolean;
begin
  aChannel := '';
  aRecipient := '';
  // words, the control tokens as words of their own
  h := StringReplaceAll(aHeader, ['<|channel|>', ' <|channel|> ',
    '<|constrain|>', ' <|constrain|> ']);
  p := pointer(h);
  nextIsChannel := false;
  while p <> nil do
  begin
    w := GetNextItem(p, ' ');
    if w = '' then
      continue;
    if w = '<|channel|>' then
    begin
      nextIsChannel := true;
      continue;
    end;
    if nextIsChannel then
    begin
      nextIsChannel := false;
      if w <> '<|constrain|>' then
      begin
        aChannel := w;
        continue;
      end;
    end;
    if (aRecipient = '') and (length(w) > 3) and (copy(w, 1, 3) = 'to=') then
      aRecipient := copy(w, 4, maxInt);
  end;
end;

procedure THarmonyOutputParser.EndHeader;
var
  channel: RawUtf8;
begin
  ParseHeader(fHeader, channel, fRecipient);
  fHeader := '';
  fHeaderChannel := false;
  fBody := '';
  if (length(fRecipient) > 10) and (copy(fRecipient, 1, 10) = 'functions.') then
  begin
    fTarget := htToolCall;
    fRecipient := copy(fRecipient, 11, maxInt);
  end
  else if (fRecipient <> '') or (channel = 'analysis') then
    fTarget := htReasoning
  else
    fTarget := htContent;
  fState := hpsBody;
end;

procedure THarmonyOutputParser.EndBody;
var
  args: RawUtf8;
begin
  case fTarget of
    htToolCall:
      if ParseHarmonyArguments(fBody, args) then
        AddToolCall(fRecipient, args)
      else
        // not a call the agent could run: keep it visible as text
        FallbackContent(fBody);
    htReasoning:
      // a later message goes on from here: nothing waits
      SendReasoning(fReasoning.Flush(false));
  end;
  fBody := '';
end;

function THarmonyOutputParser.Token(aId: integer): boolean;
var
  stop: boolean;
begin
  result := false;
  stop := (aId = fCall) or (aId = fReturn) or
    ((fEndOfText >= 0) and (aId = fEndOfText));
  case fState of
    hpsHeader:
      if aId = fMessage then
        EndHeader
      else if stop then
        result := true // a header without a body: nothing to give out
      else if aId = fEnd then
      begin
        // a header without a body: forgotten, its recipient included
        fHeader := '';
        fHeaderChannel := false;
        fState := hpsBetween;
      end
      else if aId = fStart then
      begin
        fHeader := '';
        fHeaderChannel := false;
        fGenStart := true;
      end
      else
      begin
        // text, <|channel|>, <|constrain|>: as their content
        if aId = fChannel then
          fHeaderChannel := true;
        fHeader := fHeader + Bytes(aId);
      end;
    hpsBody:
      if stop or (aId = fEnd) then
      begin
        EndBody;
        fState := hpsBetween;
        result := stop;
      end
      else if aId = fStart then
      begin
        // a new message without <|end|>
        EndBody;
        fState := hpsHeader;
        fGenStart := true;
      end
      else
        case fTarget of
          htToolCall:
            fBody := fBody + Bytes(aId);
          htReasoning:
            SendReasoning(fReasoning.Add(Bytes(aId)));
        else
          SendContent(fContent.Add(Bytes(aId)));
        end;
    hpsBetween:
      if aId = fStart then
      begin
        fHeader := '';
        fHeaderChannel := false;
        fGenStart := true;
        fState := hpsHeader;
      end
      else if stop then
        result := true
      else
        // text outside of a message: the model's, keep it
        FallbackContent(Bytes(aId));
  end;
end;

class function THarmonyOutputParser.SupportsStrict: boolean;
begin
  result := true;
end;

function THarmonyOutputParser.TextUse: TNativeTokenUse;
begin
  case fState of
    hpsHeader:
      result := ntuCheck;
    hpsBody:
      if fTarget = htContent then
        result := ntuContent
      else if fTarget = htReasoning then
        result := ntuFree
      else
        result := ntuForbidden;
  else
    result := ntuForbidden; // no text between messages
  end;
end;

/// true when aText is a prefix of aWord
function IsPrefixOf(const aText, aWord: RawUtf8): boolean;
begin
  result := (length(aText) <= length(aWord)) and
    (copy(aWord, 1, length(aText)) = aText);
end;

function THarmonyOutputParser.TextAllowed(const aBytes: RawByteString): boolean;
var
  h: RawUtf8;
  i: PtrInt;
begin
  // the header so far (control tokens as their content) and these bytes
  h := fHeader + aBytes;
  if not fHeaderChannel then
    // before <|channel|>: "assistant" after a <|start|> the model wrote
    result := fGenStart and IsPrefixOf(h, 'assistant')
  else
  begin
    // after <|channel|>: the channel name
    i := PosEx('<|channel|>', h);
    h := copy(h, i + 11, maxInt);
    result := IsPrefixOf(h, 'final') or
      (not fJsonStarted and IsPrefixOf(h, 'analysis'));
  end;
end;

function THarmonyOutputParser.ControlUse(aId: integer): TNativeTokenUse;
var
  name: RawUtf8;
begin
  result := ntuForbidden;
  if (aId = fReturn) or ((fEndOfText >= 0) and (aId = fEndOfText)) then
  begin
    // only the end of the final body is an end of the answer
    if (fState = hpsBody) and (fTarget = htContent) then
      result := ntuStop;
    exit;
  end;
  case fState of
    hpsHeader:
      if aId = fChannel then
      begin
        if not fHeaderChannel and
           ((fGenStart and (fHeader = 'assistant')) or
            (not fGenStart and (fHeader = ''))) then
          result := ntuFree;
      end
      else if (aId = fMessage) and fHeaderChannel then
      begin
        name := copy(fHeader, PosEx('<|channel|>', fHeader) + 11, maxInt);
        if (name = 'final') or ((name = 'analysis') and not fJsonStarted) then
          result := ntuFree;
      end;
    hpsBody:
      if (fTarget = htReasoning) and (aId = fEnd) then
        result := ntuFree;
    hpsBetween:
      if aId = fStart then
        result := ntuFree;
  end;
end;

function THarmonyOutputParser.ControlIds: TIntegerDynArray;
begin
  result := KnownIds([fStart, fChannel, fMessage, fEnd, fCall, fReturn,
    fConstrain, fEndOfText]);
end;

procedure THarmonyOutputParser.FlushOpen;
begin
  if fState <> hpsBody then
    exit;
  case fTarget of
    htReasoning:
      SendReasoning(fReasoning.Flush(false));
    htToolCall:
      // cut before <|call|>: no call, the text stays
      FallbackContent(fBody);
  end;
end;


{ TGemma4OutputParser }

/// true when the code point at p is in \w as taken here: a subset of \w of the
// Python regex module - letters, marks, ASCII digits, connector punctuation
// ("_" and the like) and the two join controls; a non-ASCII digit, a letter
// number or another alphabetic symbol is no \w here (the regex module takes
// them), so a call is never accepted that transformers refuses - such a call
// stays text; aLen is the UTF-8 length
function IsRegexWord(p: PUtf8Char; aEnd: PUtf8Char; out aLen: PtrInt): boolean;
var
  cp: TCardinalDynArray;
  n: PtrInt;
  c: AnsiChar;
begin
  c := p^;
  if ord(c) < $80 then
  begin
    aLen := 1;
    result := (c in ['a'..'z', 'A'..'Z', '0'..'9', '_']);
    exit;
  end;
  if ord(c) >= $f0 then
    aLen := 4
  else if ord(c) >= $e0 then
    aLen := 3
  else
    aLen := 2;
  if p + aLen > aEnd then
    aLen := aEnd - p;
  n := Utf8ToCodePoints(p, aLen, cp);
  result := false;
  if n <> 1 then
    exit;
  case cp[0] of
    $200c, $200d, $203f, $2040, $2054, $fe33, $fe34, $fe4d..$fe4f, $ff3f:
      result := true; // join controls and connector punctuation
  else
    result := (UnicodeClassOf(cp[0]) = ucLetter) or (O200kClassOf(cp[0]) = ocMark);
  end;
end;

/// the end of a \w+ run from p, p itself when there is none
function RegexWordEnd(p, aEnd: PUtf8Char): PUtf8Char;
var
  len: PtrInt;
begin
  result := p;
  while (result < aEnd) and IsRegexWord(result, aEnd, len) do
    inc(result, len);
end;

function ParseGemma4ToolCall(const aBody: RawUtf8;
  out aName, aArguments: RawUtf8): boolean;
var
  p, e, s, w: PUtf8Char;
  json, text: RawUtf8;
begin
  result := false;
  aName := '';
  aArguments := '';
  // call:NAME then the arguments
  if copy(aBody, 1, 5) <> 'call:' then
    exit;
  p := @PUtf8Char(pointer(aBody))[5];
  e := @PUtf8Char(pointer(aBody))[length(aBody)];
  w := RegexWordEnd(p, e);
  if w = p then
    exit;
  FastSetString(aName, p, w - p);
  // transformers: the <|"|> strings out first, then (?<=[{,])(\w+): quoted,
  // then json.loads
  json := '';
  p := w;
  try
    while p < e do
      if p^ = #1 then
      begin
        s := p + 1;
        while (s < e) and (s^ <> #1) do
          inc(s);
        if s >= e then
          exit; // an open string
        FastSetString(text, p + 1, s - p - 1);
        json := json + PythonJsonString(text);
        p := s + 1;
      end
      else
      begin
        // a run up to the next string, "{" or ","
        s := p;
        while (s < e) and (s^ <> #1) and (s^ <> '{') and (s^ <> ',') do
          inc(s);
        if s = p then
          inc(s); // the "{" or "," itself
        FastSetString(text, p, s - p);
        json := json + text;
        p := s;
        if (p[-1] = '{') or (p[-1] = ',') then
        begin
          w := RegexWordEnd(p, e);
          if (w > p) and (w < e) and (w^ = ':') then
          begin
            FastSetString(text, p, w - p);
            json := json + '"' + text + '"';
            p := w;
          end;
        end;
      end;
    // strict JSON, a float json.dumps would round kept as written
    json := PythonJson(json, {keepinexactfloats=}true);
  except
    on EInferError do
      exit;
  end;
  if (json = '') or (json[1] <> '{') then
    exit;
  aArguments := json;
  result := true;
end;

function NeedGemma4Token(aTokenizer: TInferTokenizer; const aContent: RawUtf8): integer;
begin
  result := aTokenizer.TokenId(aContent);
  if result < 0 then
    EInferError.RaiseUtf8('TGemma4OutputParser: no % token', [aContent]);
end;

constructor TGemma4OutputParser.Create(aTokenizer: TInferTokenizer;
  const aOnDelta: TLlmStreamDeltaEvent);
begin
  inherited Create(aTokenizer, aOnDelta);
  fEos := NeedGemma4Token(aTokenizer, '<eos>');
  fTurnEnd := NeedGemma4Token(aTokenizer, '<turn|>');
  fChannel := NeedGemma4Token(aTokenizer, '<|channel>');
  fChannelEnd := NeedGemma4Token(aTokenizer, '<channel|>');
  fToolCall := NeedGemma4Token(aTokenizer, '<|tool_call>');
  fToolCallEnd := NeedGemma4Token(aTokenizer, '<tool_call|>');
  fToolResponse := NeedGemma4Token(aTokenizer, '<|tool_response>');
  fQuote := NeedGemma4Token(aTokenizer, '<|"|>');
end;

const
  GEMMA4_THOUGHT: RawUtf8 = 'thought'#10;

/// where aText stands to "thought\n": 1 it starts with it, 0 it may still
// become it (a prefix), -1 it cannot
function Gemma4Thought(const aText: RawUtf8): integer;
begin
  if copy(aText, 1, length(GEMMA4_THOUGHT)) = GEMMA4_THOUGHT then
    result := 1
  else if copy(GEMMA4_THOUGHT, 1, length(aText)) = aText then
    result := 0
  else
    result := -1;
end;

procedure TGemma4OutputParser.Prompt(const aIds: TIntegerDynArray);
var
  i, j: PtrInt;
  header: RawUtf8;
begin
  for i := high(aIds) downto 0 do
    if aIds[i] = fChannelEnd then
      exit
    else if aIds[i] = fChannel then
    begin
      // the channel line the prompt already holds
      header := '';
      for j := i + 1 to high(aIds) do
        header := header + Bytes(aIds[j]);
      case Gemma4Thought(header) of
        1:
          fState := gpsReasoning;
        0:
          begin
            // the line goes on in the answer
            fState := gpsChannelHeader;
            fHeader := header;
          end;
      else
        fState := gpsContent; // another channel: its text is content
      end;
      exit;
    end;
end;

procedure TGemma4OutputParser.EndToolCall;
var
  name, args: RawUtf8;
begin
  if not fBodyBad and ParseGemma4ToolCall(fBody, name, args) then
    AddToolCall(name, args)
  else
    // not a call the agent could run: keep it visible as text
    FallbackContent(Bytes(fToolCall) + fBodyText + Bytes(fToolCallEnd));
end;

function TGemma4OutputParser.Token(aId: integer): boolean;
var
  b: RawUtf8;
begin
  result := (aId = fEos) or (aId = fTurnEnd) or (aId = fToolResponse);
  if result then
    exit;
  case fState of
    gpsContent:
      if aId = fChannel then
      begin
        fHeader := '';
        fState := gpsChannelHeader;
      end
      else if aId = fToolCall then
      begin
        fBody := '';
        fBodyText := '';
        fBodyBad := false;
        fState := gpsToolCall;
      end
      else
        SendContent(fContent.Add(Bytes(aId)));
    gpsChannelHeader:
      if (aId = fChannelEnd) or (aId = fChannel) or (aId = fToolCall) or
         (aId = fToolCallEnd) or (aId = fQuote) then
      begin
        // a control token before the line is "thought\n": no thought channel
        // (transformers reads only that one) - the line is content, the token
        // goes on as in the content
        FallbackContent(Bytes(fChannel) + fHeader);
        fHeader := '';
        fState := gpsContent;
        result := Token(aId);
      end
      else
      begin
        fHeader := fHeader + Bytes(aId);
        case Gemma4Thought(fHeader) of
          1:
            begin
              // the line is dropped, the rest is reasoning
              fState := gpsReasoning;
              SendReasoning(fReasoning.Add(copy(fHeader, length(GEMMA4_THOUGHT) + 1,
                maxInt)));
              fHeader := '';
            end;
          -1:
            begin
              FallbackContent(Bytes(fChannel) + fHeader);
              fHeader := '';
              fState := gpsContent;
            end;
        end;
      end;
    gpsReasoning:
      if aId = fChannelEnd then
      begin
        SendReasoning(fReasoning.Flush(true));
        fState := gpsContent;
      end
      else
        SendReasoning(fReasoning.Add(Bytes(aId)));
    gpsToolCall:
      if aId = fToolCallEnd then
      begin
        EndToolCall;
        fState := gpsContent;
      end
      else if aId = fQuote then
      begin
        fBody := fBody + #1;
        fBodyText := fBodyText + Bytes(aId);
      end
      else
      begin
        b := Bytes(aId);
        if (PosEx(#1, b) > 0) or (PosEx(#2, b) > 0) then
          fBodyBad := true;
        fBody := fBody + b;
        fBodyText := fBodyText + b;
      end;
  end;
end;

class function TGemma4OutputParser.SupportsStrict: boolean;
begin
  result := true;
end;

function TGemma4OutputParser.TextUse: TNativeTokenUse;
begin
  case fState of
    gpsContent:
      result := ntuContent;
    gpsReasoning:
      result := ntuFree;
    gpsChannelHeader:
      result := ntuCheck;
  else
    result := ntuForbidden;
  end;
end;

function TGemma4OutputParser.TextAllowed(const aBytes: RawByteString): boolean;
begin
  // the channel line stays "thought\n" or a prefix of it; what follows the
  // newline in the same token is reasoning
  result := Gemma4Thought(fHeader + aBytes) >= 0;
end;

function TGemma4OutputParser.ControlUse(aId: integer): TNativeTokenUse;
begin
  result := ntuForbidden;
  if (aId = fEos) or (aId = fTurnEnd) then
    result := ntuStop
  else if (fState = gpsContent) and (aId = fChannel) and not fJsonStarted then
    result := ntuFree
  else if (fState = gpsReasoning) and (aId = fChannelEnd) then
    result := ntuFree;
end;

function TGemma4OutputParser.ControlIds: TIntegerDynArray;
begin
  result := KnownIds([fEos, fTurnEnd, fChannel, fChannelEnd, fToolCall,
    fToolCallEnd, fToolResponse, fQuote]);
end;

procedure TGemma4OutputParser.FlushOpen;
begin
  case fState of
    gpsChannelHeader:
      // cut inside the channel line: kept as text
      FallbackContent(Bytes(fChannel) + fHeader);
    gpsReasoning:
      SendReasoning(fReasoning.Flush(true));
    gpsToolCall:
      // cut before <tool_call|>: no call, the text stays
      FallbackContent(Bytes(fToolCall) + fBodyText);
  end;
end;


{ TNativeConstrainedStep }

constructor TNativeConstrainedStep.Create(aParser: TNativeOutputParser;
  aGrammar: TInferJsonGrammar; aTokens: TInferJsonTokens);
var
  ids: TIntegerDynArray;
  i: PtrInt;
begin
  inherited Create;
  fGrammar := aGrammar; // owned from here on: Destroy frees it on a raise
  if not aParser.SupportsStrict then
    ELlmClient.RaiseUtf8('%: % cannot bind its answers to a JSON schema',
      [self, aParser]);
  fParser := aParser;
  fTokens := aTokens;
  ids := aParser.ControlIds;
  for i := 0 to high(ids) do
    if (ids[i] < aTokens.Count) and not (jtfAdded in aTokens.Flags(ids[i])) then
      ELlmClient.RaiseUtf8('%: % reads id % as a control token, but the ' +
        'tokenizer does not list it as added', [self, aParser, ids[i]]);
  fMatcher := TInferJsonMatcher.Create(aGrammar);
  aParser.Strict := true;
end;

destructor TNativeConstrainedStep.Destroy;
begin
  fMatcher.Free;
  fGrammar.Free;
  inherited Destroy;
end;

procedure TNativeConstrainedStep.Refresh;
begin
  fParser.JsonStarted := not fMatcher.AtStart;
  fTextUse := fParser.TextUse;
end;

function TNativeConstrainedStep.UseOf(aId: integer): TNativeTokenUse;
var
  f: TInferJsonTokenFlags;
begin
  result := ntuForbidden;
  if (aId < 0) or (aId >= fTokens.Count) then
    exit;
  f := fTokens.Flags(aId);
  if jtfEmpty in f then
    exit; // no bytes: a padding id, or an id the tokenizer never writes
  if jtfAdded in f then
    result := fParser.ControlUse(aId)
  else
  begin
    result := fTextUse;
    if result = ntuCheck then
      if fParser.TextAllowed(fTokens.Bytes(aId)) then
        result := ntuFree
      else
        result := ntuForbidden;
  end;
end;

function TNativeConstrainedStep.Allowed(aId: integer): boolean;
begin
  case UseOf(aId) of
    ntuFree:
      result := true;
    ntuContent:
      result := fTokens.Accepts(fMatcher, aId);
    ntuStop:
      result := fMatcher.Accepting;
  else
    result := false;
  end;
end;

function IsFiniteSingle(const aValue: single): boolean;
  {$ifdef HASINLINE} inline; {$endif}
begin
  result := PCardinal(@aValue)^ and $7f800000 <> $7f800000;
end;

function TNativeConstrainedStep.Choose(aSampler: TInferSampler;
  aLogits: PSingleArray; aCount: PtrInt): integer;
var
  i, best: PtrInt;
begin
  Refresh;
  if aSampler.Sampling.Temperature <= 0 then
  begin
    // greedy: the argmax (the first of a tie, as InferArgMax) when it is
    // allowed - one check instead of a mask over the vocabulary
    best := -1;
    for i := 0 to aCount - 1 do
      if IsFiniteSingle(aLogits[i]) and
         ((best < 0) or (aLogits[i] > aLogits[best])) then
        best := i;
    if (best >= 0) and Allowed(best) then
    begin
      result := best;
      exit;
    end;
  end;
  for i := 0 to aCount - 1 do
    if not IsFiniteSingle(aLogits[i]) or not Allowed(i) then
      PCardinal(@aLogits[i])^ := $ff800000; // -Inf: never drawn (a +Inf too)
  result := aSampler.Next(aLogits, aCount);
  // all -Inf: the sampler returns id 0 - not a choice
  if not IsFiniteSingle(aLogits[result]) or not Allowed(result) then
    ELlmClient.RaiseUtf8('%.Choose: no token fits the JSON schema as ' +
      'token %', [self, fParser.Count + 1]);
end;

procedure TNativeConstrainedStep.Advance(aId: integer);
begin
  if UseOf(aId) <> ntuContent then
    exit;
  if not fMatcher.FeedBytes(pointer(fTokens.Bytes(aId)),
       length(fTokens.Bytes(aId))) then
    ELlmClient.RaiseUtf8('%.Advance: token % does not fit the JSON schema',
      [self, aId]);
  fMatcher.Commit;
end;


function NativeResponseSchema(const aResponseFormat: RawUtf8;
  out aSchema: RawUtf8): boolean;
var
  p, e, js, jse: PUtf8Char;
  kind: RawUtf8;
  v: variant;
  n: integer;
begin
  result := false;
  aSchema := '';
  if aResponseFormat = '' then
    exit;
  // every member read from the text as written, each name at most once: a
  // number of the schema parsed and written again may change, and a second
  // member of the same name would be read by one parser and not another
  p := GotoNextNotSpace(pointer(aResponseFormat));
  if (p^ <> '{') or
     not LlmJsonIsOneValue(aResponseFormat, LLM_JSON_FORMAT_DEPTH) then
    ELlmClient.RaiseUtf8('NativeResponseSchema: % is no JSON object',
      [aResponseFormat]);
  if LlmJsonMember(p, 'type', js, jse) <> 1 then
    ELlmClient.RaiseUtf8('NativeResponseSchema: no single type in %',
      [aResponseFormat]);
  FastSetString(kind, js, jse - js);
  v := _JsonFast('[' + kind + ']');
  if (_Safe(v)^.Count <> 1) or not VarIsString(_Safe(v)^.Values[0]) then
    ELlmClient.RaiseUtf8('NativeResponseSchema: the type is no string in %',
      [aResponseFormat]);
  kind := VariantToUtf8(_Safe(v)^.Values[0]);
  if kind = 'text' then
    exit;
  if kind = 'json_object' then
    aSchema := 'object'
  else if kind = 'json_schema' then
  begin
    // 0 (no json_schema, or no schema in it): any value; -1 or more than 1
    // (no object, a name twice): refused
    n := LlmJsonMember(p, 'json_schema', js, jse);
    if n = 1 then
      n := LlmJsonMember(js, 'schema', p, e)
    else if n > 1 then
      n := -1;
    case n of
      0:
        aSchema := 'any';
      1:
        begin
          FastSetString(aSchema, p, e - p);
          aSchema := TrimU(aSchema);
        end;
    else // json_schema no object, or a name twice
      ELlmClient.RaiseUtf8('NativeResponseSchema: no single schema object ' +
        'in %', [aResponseFormat]);
    end;
  end
  else
    ELlmClient.RaiseUtf8('NativeResponseSchema: unknown type "%" in %',
      [kind, aResponseFormat]);
  result := true;
end;


{ request helpers }

function NativeEnableThinking(const aRequest: TLlmChatRequest;
  aDefault: boolean): boolean;
var
  kw: PDocVariantData;
  i: integer;
begin
  result := aDefault;
  kw := _Safe(aRequest.Extra)^.O['chat_template_kwargs'];
  i := kw^.GetValueIndex('enable_thinking');
  if i < 0 then
    exit;
  if TVarData(kw^.Values[i]).VType <> varBoolean then
    ELlmClient.RaiseUtf8('chat_template_kwargs.enable_thinking: % is no boolean',
      [VariantSaveJson(kw^.Values[i])]);
  result := kw^.Values[i];
end;

function NativeTemplateOptions(const aRequest: TLlmChatRequest;
  aDefaultThinking: boolean; const aDefaultEffort: RawUtf8;
  aDefaultPreserve: boolean): TChatTemplateOptions;
var
  x, kw: PDocVariantData;
  top, inner: RawUtf8;
  hasTop, hasInner: boolean;
  i: integer;

  function Text(aDoc: PDocVariantData; const aName, aWhere: RawUtf8;
    out aValue: RawUtf8): boolean;
  var
    i: integer;
  begin
    aValue := '';
    i := aDoc^.GetValueIndex(aName);
    result := (i >= 0) and not VarIsEmptyOrNull(aDoc^.Values[i]);
    if not result then
      exit;
    if not VarIsString(aDoc^.Values[i]) then
      ELlmClient.RaiseUtf8('%%: % is no string',
        [aWhere, aName, VariantSaveJson(aDoc^.Values[i])]);
    VariantToUtf8(aDoc^.Values[i], aValue);
  end;

begin
  result := ChatTemplateOptions(NativeEnableThinking(aRequest, aDefaultThinking));
  x := _Safe(aRequest.Extra);
  kw := x^.O['chat_template_kwargs'];
  // an empty value is no value: the default stays
  hasTop := Text(x, 'reasoning_effort', '', top) and (top <> '');
  hasInner := Text(kw, 'reasoning_effort', 'chat_template_kwargs.', inner) and
    (inner <> '');
  if hasTop and hasInner and (top <> inner) then
    ELlmClient.RaiseUtf8('reasoning_effort "%" and chat_template_kwargs.' +
      'reasoning_effort "%" differ', [top, inner]);
  if hasTop then
    result.ReasoningEffort := top
  else if hasInner then
    result.ReasoningEffort := inner
  else
    result.ReasoningEffort := aDefaultEffort;
  Text(kw, 'model_identity', 'chat_template_kwargs.', result.ModelIdentity);
  result.PreserveThinking := aDefaultPreserve;
  i := kw^.GetValueIndex('preserve_thinking');
  if (i >= 0) and not VarIsEmptyOrNull(kw^.Values[i]) then
    if TVarData(kw^.Values[i]).VType <> varBoolean then
      ELlmClient.RaiseUtf8('chat_template_kwargs.preserve_thinking: % is no ' +
        'boolean', [VariantSaveJson(kw^.Values[i])])
    else
      result.PreserveThinking := kw^.Values[i];
end;

function NativeChatPrompt(aTemplate: TChatTemplate;
  const aRequest: TLlmChatRequest; aDefaultThinking: boolean;
  const aDefaultEffort: RawUtf8): TIntegerDynArray;
var
  i: PtrInt;
  options: TChatTemplateOptions;
  schema: RawUtf8;
begin
  if aRequest.Messages = nil then
    ELlmClient.RaiseUtf8('NativeChatPrompt: no messages', []);
  for i := 0 to high(aRequest.Messages) do
    if aRequest.Messages[i].Images <> nil then
      ELlmClient.RaiseUtf8('NativeChatPrompt: message % carries images - ' +
        'the native engine runs text models only', [i]);
  if NativeResponseSchema(aRequest.ResponseFormat, schema) and
     (aRequest.Tools <> nil) then
    ELlmClient.RaiseUtf8('NativeChatPrompt: a JSON ResponseFormat beside ' +
      'Tools is not supported (the answer is either a tool call or JSON)', []);
  options := NativeTemplateOptions(aRequest, aDefaultThinking, aDefaultEffort,
    aTemplate.DefaultPreserveThinking);
  try
    result := aTemplate.EncodeWith(aRequest.Messages, aRequest.Tools,
      {addgenerationprompt=}true, options);
  except
    on E: EInferError do
      ELlmClient.RaiseUtf8('NativeChatPrompt: %', [E.Message]);
  end;
end;

function ParseQwen3ToolCall(const aBody: RawUtf8;
  out aName, aArguments: RawUtf8): boolean;
var
  body, canon: RawUtf8;
  doc: TDocVariantData;
  iname, iargs: integer;
  p, e: PUtf8Char;
begin
  result := false;
  aName := '';
  aArguments := '';
  body := TrimU(aBody);
  if (body = '') or (body[1] <> '{') then
    exit;
  try
    // strict JSON (no duplicate key, valid UTF-8, no raw control character)
    // in json.dumps formatting, keys unescaped; a float json.dumps would
    // round stays as the model wrote it
    canon := PythonJson(body, {keepinexactfloats=}true);
  except
    on EInferError do
      exit;
  end;
  // two top-level keys, counted on the text: the document skips a key with
  // an empty name
  if JsonObjectPropCount(PUtf8Char(pointer(canon)) + 1, nil, true) <> 2 then
    exit;
  // only names and kinds are read: JSON_FAST keeps a float like 1e999 as text
  // where a double would refuse it
  if not doc.InitJson(canon, JSON_FAST) or
     not doc.IsObject or
     (doc.Count <> 2) then
    exit;
  // exact names: the document lookup would ignore the case
  iname := -1;
  iargs := -1;
  if doc.Names[0] = 'name' then
    iname := 0
  else if doc.Names[1] = 'name' then
    iname := 1;
  if doc.Names[0] = 'arguments' then
    iargs := 0
  else if doc.Names[1] = 'arguments' then
    iargs := 1;
  if (iname < 0) or (iargs < 0) or
     not _Safe(doc.Values[iargs])^.IsObject then
    exit;
  // the kind of the name on the text: JSON_FAST keeps a number it cannot hold
  // (0.00001) as a string too
  p := JsonObjectItem(pointer(canon), 'name');
  if (p = nil) or (p^ <> '"') then
    exit;
  VariantToUtf8(doc.Values[iname], aName);
  if aName = '' then
    exit;
  // the arguments as they stand in the canonical text, digits untouched
  p := JsonObjectItem(pointer(canon), 'arguments');
  if p = nil then
    exit;
  e := GotoEndJsonItem(p);
  if e = nil then
    exit;
  FastSetString(aArguments, p, e - p);
  result := true;
end;


/// the types of a JSON schema of a property, lowercase: its "type" (a name or
// a list of them), else those of the variants of "anyOf" / "oneOf"; aType the
// first that is not "null" ('' without one), aNullable true when "null" is
// one of them
procedure Qwen35SchemaTypes(aProp: PDocVariantData; var aType: RawUtf8;
  var aNullable: boolean);
var
  j: PtrInt;
  list: PDocVariantData;
  v: RawUtf8;

  procedure One(const aValue: variant);
  begin
    if not VarIsString(aValue) then
      exit;
    VariantToUtf8(aValue, v);
    v := LowerCase(v);
    if v = 'null' then
      aNullable := true
    else if aType = '' then
      aType := v;
  end;

begin
  if aProp = nil then
    exit;
  if aProp^.GetAsArray('type', list) then
    for j := 0 to list^.Count - 1 do
      One(list^.Values[j])
  else if aProp^.GetValueIndex('type') >= 0 then
    One(aProp^.Value['type'])
  else if aProp^.GetAsArray('anyOf', list) or aProp^.GetAsArray('oneOf', list) then
    for j := 0 to list^.Count - 1 do
      if _Safe(list^.Values[j])^.IsObject then
        Qwen35SchemaTypes(_Safe(list^.Values[j]), aType, aNullable);
end;

/// the JSON of the text aValue of a parameter with the schema aProp (nil:
// none)
function Qwen35Value(const aValue: RawUtf8; aProp: PDocVariantData): RawUtf8;
var
  typ, trimmed, lower, canon: RawUtf8;
  nullable: boolean;
begin
  result := QuotedStrJson(aValue);
  typ := '';
  nullable := false;
  Qwen35SchemaTypes(aProp, typ, nullable);
  trimmed := TrimU(aValue);
  lower := LowerCase(trimmed);
  // null (or None, as the template writes it) where the schema allows it, or
  // for a type that is no string
  if ((lower = 'null') or (lower = 'none')) and
     (nullable or ((typ <> '') and (typ <> 'string'))) then
  begin
    result := 'null';
    exit;
  end;
  if typ = 'boolean' then
  begin
    if (lower = 'true') or (lower = 'false') then
      result := lower;
    exit;
  end;
  if (typ <> 'integer') and (typ <> 'number') and (typ <> 'object') and
     (typ <> 'array') then
    exit; // a string, an unknown type or none: the text as it is
  try
    canon := PythonJson(trimmed, {keepinexactfloats=}true);
  except
    on EInferError do
      exit; // no JSON text: a string
  end;
  if canon = '' then
    exit;
  if typ = 'object' then
  begin
    if canon[1] = '{' then
      result := canon;
  end
  else if typ = 'array' then
  begin
    if canon[1] = '[' then
      result := canon;
  end
  else if (canon[1] = '-') or (canon[1] in ['0'..'9']) then
    // a number; an integer without fraction or exponent
    if (typ = 'number') or
       ((PosEx('.', canon) = 0) and (PosEx('e', canon) = 0) and
        (PosEx('E', canon) = 0)) then
      result := canon;
end;

/// a value without the newline the template writes on both sides of it
function Qwen35Unwrap(const aValue: RawUtf8): RawUtf8;
begin
  result := aValue;
  if (result <> '') and (result[1] = #10) then
    delete(result, 1, 1);
  if (result <> '') and (result[length(result)] = #10) then
    SetLength(result, length(result) - 1);
end;

/// true when aValue is a JSON object (aObject) or array
function Qwen35IsJson(const aValue: RawUtf8; aObject: boolean): boolean;
var
  canon: RawUtf8;
begin
  result := false;
  try
    canon := PythonJson(TrimU(aValue), {keepinexactfloats=}true);
  except
    on EInferError do
      exit;
  end;
  result := (canon <> '') and ((aObject and (canon[1] = '{')) or
    (not aObject and (canon[1] = '[')));
end;

/// a name or key of a Qwen3.5 call: not empty, no white space, no "<"
function Qwen35Word(const aText: RawUtf8): boolean;
var
  i: PtrInt;
begin
  result := false;
  if aText = '' then
    exit;
  for i := 1 to length(aText) do
    if (aText[i] <= ' ') or (aText[i] = '<') then
      exit;
  result := true;
end;

function ParseQwen35ToolCall(const aBody: RawUtf8; const aTools: TLlmToolDynArray;
  out aName, aArguments: RawUtf8; aOpenEnd: boolean): boolean;
const
  FUNC = '<function=';
  FUNC_END = '</function>';
  PARAM = '<parameter=';
  PARAM_END = '</parameter>';
var
  body, rest, key, value, json, name, after, typ: RawUtf8;
  p, e, n, i, first, next, skip: PtrInt;
  nullable: boolean;
  schema: TDocVariantData;
  props, prop: PDocVariantData;
begin
  result := false;
  aName := '';
  aArguments := '';
  body := TrimU(aBody);
  n := length(body);
  if (copy(body, 1, length(FUNC)) <> FUNC) or (n < length(FUNC) + length(FUNC_END)) or
     (copy(body, n - length(FUNC_END) + 1, length(FUNC_END)) <> FUNC_END) then
    exit;
  p := PosEx('>', body, length(FUNC) + 1);
  if p = 0 then
    exit;
  name := copy(body, length(FUNC) + 1, p - length(FUNC) - 1);
  if not Qwen35Word(name) then
    exit;
  // the properties of the tool's schema, read once; names are case-sensitive,
  // as the model writes them
  props := nil;
  for i := 0 to high(aTools) do
    if aTools[i].Name = name then
    begin
      if schema.InitJson(aTools[i].ParametersJson, JSON_FAST +
           [dvoNameCaseSensitive]) and not schema.GetAsObject('properties', props) then
        props := nil;
      break;
    end;
  rest := copy(body, p + 1, n - length(FUNC_END) - p);
  json := '{';
  repeat
    // white space before a parameter, or up to </function>: only on the left,
    // the right is that of an open last value (aOpenEnd)
    i := 1;
    while (i <= length(rest)) and (rest[i] <= ' ') do
      inc(i);
    rest := copy(rest, i, maxInt);
    if rest = '' then
      break;
    if copy(rest, 1, length(PARAM)) <> PARAM then
      exit;
    p := PosEx('>', rest, length(PARAM) + 1);
    if p = 0 then
      exit;
    key := copy(rest, length(PARAM) + 1, p - length(PARAM) - 1);
    if not Qwen35Word(key) then
      exit;
    prop := nil;
    if (props = nil) or not props^.GetAsObject(key, prop) then
      prop := nil;
    typ := '';
    nullable := false;
    Qwen35SchemaTypes(prop, typ, nullable);
    // the value ends at a </parameter> another parameter or the end follows:
    // a value may hold that text itself, as the template writes it - of an
    // object or array the first such end where it is that JSON, else the
    // first such end
    first := 0;
    // aOpenEnd: no end after the next parameter - the value ends before it
    next := 0;
    if aOpenEnd then
      next := PosEx(PARAM, rest, p + 1);
    e := PosEx(PARAM_END, rest, p + 1);
    if (next > 0) and (e > next) then
      e := 0;
    while e > 0 do
    begin
      after := TrimU(copy(rest, e + length(PARAM_END), maxInt));
      if (after = '') or (copy(after, 1, length(PARAM)) = PARAM) then
      begin
        if first = 0 then
          first := e;
        if ((typ <> 'object') and (typ <> 'array')) or
           Qwen35IsJson(Qwen35Unwrap(copy(rest, p + 1, e - p - 1)),
             typ = 'object') then
          break;
      end;
      e := PosEx(PARAM_END, rest, e + 1);
      if (next > 0) and (e > next) then
        e := 0;
    end;
    if e = 0 then
      e := first;
    skip := length(PARAM_END);
    if (e = 0) and aOpenEnd then
    begin
      // no </parameter>: up to the next parameter, else to </function>
      e := next;
      if e = 0 then
        e := length(rest) + 1;
      skip := 0;
    end;
    if e = 0 then
      exit;
    value := Qwen35Unwrap(copy(rest, p + 1, e - p - 1));
    if json <> '{' then
      json := json + ', ';
    json := json + QuotedStrJson(key) + ': ' + Qwen35Value(value, prop);
    rest := copy(rest, e + skip, maxInt);
  until false;
  try
    // a key twice is refused here
    aArguments := PythonJson(json + '}', {keepinexactfloats=}true);
  except
    on EInferError do
    begin
      aArguments := '';
      exit;
    end;
  end;
  aName := name;
  result := true;
end;


{ NativeSampling }

function NativeSampling(const aRequest: TLlmChatRequest;
  const aDefaults: TInferSampling): TInferSampling;
var
  x: PDocVariantData;
  seen: boolean;

  function Num(const aName: RawUtf8; var aValue: double): boolean;
  var
    i: integer;
  begin
    result := false;
    i := x^.GetValueIndex(aName);
    if (i < 0) or VarIsEmptyOrNull(x^.Values[i]) then
      exit;
    // a boolean converts to 0 or 1 in mORMot: refused as no number
    if (TVarData(x^.Values[i]).VType = varBoolean) or
       not VariantToDouble(x^.Values[i], aValue) or not InferIsFinite(aValue) then
      ELlmClient.RaiseUtf8('NativeSampling: % is no number', [aName]);
    result := true;
  end;

  function Int(const aName: RawUtf8; var aValue: Int64): boolean;
  var
    i: integer;
  begin
    result := false;
    i := x^.GetValueIndex(aName);
    if (i < 0) or VarIsEmptyOrNull(x^.Values[i]) then
      exit;
    if (TVarData(x^.Values[i]).VType = varBoolean) or
       not VariantToInt64(x^.Values[i], aValue) then
      ELlmClient.RaiseUtf8('NativeSampling: % is no integer', [aName]);
    result := true;
  end;

var
  d: double;
  v: Int64;
begin
  result := aDefaults;
  if not InferIsFinite(aRequest.Temperature) then
    ELlmClient.RaiseUtf8('NativeSampling: Temperature is no number', []);
  if aRequest.Temperature >= 0 then
    result.Temperature := aRequest.Temperature;
  x := _Safe(aRequest.Extra);
  if Num('top_p', d) then
    result.TopP := d;
  if Num('min_p', d) then
    result.MinP := d;
  if Int('top_k', v) then
    if (v < 0) or (v > MaxInt) then
      ELlmClient.RaiseUtf8('NativeSampling: top_k %', [v])
    else
      result.TopK := v;
  seen := Int('seed', v);
  if seen then
    result.Seed := v
  else
    result.Seed := Int64(Random64);
  try
    TInferSampler.Create(result).Free; // the ranges, once
  except
    on E: EInferError do
      ELlmClient.RaiseUtf8('NativeSampling: %', [E.Message]);
  end;
end;


{ NativeDecode }

// raise when the request was cancelled or its deadline passed
procedure NativeCheckStop(const aCancel: ILlmCancel; aDeadline: Int64);
begin
  // nothing left the process: no provider can have billed it
  if (aCancel <> nil) and aCancel.Cancelled then
    ELlmClient.RaiseKind(lekCancelled, 0, '', {notsent=}true,
      'NativeDecode: cancelled', []);
  if (aDeadline <> 0) and (GetTickCount64 >= aDeadline) then
    ELlmClient.RaiseKind(lekTimeoutTotal, 0, '', {notsent=}true,
      'NativeDecode: the total time limit passed', []);
end;

function NativeDecode(aModel: TDecoderModel; const aPrompt: TIntegerDynArray;
  aMaxNew: PtrInt; aParser: TNativeOutputParser; const aSampling: TInferSampling;
  aContext: TDecoderContext; aMaxContext: PtrInt;
  aStep: TNativeConstrainedStep; const aCancel: ILlmCancel;
  aDeadline: Int64): PtrInt;
var
  logits: TSingleDynArray;
  ctx: TDecoderContext;
  sampler: TInferSampler;
  n, limit, ids: PtrInt;
  id: integer;
  stopped: boolean;
begin
  limit := aModel.Config.MaxPositions;
  if (aMaxContext > 0) and (aMaxContext < limit) then
    limit := aMaxContext;
  if aPrompt = nil then
    ELlmClient.RaiseUtf8('NativeDecode: empty prompt', []);
  aParser.Prompt(aPrompt);
  if length(aPrompt) > limit then
    ELlmClient.RaiseUtf8('NativeDecode: a prompt of % tokens exceeds the ' +
      'context of %', [length(aPrompt), limit]);
  if aMaxNew <= 0 then
    ELlmClient.RaiseUtf8('NativeDecode: % new tokens', [aMaxNew]);
  // token n is fed at position P + n - 1 only when another one follows
  if aMaxNew > limit - length(aPrompt) + 1 then
    aMaxNew := limit - length(aPrompt) + 1;
  SetLength(logits, aModel.Config.VocabSize);
  // the rows a tokenizer has no id for (padding) are never drawn
  ids := aModel.Config.VocabSize;
  if aParser.Tokenizer.VocabSize < ids then
    ids := aParser.Tokenizer.VocabSize;
  sampler := nil;
  ctx := aContext;
  if ctx = nil then
    ctx := aModel.NewContext;
  try
    sampler := TInferSampler.Create(aSampling);
    NativeCheckStop(aCancel, aDeadline);
    // the cached start of the prompt stays, the rest is computed
    result := aModel.Reuse(ctx, pointer(aPrompt), length(aPrompt));
    aModel.Forward(ctx, @aPrompt[result], length(aPrompt) - result, pointer(logits));
    NativeCheckStop(aCancel, aDeadline); // the prompt may have taken long
    n := 0;
    repeat
      if aStep = nil then
        id := sampler.Next(pointer(logits), ids)
      else
      begin
        // the schema masks the logits before the draw (they are computed
        // again for the next token)
        id := aStep.Choose(sampler, pointer(logits), ids);
        aStep.Advance(id);
      end;
      inc(n);
      stopped := aParser.Push(id);
      if stopped or (n = aMaxNew) then
        break;
      NativeCheckStop(aCancel, aDeadline); // also a cancel from the callback
      aModel.Forward(ctx, @id, 1, pointer(logits));
    until false;
    // a cancel in the callback of the last token, or the deadline passed in
    // its Forward - like the HTTP clients, the stop wins over a complete answer
    NativeCheckStop(aCancel, aDeadline);
  finally
    sampler.Free;
    if ctx <> aContext then
      ctx.Free;
  end;
  aParser.Finish(not stopped, length(aPrompt));
  // a cancel in the callback of the text Finish still gave out
  if aCancel <> nil then
    NativeCheckStop(aCancel, 0);
end;


{ TNativePromptCache }

constructor TNativePromptCache.Create(aSlots: integer);
begin
  inherited Create;
  SetSlots(aSlots);
end;

destructor TNativePromptCache.Destroy;
begin
  Clear;
  inherited Destroy;
end;

procedure TNativePromptCache.SetSlots(aSlots: integer);
var
  i, n: PtrInt;
  drop: TDecoderContextDynArray;
begin
  if aSlots < 0 then
    ELlmClient.RaiseUtf8('%.Slots = %', [self, aSlots]);
  drop := nil;
  fSafe.Lock;
  try
    fSlots := aSlots;
    n := length(fIdle) - aSlots;
    if n > 0 then
    begin
      // the least recently used go
      SetLength(drop, n);
      for i := 0 to n - 1 do
        drop[i] := fIdle[i];
      for i := n to high(fIdle) do
        fIdle[i - n] := fIdle[i];
      SetLength(fIdle, aSlots);
    end;
  finally
    fSafe.UnLock;
  end;
  for i := 0 to high(drop) do
    drop[i].Free; // outside the lock: freeing a large cache takes a while
end;

procedure TNativePromptCache.Clear;
var
  i: PtrInt;
  drop: TDecoderContextDynArray;
begin
  drop := Take;
  for i := 0 to high(drop) do
    drop[i].Free;
end;

function TNativePromptCache.Take: TDecoderContextDynArray;
begin
  fSafe.Lock;
  try
    result := fIdle;
    fIdle := nil;
  finally
    fSafe.UnLock;
  end;
end;

function TNativePromptCache.Acquire(const aPrompt: TIntegerDynArray): TDecoderContext;
var
  i, best, common, longest: PtrInt;
begin
  result := nil;
  fSafe.Lock;
  try
    best := -1;
    longest := 0;
    for i := 0 to high(fIdle) do
    begin
      // as Reuse keeps them: the last token is always computed again
      common := fIdle[i].Usable(pointer(aPrompt), length(aPrompt) - 1);
      if common > longest then
      begin
        longest := common;
        best := i;
      end;
    end;
    // no shared token: the buffers of the least recently used, once full
    if (best < 0) and (fIdle <> nil) and (length(fIdle) >= fSlots) then
      best := 0;
    if best >= 0 then
    begin
      result := fIdle[best];
      for i := best to high(fIdle) - 1 do
        fIdle[i] := fIdle[i + 1];
      SetLength(fIdle, length(fIdle) - 1);
    end;
  finally
    fSafe.UnLock;
  end;
  if result = nil then
    if fModel <> nil then
      result := fModel.NewContext
    else
      result := TDecoderContext.Create;
end;

procedure TNativePromptCache.Release(aContext: TDecoderContext; aReused: PtrInt);
var
  drop: TDecoderContext;
  i: PtrInt;
begin
  if aContext = nil then
    exit;
  drop := nil;
  fSafe.Lock;
  try
    inc(fRequests);
    if aReused > 0 then
    begin
      inc(fHits);
      inc(fReused, aReused);
    end;
    // no slot, or a context of another device than the model's now
    if (fSlots = 0) or ((fModel <> nil) and (aContext.Device <> fModel.Device)) then
      drop := aContext
    else
    begin
      if length(fIdle) >= fSlots then
      begin
        drop := fIdle[0];
        for i := 1 to high(fIdle) do
          fIdle[i - 1] := fIdle[i];
        fIdle[high(fIdle)] := aContext;
      end
      else
      try
        SetLength(fIdle, length(fIdle) + 1);
        fIdle[high(fIdle)] := aContext;
      except
        drop := aContext; // no memory to keep it: caching is best effort
      end;
    end;
  finally
    fSafe.UnLock;
  end;
  drop.Free;
end;

function TNativePromptCache.GetRequests: Int64;
begin
  fSafe.Lock; // an Int64 is no atomic read on a 32-bit CPU
  result := fRequests;
  fSafe.UnLock;
end;

function TNativePromptCache.GetHits: Int64;
begin
  fSafe.Lock;
  result := fHits;
  fSafe.UnLock;
end;

function TNativePromptCache.GetReused: Int64;
begin
  fSafe.Lock;
  result := fReused;
  fSafe.UnLock;
end;


{ TNativeLlmClient }

constructor TNativeLlmClient.Create(const aFolder: TFileName;
  const aModelName: RawUtf8; aBackend: TInferBackend; aWeights: TInferDType);
var
  dir: TFileName;
begin
  inherited Create;
  dir := IncludeTrailingPathDelimiter(aFolder);
  fMaxTokens := NATIVE_LLM_DEFAULT_MAX_TOKENS;
  fEnableThinking := true;
  fBackend := aBackend;
  if fBackend = nil then
  begin
    fBackend := TInferCpuFastBackend.Create;
    fOwnBackend := true;
  end;
  // the family of config.json: its tokenizer and template before the weights
  SetFamily(DecoderModelClassOfFolder(dir), dir + 'config.json',
    NativeChatTemplateOfFolder(dir));
  fEnableThinking := fFamily.Template.DefaultEnableThinking;
  fTokenizer := fFamily.Tokenizer.Create(dir + 'tokenizer.json');
  fTemplate := fFamily.Template.Create(fTokenizer);
  fModel := fFamily.Model.Create(dir, fBackend, aWeights);
  fSampling := InferSamplingFromConfig(dir + 'generation_config.json');
  fCache := TNativePromptCache.Create;
  fCache.Model := fModel;
  // the stop and control tokens: fail at load, not at the first request
  fFamily.Parser.Create(fTokenizer).Free;
  fConfig.DefaultModel := aModelName;
  if fConfig.DefaultModel = '' then
    fConfig.DefaultModel := StringToUtf8(ExtractFileName(ExcludeTrailingPathDelimiter(aFolder)));
end;

constructor TNativeLlmClient.CreateFromGguf(const aFileName: TFileName;
  const aModelName: RawUtf8; aBackend: TInferBackend);
var
  jinja: RawUtf8;
begin
  inherited Create;
  fMaxTokens := NATIVE_LLM_DEFAULT_MAX_TOKENS;
  fEnableThinking := true;
  fBackend := aBackend;
  if fBackend = nil then
  begin
    fBackend := TInferCpuFastBackend.Create;
    fOwnBackend := true;
  end;
  fModel := NewDecoderModelFromGguf(aFileName, fBackend);
  if fModel.Gguf.Has('tokenizer.chat_template') then
    jinja := fModel.Gguf.Str('tokenizer.chat_template');
  SetFamily(TDecoderModelClass(fModel.ClassType), aFileName, jinja);
  fEnableThinking := fFamily.Template.DefaultEnableThinking;
  fTokenizer := fFamily.Tokenizer.CreateFromGguf(fModel.Gguf);
  if fTokenizer.VocabSize > fModel.Config.VocabSize then
    ELlmClient.RaiseUtf8('%: % tokens but % embedding rows in %',
      [self, fTokenizer.VocabSize, fModel.Config.VocabSize, aFileName]);
  fTemplate := fFamily.Template.Create(fTokenizer);
  fSampling := InferSamplingGreedy;
  fCache := TNativePromptCache.Create;
  fCache.Model := fModel;
  // the stop and control tokens: fail at load, not at the first request
  fFamily.Parser.Create(fTokenizer).Free;
  fConfig.DefaultModel := aModelName;
  if fConfig.DefaultModel = '' then
    fConfig.DefaultModel := StringToUtf8(ChangeFileExt(ExtractFileName(aFileName), ''));
end;

procedure TNativeLlmClient.SetFamily(aModel: TDecoderModelClass;
  const aSource: TFileName; const aJinja: RawUtf8);
begin
  if not NativeFamilyForTemplate(aModel, aJinja, fFamily) then
    ELlmClient.RaiseUtf8('%: no chat family registered for % (%)',
      [self, aModel.ModelType, aSource]);
end;

destructor TNativeLlmClient.Destroy;
begin
  fCache.Free; // device contexts first, then their device
  if fModel <> nil then
    fModel.Device := nil;
  fDevice.Free;
  fModel.Free;
  fJsonTokens.Free;
  fTemplate.Free;
  fTokenizer.Free;
  if fOwnBackend then
    fBackend.Free;
  inherited Destroy;
end;

procedure TNativeLlmClient.Generate(const aRequest: TLlmChatRequest;
  aParser: TNativeOutputParser);
begin
  try
    DoGenerate(aRequest, aParser);
  except
    on E: ELlmClient do
    begin
      // this client sends nothing to anyone, so this holds for every error -
      // also one a stream callback raised
      E.PossiblySent := false;
      raise;
    end;
  end;
end;

procedure TNativeLlmClient.DoGenerate(const aRequest: TLlmChatRequest;
  aParser: TNativeOutputParser);
var
  maxNew, reused: PtrInt;
  prompt: TIntegerDynArray;
  sampling: TInferSampling;
  ctx: TDecoderContext;
  schema: RawUtf8;
  tokens: TInferJsonTokens;
  grammar: TInferJsonGrammar;
  step: TNativeConstrainedStep;
  deadline: Int64;
begin
  deadline := 0;
  if fConfig.TotalTimeoutMs > 0 then
    deadline := GetTickCount64 + fConfig.TotalTimeoutMs;
  maxNew := aRequest.MaxTokens;
  if maxNew <= 0 then
    maxNew := fMaxTokens;
  prompt := NativeChatPrompt(fTemplate, aRequest, fEnableThinking,
    fReasoningEffort);
  sampling := NativeSampling(aRequest, fSampling);
  step := nil;
  grammar := nil;
  if NativeResponseSchema(aRequest.ResponseFormat, schema) then
  begin
    tokens := JsonTokens;
    try
      grammar := TInferJsonGrammar.Create(schema);
    except
      on E: EInferError do
        ELlmClient.RaiseUtf8('%: ResponseFormat: %', [self, E.Message]);
    end;
    step := TNativeConstrainedStep.Create(aParser, grammar, tokens);
  end;
  try
    // Device stays as it is while this request runs (SetDevice refuses)
    fSafe.Lock;
    inc(fActive);
    fSafe.UnLock;
    try
      aParser.Tools := aRequest.Tools;
      ctx := fCache.Acquire(prompt);
      try
        // a recurrent model keeps restore points at the turns: the next
        // request of the conversation goes on from its last turn
        ctx.CheckpointId := fTemplate.TurnStart;
        reused := NativeDecode(fModel, prompt, maxNew, aParser, sampling, ctx,
          fMaxContext, step, aRequest.Cancel, deadline);
      except
        ctx.Free; // a failed request leaves nothing in the cache
        raise;
      end;
      fCache.Release(ctx, reused);
    finally
      fSafe.Lock;
      dec(fActive);
      fSafe.UnLock;
    end;
  finally
    step.Free;
  end;
end;

function TNativeLlmClient.JsonTokens: TInferJsonTokens;
var
  n: integer;
  t: TInferJsonTokens;
begin
  fSafe.Lock;
  result := fJsonTokens;
  fSafe.UnLock;
  if result <> nil then
    exit;
  // built outside the lock (a pass over the vocabulary), the first one stays
  n := fModel.Config.VocabSize;
  if fTokenizer.VocabSize < n then
    n := fTokenizer.VocabSize;
  t := TInferJsonTokens.Create(fTokenizer, n);
  fSafe.Lock;
  if fJsonTokens = nil then
  begin
    fJsonTokens := t;
    t := nil;
  end;
  result := fJsonTokens;
  fSafe.UnLock;
  t.Free;
end;

function TNativeLlmClient.ChatComplete(
  const aRequest: TLlmChatRequest): TLlmChatResponse;
var
  parser: TNativeOutputParser;
begin
  parser := fFamily.Parser.Create(fTokenizer);
  try
    Generate(aRequest, parser);
    result := parser.Response;
    result.Model := fConfig.DefaultModel;
  finally
    parser.Free;
  end;
end;

procedure TNativeLlmClient.ChatStream(const aRequest: TLlmChatRequest;
  const aOnDelta: TLlmStreamDeltaEvent);
var
  parser: TNativeOutputParser;
begin
  parser := fFamily.Parser.Create(fTokenizer, aOnDelta);
  try
    Generate(aRequest, parser);
  finally
    parser.Free;
  end;
end;

procedure TNativeLlmClient.SetDevice(aDevice: TDecoderDevice);
var
  old: TDecoderDevice;
  drop: TDecoderContextDynArray;
  i: PtrInt;
begin
  if (aDevice <> nil) and (aDevice.Model <> fModel) then
    ELlmClient.RaiseUtf8('%.Device: % computes another model', [self, aDevice]);
  old := nil;
  drop := nil;
  fSafe.Lock;
  try
    // the same instance again (two callers, say): nothing to free
    if aDevice <> fDevice then
    begin
      // a running request holds a context of the old device (or the CPU)
      if fActive > 0 then
        ELlmClient.RaiseUtf8('%.Device: % requests are running', [self, fActive]);
      // first the device of new contexts: a context of the old one given
      // back from now on is dropped by Release (Model.Device differs)
      fModel.Device := aDevice;
      // the cached contexts belong to the old device (or the CPU): out of
      // the cache here, freed below - not under this spin lock
      drop := fCache.Take;
      old := fDevice;
      fDevice := aDevice;
    end;
  finally
    fSafe.UnLock;
  end;
  // the contexts first, then their device
  for i := 0 to high(drop) do
    drop[i].Free;
  old.Free;
end;

function TNativeLlmClient.Config: TLlmProviderConfig;
begin
  result := fConfig;
end;

{ families }

var
  NativeFamilies: array of TNativeFamily;

procedure RegisterNativeFamily(aModel: TDecoderModelClass;
  aTokenizer: TInferTokenizerClass; aTemplate: TChatTemplateClass;
  aParser: TNativeOutputParserClass);
var
  n: PtrInt;
begin
  if (aModel = nil) or (aTokenizer = nil) or (aTemplate = nil) or
     (aParser = nil) then
    exit;
  n := length(NativeFamilies);
  SetLength(NativeFamilies, n + 1);
  NativeFamilies[n].Model := aModel;
  NativeFamilies[n].Tokenizer := aTokenizer;
  NativeFamilies[n].Template := aTemplate;
  NativeFamilies[n].Parser := aParser;
end;

function NativeFamilyForTemplate(aModel: TDecoderModelClass;
  const aJinja: RawUtf8; out aFamily: TNativeFamily): boolean;
var
  i: PtrInt;
begin
  if aJinja <> '' then
    for i := 0 to high(NativeFamilies) do
      if (NativeFamilies[i].Model = aModel) and
         NativeFamilies[i].Template.Recognizes(aJinja) then
      begin
        aFamily := NativeFamilies[i];
        result := true;
        exit;
      end;
  result := NativeFamily(aModel, aFamily);
end;

function NativeChatTemplateOfFolder(const aFolder: TFileName): RawUtf8;
var
  dir: TFileName;
  doc: TDocVariantData;
  list: PDocVariantData;
  i: PtrInt;
begin
  dir := IncludeTrailingPathDelimiter(aFolder);
  result := StringFromFile(dir + 'chat_template.jinja');
  if (result <> '') or not FileExists(dir + 'tokenizer_config.json') then
    exit;
  if not doc.InitJsonFromFile(dir + 'tokenizer_config.json', JSON_FAST) then
    exit;
  i := doc.GetValueIndex('chat_template');
  if i < 0 then
    exit;
  if VarIsString(doc.Values[i]) then
    VariantToUtf8(doc.Values[i], result)
  else
  begin
    list := _Safe(doc.Values[i]);
    for i := 0 to list^.Count - 1 do
      if _Safe(list^.Values[i])^.U['name'] = 'default' then
      begin
        result := _Safe(list^.Values[i])^.U['template'];
        exit;
      end;
  end;
end;

function NativeFamily(aModel: TDecoderModelClass;
  out aFamily: TNativeFamily): boolean;
var
  i: PtrInt;
begin
  for i := 0 to high(NativeFamilies) do
    if NativeFamilies[i].Model = aModel then
    begin
      aFamily := NativeFamilies[i];
      result := true;
      exit;
    end;
  FillCharFast(aFamily, SizeOf(aFamily), 0);
  result := false;
end;


initialization
  RegisterNativeFamily(TQwen3Model, TBpeTokenizer, TQwen3ChatTemplate,
    TQwen3OutputParser);
  RegisterNativeFamily(TQwen3MoeModel, TBpeTokenizer, TQwen3ChatTemplate,
    TQwen3OutputParser);
  RegisterNativeFamily(TQwen2Model, TBpeTokenizer, TQwen2ChatTemplate,
    TQwen2OutputParser);
  RegisterNativeFamily(TGptOssModel, TBpeTokenizer, THarmonyChatTemplate,
    THarmonyOutputParser);
  RegisterNativeFamily(TGemma4Model, TSpBpeTokenizer, TGemma4ChatTemplate,
    TGemma4OutputParser);
  RegisterNativeFamily(TQwen35Model, TBpeTokenizer, TQwen35ChatTemplate,
    TQwen35OutputParser);
  RegisterNativeFamily(TQwen35TextModel, TBpeTokenizer, TQwen35ChatTemplate,
    TQwen35OutputParser);
  RegisterNativeFamily(TGemma4TextModel, TSpBpeTokenizer, TGemma4ChatTemplate,
    TGemma4OutputParser);
  RegisterNativeFamily(TGemma4UnifiedModel, TSpBpeTokenizer, TGemma4ChatTemplate,
    TGemma4OutputParser);
  // Gemma 4 E2B / E4B: the same model classes, told apart by their chat
  // template (no empty thought channel)
  RegisterNativeFamily(TGemma4Model, TSpBpeTokenizer, TGemma4SmallChatTemplate,
    TGemma4OutputParser);
  RegisterNativeFamily(TGemma4TextModel, TSpBpeTokenizer, TGemma4SmallChatTemplate,
    TGemma4OutputParser);
  RegisterNativeFamily(TGemma4UnifiedModel, TSpBpeTokenizer, TGemma4SmallChatTemplate,
    TGemma4OutputParser);
  // Qwen3.8: the model class of Qwen3.5, told apart by its chat template
  RegisterNativeFamily(TQwen35Model, TBpeTokenizer, TQwen38ChatTemplate,
    TQwen38OutputParser);
  RegisterNativeFamily(TQwen35TextModel, TBpeTokenizer, TQwen38ChatTemplate,
    TQwen38OutputParser);

end.
