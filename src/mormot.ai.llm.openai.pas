/// LandrixAI LLM Client - provider configuration factories
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - the OpenAI Chat Completions wire is canonical, so OpenAI, LiteLLM and Ollama
//   are the same TLlmClient with a different TLlmProviderConfig
unit mormot.ai.llm.openai;

{
  *****************************************************************************

    - OpenAIConfig / OpenAIResponsesConfig / OllamaConfig / LiteLLMConfig: ready
      provider configs
    - LlmConfigFromEnv: pick the provider config from environment variables

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  mormot.core.base,
  mormot.ai.llm;

/// configuration for the OpenAI API (api.openai.com)
// - MaxTokens goes out as max_completion_tokens (MaxTokensField)
function OpenAIConfig(const aApiKey: RawUtf8;
  const aModel: RawUtf8 = 'gpt-4o-mini'): TLlmProviderConfig;

/// configuration for the OpenAI Responses API (TResponsesClient of
// mormot.ai.llm.responses)
// - the model has no default: the models of this API change too fast for one
function OpenAIResponsesConfig(const aApiKey, aModel: RawUtf8): TLlmProviderConfig;

/// configuration for a local/remote Ollama via its OpenAI-compatible endpoint
// - aBaseUrl points at the '/v1' root, e.g. 'http://localhost:11434/v1'
// - Ollama ignores the API key, so none is sent
// - a message's reasoning goes back as reasoning, the name Ollama reads
function OllamaConfig(const aBaseUrl: RawUtf8 = 'http://localhost:11434/v1';
  const aModel: RawUtf8 = 'llama3.2'): TLlmProviderConfig;

/// configuration for a LiteLLM proxy (OpenAI-compatible, multi-provider)
function LiteLLMConfig(const aBaseUrl, aApiKey, aModel: RawUtf8): TLlmProviderConfig;

/// build a provider config from environment variables (for tools/demos)
// - LLM_BASE_URL (default 'https://api.openai.com/v1'), LLM_MODEL (default
//   'gpt-4o-mini'), LLM_API_KEY (falls back to OPENAI_API_KEY)
// - bearer auth is used when a key is present, otherwise none (e.g. local Ollama)
// - LLM_REASONING_FIELD sets ReasoningField: reasoning for Ollama, empty (the
//   default) for reasoning_content
// - LLM_MAX_TOKENS_FIELD sets MaxTokensField; without it max_completion_tokens
//   when LLM_BASE_URL is not set (the OpenAI default), else max_tokens
// - the key is read from the environment ONLY - never hard-code or log it
function LlmConfigFromEnv: TLlmProviderConfig;

/// the rules of LlmConfigFromEnv on given values ('' = the variable is not set)
// - every value is trimmed
function LlmConfigFromValues(const aBaseUrl, aModel, aApiKey, aReasoningField,
  aMaxTokensField: RawUtf8): TLlmProviderConfig;


implementation

uses
  sysutils,
  mormot.core.text,
  mormot.core.unicode;

function OpenAIConfig(const aApiKey, aModel: RawUtf8): TLlmProviderConfig;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.BaseUrl := 'https://api.openai.com/v1';
  result.ApiKey := aApiKey;
  result.AuthScheme := lasBearer;
  result.DefaultModel := aModel;
  // a reasoning model refuses max_tokens (chat-reasoning-max-tokens)
  result.MaxTokensField := 'max_completion_tokens';
end;

function OpenAIResponsesConfig(const aApiKey, aModel: RawUtf8): TLlmProviderConfig;
begin
  // the same root and bearer key; TResponsesClient appends /responses
  result := OpenAIConfig(aApiKey, aModel);
end;

function OllamaConfig(const aBaseUrl, aModel: RawUtf8): TLlmProviderConfig;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.BaseUrl := aBaseUrl;
  result.AuthScheme := lasNone;
  result.DefaultModel := aModel;
  // Ollama's OpenAI endpoint reads (and writes) the thinking as reasoning
  result.ReasoningField := 'reasoning';
end;

function LiteLLMConfig(const aBaseUrl, aApiKey, aModel: RawUtf8): TLlmProviderConfig;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.BaseUrl := aBaseUrl;
  result.ApiKey := aApiKey;
  result.AuthScheme := lasBearer;
  result.DefaultModel := aModel;
end;

function LlmConfigFromValues(const aBaseUrl, aModel, aApiKey, aReasoningField,
  aMaxTokensField: RawUtf8): TLlmProviderConfig;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  // trim every value: a .env saved with CRLF line endings leaves a trailing CR
  // that would corrupt e.g. the Authorization header (bare CR -> 400 at the edge)
  result.MaxTokensField := TrimU(aMaxTokensField);
  result.BaseUrl := TrimU(aBaseUrl);
  if result.BaseUrl = '' then
  begin
    result.BaseUrl := 'https://api.openai.com/v1';
    if result.MaxTokensField = '' then
      result.MaxTokensField := 'max_completion_tokens';
  end;
  result.DefaultModel := TrimU(aModel);
  if result.DefaultModel = '' then
    result.DefaultModel := 'gpt-4o-mini';
  result.ApiKey := TrimU(aApiKey);
  if result.ApiKey <> '' then
    result.AuthScheme := lasBearer
  else
    result.AuthScheme := lasNone; // e.g. a local Ollama needs no key
  result.ReasoningField := TrimU(aReasoningField);
end;

function LlmConfigFromEnv: TLlmProviderConfig;
var
  key: RawUtf8;
begin
  key := TrimU(StringToUtf8(GetEnvironmentVariable('LLM_API_KEY')));
  if key = '' then
    key := StringToUtf8(GetEnvironmentVariable('OPENAI_API_KEY'));
  result := LlmConfigFromValues(
    StringToUtf8(GetEnvironmentVariable('LLM_BASE_URL')),
    StringToUtf8(GetEnvironmentVariable('LLM_MODEL')), key,
    StringToUtf8(GetEnvironmentVariable('LLM_REASONING_FIELD')),
    StringToUtf8(GetEnvironmentVariable('LLM_MAX_TOKENS_FIELD')));
end;

end.
