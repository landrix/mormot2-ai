// - console test runner for mormot.ai.llm
program llm.tests;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  sysutils,
  mormot.core.os,
  mormot.core.log,
  mormot.core.test,
  test.llm.sse,
  test.llm.client,
  test.llm.transport,
  test.llm.call,
  test.llm.proxy,
  test.llm.usage,
  test.llm.agent,
  test.llm.agent.mcp,
  test.llm.anthropic,
  test.llm.anthropic.turn,
  test.llm.responses,
  test.llm.contract,
  test.llm.structured,
  test.llm.rag,
  test.llm.rag.tool,
  test.llm.vectorstore.native,
  test.llm.governor,
  test.telemetry,
  test.net.asyncstream;

type
  TLlmTests = class(TSynTestsLogged)
  published
    procedure LLM;
  end;

procedure TLlmTests.LLM;
begin
  AddCase([
    TTestLlmSse,
    TTestLlmClient,
    TTestLlmTransport,
    TTestLlmCall,
    TTestLlmProxy,
    TTestLlmUsage,
    TTestLlmAgent,
    TTestLlmAgentMcp,
    TTestLlmAnthropic,
    TTestLlmAnthropicTurn,
    TTestLlmResponses,
    TTestLlmContract,
    TTestLlmStructured,
    TTestLlmRag,
    TTestLlmRagTool,
    TTestVectorStoreNative,
    TTestLoadGovernor,
    TTestTelemetry,
    TTestAsyncStream
  ]);
end;

begin
  SetExecutableVersion('1.0.0');

  if ParamCount = 0 then
  begin
    with TLlmTests.Create('mORMot AI LLM Tests') do
    try
      Run;
    finally
      Free;
    end;
  end
  else
    TLlmTests.RunAsConsole('mORMot AI LLM Tests', LOG_VERBOSE, [],
      Executable.ProgramFilePath + 'data');
end.
