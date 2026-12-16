// LandrixAI - local speech recognition from a WAV file (docs/native-asr.md)
// - runs Qwen3-ASR (TNativeAsrQwen3) or Parakeet TDT (TNativeAsrParakeet) on
//   the native engine through IAsrTranscriber: no foreign library, no network;
//   the model_type of the folder's config.json picks the class
//
//   usage: transcribe [--vulkan | --cuda] [--q8] <model folder> <file.wav>
//          [language] [context] [piece seconds]
//   - --vulkan, --cuda: the decoder on the GPU (front end and encoder on the
//     CPU); without either everything runs on the CPU - Qwen3-ASR only
//   - --q8: the decoder's matrices in Q8_0 (a quarter of the memory, faster
//     decoding on most CPUs; the text may differ a little) - Qwen3-ASR only
//   - model folder: the Hugging Face checkpoint Qwen/Qwen3-ASR-0.6B-hf
//     (config.json, model.safetensors, tokenizer.json, tokenizer_config.json)
//     or nvidia/parakeet-tdt-0.6b-v3 (config.json, generation_config.json,
//     model.safetensors, tokenizer.json)
//   - language: a code or name ('de', 'German'); '' or 'auto' lets the model
//     detect it - Parakeet is not told the language, it only reports it
//   - context: words and names to expect, given to the model as its context
//     (Qwen3-ASR; Parakeet ignores it)
//   - piece seconds: the longest piece of long audio (default 30)
//   e.g.   transcribe vendor/models/Qwen3-ASR-0.6B-hf tests/data/asr/de_long.wav de
//          transcribe --cuda vendor/models/Qwen3-ASR-0.6B-hf tests/data/asr/de_long.wav
//          transcribe vendor/models/parakeet-tdt-0.6b-v3 tests/data/asr/de_long.wav
program transcribe;

{$I mormot.defines.inc}

{$ifdef OSWINDOWS}
  {$apptype console}
{$endif OSWINDOWS}

uses
  {$I mormot.uses.inc}
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.perf,
  mormot.core.variants,
  mormot.ai.infer.tensor,
  mormot.ai.infer.backend,
  mormot.ai.infer.backend.vulkan,
  mormot.ai.infer.backend.cuda,
  mormot.ai.infer.model.qwen3.vulkan,
  mormot.ai.infer.model.qwen3.cuda,
  mormot.ai.asr,
  mormot.ai.asr.native;

// a number with two decimals
function Sec(aValue: double): RawUtf8;
begin
  result := StringToUtf8(FormatFloat('0.00', aValue));
end;

var
  // the arguments after the leading options
  Args: array of string;
  Device: RawUtf8;
  Weights: TInferDType = idtF32;
  BadOption: RawUtf8;

// the leading options taken out of the arguments
procedure ReadArgs;
var
  i, first: integer;
  opt: RawUtf8;
begin
  first := 1;
  while (first <= ParamCount) and (copy(ParamStr(first), 1, 2) = '--') do
  begin
    opt := LowerCaseU(StringToUtf8(copy(ParamStr(first), 3, MaxInt)));
    if ((opt = 'vulkan') or (opt = 'cuda')) and (Device = '') then
      Device := opt
    else if opt = 'q8' then
      Weights := idtQ8_0
    else if BadOption = '' then
      // also a bare --, an unknown option and a second device
      BadOption := StringToUtf8(ParamStr(first));
    inc(first);
  end;
  SetLength(Args, ParamCount - first + 1);
  for i := first to ParamCount do
    Args[i - first] := ParamStr(i);
end;

// the model_type of <aFolder>config.json ('' when there is none)
function ModelType(const aFolder: TFileName): RawUtf8;
var
  doc: TDocVariantData;
begin
  result := '';
  if doc.InitJsonFromFile(IncludeTrailingPathDelimiter(aFolder) + 'config.json',
     JSON_FAST_FLOAT) then
    result := doc.U['model_type'];
end;

procedure Run;
var
  asr: IAsrTranscriber;
  native: TNativeAsrQwen3;
  parakeet: boolean;
  backend: TInferBackend;
  opt: TAsrOptions;
  res: TAsrResult;
  timer: TPrecisionTimer;
  wav: RawByteString;
  arg: RawUtf8;
  i: PtrInt;
  err, dots: integer;
begin
  ReadArgs;
  if (length(Args) < 2) or (BadOption <> '') then
  begin
    if BadOption <> '' then
      ConsoleWrite('unexpected option %', [BadOption]);
    ConsoleWrite('usage: transcribe [--vulkan | --cuda] [--q8] <model folder> ' +
      '<file.wav> [language] [context] [piece seconds]');
    ExitCode := 2;
    exit;
  end;
  AsrOptionsInit(opt);
  if (length(Args) >= 3) and not SameText(Args[2], 'auto') then
    opt.Language := StringToUtf8(Args[2]);
  if length(Args) >= 4 then
    opt.Context := StringToUtf8(Args[3]);
  if length(Args) >= 5 then
  begin
    arg := StringToUtf8(Args[4]);
    // digits with at most one dot: checked here, the same on every compiler
    dots := 0;
    for i := 1 to length(arg) do
      if arg[i] = '.' then
        inc(dots)
      else if not (arg[i] in ['0'..'9']) then
        dots := 2;
    opt.PieceSeconds := GetExtended(pointer(arg), err);
    // 0 would mean the default: on the command line a length is given or not
    if (err <> 0) or (arg = '') or (dots > 1) or (opt.PieceSeconds < 1) then
    begin
      ConsoleWrite('piece seconds: not a number of 1 or more: %', [arg],
        ccLightRed);
      ExitCode := 2;
      exit;
    end;
  end;
  wav := StringFromFile(Args[1]);
  if wav = '' then
  begin
    ConsoleWrite('cannot read %', [Args[1]], ccLightRed);
    ExitCode := 1;
    exit;
  end;
  // a GPU backend is freed after the transcriber, which owns the device
  backend := nil;
  try
    // Parakeet: the CPU only, no options for the decoder
    parakeet := ModelType(Args[0]) = 'parakeet_tdt';
    if parakeet and ((Device <> '') or (Weights <> idtF32)) then
    begin
      ConsoleWrite('--vulkan, --cuda and --q8 are for Qwen3-ASR only',
        ccLightRed);
      ExitCode := 2;
      exit;
    end;
    timer.Start;
    if parakeet then
    begin
      asr := TNativeAsrParakeet.Create(Args[0]);
      ConsoleWrite('model % loaded in % (CPU)', [asr.Model, timer.Stop]);
    end
    else
    begin
      native := TNativeAsrQwen3.Create(Args[0], '', 0, Weights);
      asr := native; // reference counted from here
      if Device = 'vulkan' then
      begin
        backend := TInferVulkanBackend.Create;
        native.Device := TQwen3Vulkan.Create(native.Decoder,
          TInferVulkanBackend(backend));
      end
      else if Device = 'cuda' then
      begin
        backend := TInferCudaBackend.Create;
        native.Device := TQwen3Cuda.Create(native.Decoder,
          TInferCudaBackend(backend));
      end;
      if Device = '' then
        ConsoleWrite('model % loaded in % (CPU, decoder in %)', [asr.Model,
          timer.Stop, INFER_DTYPE_NAME[Weights]])
      else
        ConsoleWrite('model % loaded in % (decoder in % on %)', [asr.Model,
          timer.Stop, INFER_DTYPE_NAME[Weights], Device]);
    end;
    asr.TranscribeWav(wav, opt, res);
  finally
    asr := nil; // the transcriber and its device before their backend
    backend.Free;
  end;
  for i := 0 to high(res.Pieces) do
    ConsoleWrite('[% - % s] %', [Sec(res.Pieces[i].StartSeconds),
      Sec(res.Pieces[i].EndSeconds), res.Pieces[i].Text]);
  ConsoleWrite('');
  ConsoleWrite(res.Text, ccWhite);
  ConsoleWrite('');
  ConsoleWrite('language %, % s of audio: encode % s, decode % s (% tokens, ' +
    '% tokens/s), real-time factor %', [res.Language, Sec(res.AudioSeconds),
    Sec(res.EncodeSeconds), Sec(res.DecodeSeconds), res.Tokens,
    Sec(res.Tokens / (res.DecodeSeconds + 1e-9)),
    Sec((res.EncodeSeconds + res.DecodeSeconds) / (res.AudioSeconds + 1e-9))]);
end;

begin
  try
    Run;
  except
    on E: Exception do
    begin
      ConsoleWrite('%: %', [E.ClassName, E.Message], ccLightRed);
      ExitCode := 1;
    end;
  end;
end.
