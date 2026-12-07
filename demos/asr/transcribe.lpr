// LandrixAI - local speech recognition from a WAV file (docs/native-asr.md)
// - runs Qwen3-ASR on the native engine through IAsrTranscriber
//   (TNativeAsrQwen3): no foreign library, no network
//
//   usage: transcribe <model folder> <file.wav> [language] [context] [piece seconds]
//   - model folder: the Hugging Face checkpoint Qwen/Qwen3-ASR-0.6B-hf
//     (config.json, model.safetensors, tokenizer.json, tokenizer_config.json)
//   - language: a code or name ('de', 'German'); '' or 'auto' lets the model
//     detect it
//   - context: words and names to expect, given to the model as its context
//   - piece seconds: the longest piece of long audio (default 30)
//   e.g.   transcribe vendor/models/Qwen3-ASR-0.6B-hf tests/data/asr/de_long.wav de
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
  mormot.ai.asr,
  mormot.ai.asr.native;

// a number with two decimals
function Sec(aValue: double): RawUtf8;
begin
  result := StringToUtf8(FormatFloat('0.00', aValue));
end;

procedure Run;
var
  asr: IAsrTranscriber;
  opt: TAsrOptions;
  res: TAsrResult;
  timer: TPrecisionTimer;
  wav: RawByteString;
  arg: RawUtf8;
  i: PtrInt;
  err, dots: integer;
begin
  if ParamCount < 2 then
  begin
    ConsoleWrite('usage: transcribe <model folder> <file.wav> [language] ' +
      '[context] [piece seconds]');
    ExitCode := 2;
    exit;
  end;
  AsrOptionsInit(opt);
  if (ParamCount >= 3) and not SameText(ParamStr(3), 'auto') then
    opt.Language := StringToUtf8(ParamStr(3));
  if ParamCount >= 4 then
    opt.Context := StringToUtf8(ParamStr(4));
  if ParamCount >= 5 then
  begin
    arg := StringToUtf8(ParamStr(5));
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
  wav := StringFromFile(ParamStr(2));
  if wav = '' then
  begin
    ConsoleWrite('cannot read %', [ParamStr(2)], ccLightRed);
    ExitCode := 1;
    exit;
  end;
  timer.Start;
  asr := TNativeAsrQwen3.Create(ParamStr(1));
  ConsoleWrite('model % loaded in %', [asr.Model, timer.Stop]);
  asr.TranscribeWav(wav, opt, res);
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
