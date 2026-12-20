/// tests for the audio front ends of the speech recognition (docs/native-asr.md)
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - the gate: tests/data/infer-ref/asr-frontend, written by
//   tools/infer-ref/make_reference_asr.py with the feature extractors of
//   transformers 5.19 (Qwen3-ASR and Parakeet TDT) on synthetic signals
// - and tests/data/infer-ref/asr-audio: WAV files as soundfile writes and reads
//   them, tones and an impulse resampled by librosa (soxr_hq)
// - needs no model
unit test.infer.audio;

interface

{$I mormot.defines.inc}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.text,
  mormot.core.variants,
  mormot.core.test,
  mormot.ai.infer.audio,
  test.infer.ref;

type
  /// A1: the log-mel front ends, WAV decoding and resampling
  TTestInferAudio = class(TSynTestCase)
  protected
    fRef: TInferRefSet;
    fAudio: TInferRefSet;
    fQwenAsr: TInferRefSet;
    procedure Setup; override;
    procedure CleanUp; override;
    /// false (and a failure) when the front-end dataset is missing
    function Ready: boolean;
    /// false (and a failure) when the audio dataset is missing
    function AudioReady: boolean;
    /// aActual against the reference tensor aName, with a labelled message
    procedure CheckClose(aRef: TInferRefSet; aActual: PSingleArray;
      aCount: PtrInt; const aName: RawUtf8; aAtol, aRtol: double);
    /// a NeMo log-mel [frames, aMels] against aName, compared as mel power
    procedure CheckLogMel(const aActual: TSingleDynArray; aMels: PtrInt;
      const aName: RawUtf8);
    /// every value finite and at most aLimit in magnitude
    procedure CheckSmall(const aValues: TSingleDynArray; aLimit: double;
      const aLabel: RawUtf8);
    /// a WAV file from the chunks of pcm16-mono, rearranged
    function WavFrom(const aChunks: array of RawByteString): RawByteString;
    /// the fmt and data chunks of pcm16-mono, header included
    procedure WavChunks(out aFmt, aData: RawByteString);
    /// true when aWav is refused with EInferAudio
    function WavRefused(const aWav: RawByteString): boolean;
  published
    /// the Slaney filter banks of both front ends, and a recomputed bank
    procedure MelFilters;
    /// Qwen3-ASR: frames, valid frames and features of every signal
    procedure WhisperFeatures;
    /// Parakeet: frames, the log-mel and the normalised features
    procedure NemoFeatures;
    /// the shortest inputs: the reflect limit and zero or one valid frame
    procedure ShortInput;
    /// invalid configurations and input are refused
    procedure Errors;
    /// every WAV encoding decodes to exactly soundfile's samples
    procedure WavFiles;
    /// chunk layouts: odd chunks, streamed sizes, partial frames, damage
    procedure WavLayouts;
    /// our gain rule (the one docs/native-asr.md describes)
    procedure LimitPeak;
    /// the gain rule gives the bits of qwen-asr's float_range_normalize
    procedure LimitPeakQwenAsr;
    /// tones agree with soxr, a tone above Nyquist vanishes, an impulse stays
    procedure Resample;
    /// TInferResampler: any packet sizes give the samples of one InferResample
    // call, bit for bit (table and per-sample filters, up and down, a copy)
    procedure ResampleStream;
    /// the causal gain rule of a stream, also split across calls
    procedure LimitPeakRunning;
    /// TInferMelStream: any packet sizes give the frames of one LogMel, bit
    // for bit, each as soon as its window has arrived
    procedure MelStream;
  end;


implementation

// false for NaN and the infinities, by the exponent bits (no FPU compare,
// which x87 code gets wrong for NaN)
function Finite(aValue: double): boolean;
begin
  result := (PInt64(@aValue)^ shr 52) and $7ff <> $7ff;
end;

// aMax := the larger of aMax and aValue; NaN or infinity make it 1e300, so
// that no later finite value hides them
procedure KeepMax(var aMax: double; aValue: double);
begin
  if not Finite(aValue) then
    aMax := 1e300
  else if aValue > aMax then
    aMax := aValue;
end;

procedure TTestInferAudio.Setup;
var
  dir: TFileName;
begin
  dir := FindInferRefDir('asr-frontend');
  if dir <> '' then
    fRef := TInferRefSet.CreateFromFolder(dir);
  dir := FindInferRefDir('asr-audio');
  if dir <> '' then
    fAudio := TInferRefSet.CreateFromFolder(dir);
  dir := FindInferRefDir('asr-qwen-asr');
  if dir <> '' then
    fQwenAsr := TInferRefSet.CreateFromFolder(dir);
end;

procedure TTestInferAudio.CleanUp;
begin
  FreeAndNil(fRef);
  FreeAndNil(fAudio);
  FreeAndNil(fQwenAsr);
end;

function TTestInferAudio.Ready: boolean;
begin
  result := fRef <> nil;
  Check(result, 'tests/data/infer-ref/asr-frontend missing');
end;

function TTestInferAudio.AudioReady: boolean;
begin
  result := fAudio <> nil;
  Check(result, 'tests/data/infer-ref/asr-audio missing');
end;

procedure TTestInferAudio.CheckClose(aRef: TInferRefSet; aActual: PSingleArray;
  aCount: PtrInt; const aName: RawUtf8; aAtol, aRtol: double);
var
  ref: PSingleArray;
  n: PtrInt;
  c: TInferCompare;
begin
  ref := aRef.F32(aName, n);
  if not CheckUtf8(n = aCount, '% count % <> %', [aName, aCount, n]) then
    exit;
  c := InferCompare(aActual, ref, n, aAtol, aRtol);
  CheckUtf8(InferCompareOk(c), '% %', [aName, InferCompareText(c)]);
end;

procedure TTestInferAudio.CheckLogMel(const aActual: TSingleDynArray;
  aMels: PtrInt; const aName: RawUtf8);
var
  ref: PSingleArray;
  n, t, m, i, failed, worst: PtrInt;
  top, a, r, tol, excess, worstExcess: double;
begin
  // the reference computes the spectrum in float32: a bin far below the
  // loudest of its frame (down at the log guard, ~110 dB lower) carries the
  // rounding of the loud ones - its error is absolute in the power of the
  // frame, not relative to the bin; so compare exp(log-mel) with a tolerance
  // of 1e-6 of the frame's loudest bin (8 float32 epsilons) plus 1e-4 relative
  ref := fRef.F32(aName, n);
  if not CheckUtf8(n = length(aActual), '% count % <> %',
     [aName, length(aActual), n]) then
    exit;
  failed := 0;
  worst := 0;
  worstExcess := 0;
  for t := 0 to n div aMels - 1 do
  begin
    top := ref[t * aMels];
    for m := 1 to aMels - 1 do
      if ref[t * aMels + m] > top then
        top := ref[t * aMels + m];
    top := Exp(top);
    for m := 0 to aMels - 1 do
    begin
      i := t * aMels + m;
      if IsNonFiniteSingle(aActual[i]) then
      begin
        inc(failed);
        worst := i;
        worstExcess := 1e30;
        continue;
      end;
      a := Exp(aActual[i]);
      r := Exp(ref[i]);
      tol := 1e-6 * top + 1e-4 * r;
      excess := Abs(a - r) - tol;
      if excess > 0 then
      begin
        inc(failed);
        if excess / tol > worstExcess then
        begin
          worstExcess := excess / tol;
          worst := i;
        end;
      end;
    end;
  end;
  if failed = 0 then
    Check(true)
  else
    CheckUtf8(false, '% failed=% worst=% (% vs %)', [aName, failed, worst,
      aActual[worst], ref[worst]]);
end;

procedure TTestInferAudio.CheckSmall(const aValues: TSingleDynArray;
  aLimit: double; const aLabel: RawUtf8);
var
  j: PtrInt;
begin
  for j := 0 to length(aValues) - 1 do
    if IsNonFiniteSingle(aValues[j]) or (Abs(aValues[j]) > aLimit) then
    begin
      CheckUtf8(false, '% value % = %', [aLabel, j, aValues[j]]);
      exit;
    end;
  Check(true);
end;

procedure TTestInferAudio.MelFilters;
var
  cfg: TInferMelConfig;
  fe: TInferMelFrontEnd;
  f: TSingleDynArray;
  bank, again: TDoubleDynArray;
  k, m: PtrInt;
begin
  if not Ready then
    exit;
  // Qwen: transformers' mel_filter_bank, [bins, mels] as ours
  InferMelConfigQwen3Asr(cfg);
  fe := TInferMelFrontEnd.Create(cfg);
  try
    SetLength(f, length(fe.Filters));
    for k := 0 to length(f) - 1 do
      f[k] := fe.Filters[k];
    CheckClose(fRef, pointer(f), length(f), 'qwen/mel_filters', 1e-7, 1e-5);
  finally
    fe.Free;
  end;
  // Parakeet: librosa.filters.mel, [mels, bins] - the transpose
  InferMelConfigParakeet(cfg);
  fe := TInferMelFrontEnd.Create(cfg);
  try
    SetLength(f, length(fe.Filters));
    for k := 0 to fe.Bins - 1 do
      for m := 0 to cfg.MelBins - 1 do
        f[m * fe.Bins + k] := fe.Filters[k * cfg.MelBins + m];
    CheckClose(fRef, pointer(f), length(f), 'parakeet/mel_filters', 1e-7, 1e-5);
  finally
    fe.Free;
  end;
  // a bank computed into a variable that held a wider one: no stale weight
  bank := InferMelFilters(201, 64, 16000, 0, 8000);
  bank := InferMelFilters(201, 64, 16000, 0, 4000);
  again := InferMelFilters(201, 64, 16000, 0, 4000);
  Check((length(bank) = length(again)) and
    CompareMem(pointer(bank), pointer(again), length(bank) * SizeOf(double)),
    'recomputed bank');
end;

procedure TTestInferAudio.WhisperFeatures;
var
  cfg: TInferMelConfig;
  fe: TInferMelFrontEnd;
  cases: PDocVariantData;
  c: PDocVariantData;
  name: RawUtf8;
  wav: PSingleArray;
  n, i, frames, valid: PtrInt;
  feat: TSingleDynArray;
begin
  if not Ready then
    exit;
  InferMelConfigQwen3Asr(cfg);
  fe := TInferMelFrontEnd.Create(cfg);
  try
    cases := fRef.Manifest^.A['cases'];
    Check(cases^.Count = 5, 'cases');
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      name := c^.U['name'];
      wav := fRef.F32(name + '/wav', n);
      fe.Compute(wav, n, feat, frames, valid);
      CheckUtf8(valid = c^.I['qwen_valid_frames'], '% valid %', [name, valid]);
      CheckUtf8(frames = c^.I['qwen_frames'], '% frames %', [name, frames]);
      CheckClose(fRef, pointer(feat), length(feat), name + '/qwen/features',
        1e-4, 1e-4);
    end;
  finally
    fe.Free;
  end;
end;

procedure TTestInferAudio.NemoFeatures;
var
  cfg: TInferMelConfig;
  fe: TInferMelFrontEnd;
  cases: PDocVariantData;
  c: PDocVariantData;
  name: RawUtf8;
  wav: PSingleArray;
  n, i, frames, valid: PtrInt;
  feat, lm: TSingleDynArray;
begin
  if not Ready then
    exit;
  InferMelConfigParakeet(cfg);
  fe := TInferMelFrontEnd.Create(cfg);
  try
    cases := fRef.Manifest^.A['cases'];
    for i := 0 to cases^.Count - 1 do
    begin
      c := _Safe(cases^.Values[i]);
      name := c^.U['name'];
      wav := fRef.F32(name + '/wav', n);
      fe.ComputeLogMel(wav, n, lm, frames, valid);
      CheckUtf8(valid = c^.I['parakeet_valid_frames'], '% valid %', [name, valid]);
      CheckUtf8(frames = c^.I['parakeet_frames'], '% frames %', [name, frames]);
      CheckLogMel(lm, cfg.MelBins, name + '/parakeet/logmel');
      fe.Compute(wav, n, feat, frames, valid);
      if c^.B['parakeet_normalised_comparable'] then
        // the noise of the quiet bins (CheckLogMel) divided by the std of the
        // bin: up to ~1.3e-3 on the chirp
        CheckClose(fRef, pointer(feat), length(feat),
          name + '/parakeet/features', 3e-3, 1e-3)
      else
      begin
        // the reference divides float32 rounding noise by 1e-5 here (silence:
        // every frame of a bin equal); the exact answer is 0, ours carries
        // only the double rounding of the mean
        CheckUtf8(length(feat) = frames * cfg.MelBins, '% length %',
          [name, length(feat)]);
        CheckSmall(feat, 1e-6, name);
      end;
    end;
  finally
    fe.Free;
  end;
end;

procedure TTestInferAudio.ShortInput;
var
  cfg: TInferMelConfig;
  fe: TInferMelFrontEnd;
  x: TSingleDynArray;
  feat, lm: TSingleDynArray;
  i, m, frames, valid, lmFrames, lmValid: PtrInt;
  lo, hi, d, want, worst: double;
begin
  SetLength(x, 400);
  for i := 0 to length(x) - 1 do
    x[i] := Sin(i * 0.3) * 0.5;
  // Qwen without its minimum length: reflecting 200 samples needs 201
  InferMelConfigQwen3Asr(cfg);
  cfg.MinSamples := 0;
  fe := TInferMelFrontEnd.Create(cfg);
  try
    try
      fe.Compute(pointer(x), 200, feat, frames, valid);
      Check(false, '200 samples reflected');
    except
      on EInferAudio do
        Check(true);
    end;
    fe.Compute(pointer(x), 201, feat, frames, valid);
    CheckUtf8((valid = 1) and (frames = 100), '201: % of %', [valid, frames]);
    if CheckUtf8(length(feat) = 128 * 100, '201: % features', [length(feat)]) then
    begin
      CheckSmall(feat, 10, '201 samples, finite');
      // the one valid frame (column 0) carries the tone, spread over at most
      // 8 / 4 = 2 by the clamp; the 99 padding frames are zero
      lo := feat[0];
      hi := feat[0];
      worst := 0;
      for m := 0 to 127 do
      begin
        if feat[m * 100] < lo then
          lo := feat[m * 100];
        if feat[m * 100] > hi then
          hi := feat[m * 100];
        for i := 1 to 99 do
          KeepMax(worst, Abs(feat[m * 100 + i]));
      end;
      CheckUtf8((hi - lo > 0.5) and (hi - lo <= 2.0 + 1e-6), '201: frame spread % .. %',
        [lo, hi]);
      CheckUtf8(worst = 0, '201: padding %', [worst]);
    end;
  finally
    fe.Free;
  end;
  // Parakeet: 159 samples have no valid frame, 160 one, 320 two
  InferMelConfigParakeet(cfg);
  fe := TInferMelFrontEnd.Create(cfg);
  try
    fe.Compute(pointer(x), 159, feat, frames, valid);
    CheckUtf8((valid = 0) and (frames = 1), '159: % of %', [valid, frames]);
    CheckUtf8(length(feat) = 128, '159: % features', [length(feat)]);
    CheckSmall(feat, 0, '159 samples');
    fe.Compute(pointer(x), 160, feat, frames, valid);
    CheckUtf8((valid = 1) and (frames = 2), '160: % of %', [valid, frames]);
    CheckUtf8(length(feat) = 2 * 128, '160: % features', [length(feat)]);
    // one valid frame: std 0, so x - mean = 0
    CheckSmall(feat, 1e-6, '160 samples');
    fe.Compute(pointer(x), 320, feat, frames, valid);
    CheckUtf8((valid = 2) and (frames = 3), '320: % of %', [valid, frames]);
    // two valid frames a, b: (a - mean) / (std + 1e-5) with the sample std
    // |a - b| / sqrt(2), about +-0.7071 (n instead of n - 1 gives +-1); the
    // third frame is padding
    fe.ComputeLogMel(pointer(x), 320, lm, lmFrames, lmValid);
    if CheckUtf8((length(feat) = 3 * 128) and (length(lm) = 3 * 128) and
       (lmValid = 2), '320: % features, % log-mel', [length(feat), length(lm)]) then
    begin
      worst := 0;
      for m := 0 to 127 do
      begin
        d := lm[m] - lm[128 + m];
        want := 0.5 * d / (Abs(d) / Sqrt(2.0) + 1e-5);
        KeepMax(worst, Abs(feat[m] - want));
        KeepMax(worst, Abs(feat[128 + m] + want));
        KeepMax(worst, Abs(feat[256 + m]));
      end;
      CheckUtf8(worst < 1e-4, '320 samples: largest error %', [worst]);
    end;
  finally
    fe.Free;
  end;
end;

procedure TTestInferAudio.Errors;
var
  cfg: TInferMelConfig;
  fe: TInferMelFrontEnd;
  feat: TSingleDynArray;
  frames, valid: PtrInt;
  few: array[0..99] of single;

  procedure ResampleRefused(aFrom, aTo: integer; const aLabel: RawUtf8);
  begin
    FillCharFast(few, SizeOf(few), 0);
    try
      InferResample(@few, length(few), aFrom, aTo, feat);
      CheckUtf8(false, 'resampled: %', [aLabel]);
    except
      on EInferAudio do
        Check(true);
    end;
  end;

  procedure Refused(const aLabel: RawUtf8);
  begin
    try
      TInferMelFrontEnd.Create(cfg).Free;
      CheckUtf8(false, 'accepted: %', [aLabel]);
    except
      on EInferAudio do
        Check(true);
    end;
  end;

begin
  InferMelConfigQwen3Asr(cfg);
  cfg.WindowSize := cfg.FftSize + 1;
  Refused('window larger than the FFT');
  InferMelConfigQwen3Asr(cfg);
  cfg.FftSize := 401;
  Refused('odd FFT');
  InferMelConfigQwen3Asr(cfg);
  cfg.FftSize := INFER_AUDIO_MAX_FFT + 2;
  Refused('FFT too large');
  InferMelConfigQwen3Asr(cfg);
  cfg.MelBins := INFER_AUDIO_MAX_MELS + 1;
  Refused('too many mel filters');
  InferMelConfigQwen3Asr(cfg);
  cfg.FMax := 9000;
  Refused('fmax above Nyquist');
  InferMelConfigQwen3Asr(cfg);
  cfg.FramesMultiple := INFER_AUDIO_MAX_FRAMES_MULTIPLE + 1;
  Refused('frames multiple too large');
  // the resampler: invalid rates, a reduction beyond 64:1, no input
  ResampleRefused(0, 16000, 'rate 0');
  ResampleRefused(16000, -1, 'negative rate');
  ResampleRefused(16000 * 65, 16000, '65:1');
  InferResample(nil, 0, 48000, 16000, feat);
  CheckUtf8(length(feat) = 0, 'no input: % samples', [length(feat)]);
  // reflect padding needs more samples than half an FFT
  InferMelConfigQwen3Asr(cfg);
  cfg.MinSamples := 0;
  fe := TInferMelFrontEnd.Create(cfg);
  try
    FillCharFast(few, SizeOf(few), 0);
    try
      fe.Compute(@few, length(few), feat, frames, valid);
      Check(false, 'too few samples to reflect');
    except
      on EInferAudio do
        Check(true);
    end;
    try
      fe.Compute(nil, 0, feat, frames, valid);
      Check(false, 'no samples');
    except
      on EInferAudio do
        Check(true);
    end;
  finally
    fe.Free;
  end;
end;

procedure TTestInferAudio.WavFiles;
var
  list: PDocVariantData;
  w: PDocVariantData;
  i, n: PtrInt;
  name: RawUtf8;
  data: PByteArray;
  got: TSingleDynArray;
  rate, channels: integer;
begin
  if not AudioReady then
    exit;
  list := fAudio.Manifest^.A['wav'];
  Check(list^.Count = 11, 'wav cases');
  for i := 0 to list^.Count - 1 do
  begin
    w := _Safe(list^.Values[i]);
    name := w^.U['name'];
    data := fAudio.U8('wav/' + name + '/file', n);
    InferWavDecode(data, n, got, rate, channels);
    CheckUtf8(rate = 16000, '% rate %', [name, rate]);
    CheckUtf8(channels = w^.I['channels'], '% channels %', [name, channels]);
    // the same arithmetic in double, then one rounding to single: exact
    CheckClose(fAudio, pointer(got), length(got), 'wav/' + name + '/mono', 0, 0);
  end;
end;

procedure TTestInferAudio.WavChunks(out aFmt, aData: RawByteString);
var
  data: PByteArray;
  n: PtrInt;
  all: RawByteString;
begin
  data := fAudio.U8('wav/pcm16-mono/file', n);
  FastSetRawByteString(all, data, n);
  // libsndfile writes PCM16 as RIFF header, 'fmt ' of 16 bytes, 'data'
  Check(copy(all, 13, 4) = 'fmt ', 'fmt at 12');
  Check(copy(all, 37, 4) = 'data', 'data at 36');
  aFmt := copy(all, 13, 24);
  aData := copy(all, 37, MaxInt);
end;

function TTestInferAudio.WavFrom(const aChunks: array of RawByteString): RawByteString;
var
  i: PtrInt;
begin
  result := 'RIFF'#0#0#0#0'WAVE'; // the RIFF size is not looked at
  for i := 0 to high(aChunks) do
    result := result + aChunks[i];
end;

function TTestInferAudio.WavRefused(const aWav: RawByteString): boolean;
var
  got: TSingleDynArray;
  rate, channels: integer;
begin
  result := false;
  try
    InferWavDecode(pointer(aWav), length(aWav), got, rate, channels);
  except
    on EInferAudio do
      result := true;
  end;
end;

procedure TTestInferAudio.WavLayouts;
var
  fmt, dat, wav, s: RawByteString;
  mono: PSingleArray;
  n: PtrInt;
  got: TSingleDynArray;
  rate, channels: integer;
begin
  if not AudioReady then
    exit;
  WavChunks(fmt, dat);
  mono := fAudio.F32('wav/pcm16-mono/mono', n);
  // an odd-sized chunk (padded to even) before fmt
  wav := WavFrom(['LIST'#3#0#0#0'abc'#0, fmt, dat]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  Check((length(got) = n) and CompareMem(pointer(got), mono, n * 4), 'odd chunk');
  // a streamed data chunk: size 0xFFFFFFFF means up to the end of the file
  s := dat;
  s[5] := #$ff;
  s[6] := #$ff;
  s[7] := #$ff;
  s[8] := #$ff;
  wav := WavFrom([fmt, s]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  Check((length(got) = n) and CompareMem(pointer(got), mono, n * 4), 'streamed');
  // a partial last frame is dropped
  wav := WavFrom([fmt, copy(dat, 1, length(dat) - 1)]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  CheckUtf8(length(got) = n - 1, 'partial frame: %', [length(got)]);
  // damage
  wav := WavFrom([fmt, dat]);
  wav[1] := 'X';
  Check(WavRefused(wav), 'no RIFF');
  Check(WavRefused(''), 'empty');
  Check(WavRefused(WavFrom([dat])), 'no fmt');
  Check(WavRefused(WavFrom([fmt])), 'no data');
  s := fmt;
  s[23] := #12; // 12 bits per sample
  Check(WavRefused(WavFrom([s, dat])), '12 bits');
  // a fmt chunk of 14 bytes: the chunk after it starts with 16, 0 - read as
  // the bits per sample, it would make a valid PCM16 layout
  s := copy(fmt, 1, 22);
  s[5] := #14;
  Check(WavRefused(WavFrom([s, #16#0'xx'#0#0#0#0, dat])), 'fmt of 14 bytes');
  // WAVE_FORMAT_EXTENSIBLE with only the 16 bytes of the plain format: the
  // samples behind it must not be read as the SubFormat
  // (the first sample 1: read as the SubFormat tag it would say PCM)
  s := fmt;
  s[9] := #$fe;
  s[10] := #$ff;
  wav := dat;
  wav[9] := #1;
  wav[10] := #0;
  Check(WavRefused(WavFrom([s, wav])), 'short extensible');
  // a full extensible chunk with a foreign SubFormat GUID
  s := fmt;
  s[5] := #40;
  s[9] := #$fe;
  s[10] := #$ff;
  s := s + #22#0#16#0#4#0#0#0 + #1#0 + #0#0#0#0#$10#0#$80#0#0#$aa#0#$38#$9b#$72;
  Check(WavRefused(WavFrom([s, dat])), 'foreign SubFormat');
  s[length(s)] := #$71; // the PCM GUID: accepted
  wav := WavFrom([s, dat]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  Check((length(got) = n) and CompareMem(pointer(got), mono, n * 4), 'extensible');
  // cbSize 23 claims a byte the 40-byte chunk does not have
  s[25] := #23;
  Check(WavRefused(WavFrom([s, dat])), 'cbSize beyond the chunk');
  s[25] := #21;
  Check(WavRefused(WavFrom([s, dat])), 'cbSize below 22');
  // float samples: 1.0 and 0.5 decode, NaN and infinity are refused (hex: a
  // literal with bytes from $80 is a UnicodeString on Delphi 2009+)
  s := HexToBin('666d7420' + '10000000' + '0300' + '0100' + '803e0000' + '00fa0000' +
    '0400' + '2000'); // fmt: IEEE float, mono, 16 kHz, 32 bits
  wav := WavFrom([s, HexToBin('64617461' + '08000000' + '0000803f' + '0000003f')]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  Check((rate = 16000) and (length(got) = 2) and (got[0] = 1) and (got[1] = 0.5),
    'float32');
  Check(WavRefused(WavFrom([s, HexToBin('64617461' + '08000000' + '0000803f' +
    '0000c07f')])), 'float32 NaN');
  Check(WavRefused(WavFrom([s, HexToBin('64617461' + '08000000' + '000080ff' +
    '0000003f')])), 'float32 -infinity');
  s := HexToBin('666d7420' + '10000000' + '0300' + '0100' + '803e0000' + '00f40100' +
    '0800' + '4000'); // the same with 64 bits
  wav := WavFrom([s, HexToBin('64617461' + '08000000' + '000000000000f03f')]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  Check((rate = 16000) and (length(got) = 1) and (got[0] = 1), 'float64');
  Check(WavRefused(WavFrom([s, HexToBin('64617461' + '08000000' +
    '000000000000f87f')])), 'float64 NaN');
  Check(WavRefused(WavFrom([s, HexToBin('64617461' + '08000000' +
    '000000000000f07f')])), 'float64 infinity');
  // finite, but beyond the single range: 1e100 and -1e39 refused, 3e38 kept
  Check(WavRefused(WavFrom([s, HexToBin('64617461' + '08000000' +
    '7dc39425ad49b254')])), 'float64 1e100');
  Check(WavRefused(WavFrom([s, HexToBin('64617461' + '08000000' +
    '1d4a9cf4878207c8')])), 'float64 -1e39');
  wav := WavFrom([s, HexToBin('64617461' + '08000000' + '8af221bf3c36ec47')]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  Check((length(got) = 1) and (Abs(got[0] - 3e38) < 1e32), 'float64 3e38');
  // four channels 1e308, 1e308, -1e308, -1e308: their mean 0, no overflow
  s := HexToBin('666d7420' + '10000000' + '0300' + '0400' + '803e0000' + '00d00700' +
    '2000' + '4000');
  wav := WavFrom([s, HexToBin('64617461' + '20000000' + 'a0c8eb85f3cce17f' +
    'a0c8eb85f3cce17f' + 'a0c8eb85f3cce1ff' + 'a0c8eb85f3cce1ff')]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  Check((channels = 4) and (length(got) = 1) and (got[0] = 0), 'float64 mix');
  // three channels x, 4x, -5x with x = 2^200: their mean exactly 0
  s := HexToBin('666d7420' + '10000000' + '0300' + '0300' + '803e0000' + '00dc0500' +
    '1800' + '4000');
  wav := WavFrom([s, HexToBin('64617461' + '18000000' + '000000000000704c' +
    '000000000000904c' + '00000000000094cc')]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  Check((channels = 3) and (length(got) = 1) and (got[0] = 0), 'float64 mix 3');
  // 75 float32 channels at the largest single: the mean is that single
  s := HexToBin('666d7420' + '10000000' + '0300' + '4b00' + '803e0000' + '003e4900' +
    '2c01' + '2000');
  dat := '';
  for n := 1 to 75 do
    dat := dat + HexToBin('ffff7f7f');
  wav := WavFrom([s, HexToBin('64617461' + '2c010000') + dat]);
  InferWavDecode(pointer(wav), length(wav), got, rate, channels);
  // by its bits: under x87 the literal would be an extended, not this single
  Check((channels = 75) and (length(got) = 1) and
    (PCardinal(@got[0])^ = $7f7fffff), 'float32 mix 75');
end;

procedure TTestInferAudio.LimitPeak;
var
  v: array[0..3] of single;
begin
  // quiet audio stays as it is
  v[0] := 0.25;
  v[1] := -0.5;
  v[2] := 0;
  v[3] := 0.125;
  InferAudioLimitPeak(@v, 4);
  Check((v[0] = 0.25) and (v[1] = -0.5) and (v[3] = 0.125), 'quiet unchanged');
  // a peak above 1 scales everything down
  v[0] := 2;
  v[1] := -1;
  v[2] := 0.5;
  v[3] := -4;
  InferAudioLimitPeak(@v, 4);
  Check((v[0] = 0.5) and (v[1] = -0.25) and (v[2] = 0.125) and (v[3] = -1),
    'peak 4 scaled');
  InferAudioLimitPeak(nil, 0);
end;

procedure TTestInferAudio.LimitPeakQwenAsr;
var
  list: PDocVariantData;
  name: RawUtf8;
  x, y: PSingleArray;
  i, j, n, m, bad: PtrInt;
  got: TSingleDynArray;
begin
  if not CheckUtf8(fQwenAsr <> nil, 'tests/data/infer-ref/asr-qwen-asr missing',
     []) then
    exit;
  list := fQwenAsr.Manifest^.A['gain_cases'];
  Check(list^.Count = 9, 'gain cases');
  for i := 0 to list^.Count - 1 do
  begin
    name := VariantToUtf8(list^.Values[i]);
    x := fQwenAsr.F32(FormatUtf8('gain/%/in', [name]), n);
    y := fQwenAsr.F32(FormatUtf8('gain/%/out', [name]), m);
    if not CheckUtf8(n = m, '% lengths', [name]) then
      continue;
    SetLength(got, n);
    MoveFast(x^, pointer(got)^, n * SizeOf(single));
    InferAudioLimitPeak(pointer(got), n);
    // bit for bit: the same float32 division and clipping
    bad := -1;
    for j := 0 to n - 1 do
      if PCardinal(@got[j])^ <> PCardinal(@y[j])^ then
      begin
        bad := j;
        break;
      end;
    CheckUtf8(bad < 0, '% differs at %', [name, bad]);
  end;
end;

procedure TTestInferAudio.Resample;
const
  EDGE = 80; // output samples at both ends where the filters differ most
  EDGE_TOL = 0.15; // measured 2026-12-07: up to 0.084 (22.05 kHz, last sample)
var
  list: PDocVariantData;
  r: PDocVariantData;
  i, n, m, best: PtrInt;
  rate: integer;
  x, y: PSingleArray;
  got, big: TSingleDynArray;
  energy, tol, diff, worstEdge: double;
  c: TInferCompare;
  bits: cardinal;
  held: integer;
begin
  if not AudioReady then
    exit;
  worstEdge := 0;
  list := fAudio.Manifest^.A['resample'];
  Check(list^.Count = 6, 'resample cases');
  for i := 0 to list^.Count - 1 do
  begin
    r := _Safe(list^.Values[i]);
    rate := r^.I['rate'];
    x := fAudio.F32(FormatUtf8('resample/%/in', [rate]), n);
    y := fAudio.F32(FormatUtf8('resample/%/out', [rate]), m);
    InferResample(x, n, rate, 16000, got);
    if not CheckUtf8(length(got) = m, '% Hz: % samples <> %',
       [rate, length(got), m]) then
      continue;
    // measured 2026-12-07 away from the ends: down to 16 kHz <= 3.6e-6 (the
    // per-sample path of 44101 Hz too), up from 8 and 11.025 kHz <= 4.4e-4; the
    // tones alone cannot tell a missing filter (picking every third sample of
    // 48 kHz is off by 5.5e-6 only): that is what the alias case is for
    if rate > 16000 then
      tol := 1e-5
    else
      tol := 5e-4;
    c := InferCompare(@got[EDGE], @y[EDGE], m - 2 * EDGE, tol, 0);
    CheckUtf8(InferCompareOk(c), '% Hz %', [rate, InferCompareText(c)]);
    // the ends: both resamplers see zeros (ours) or their own padding beyond
    // the signal, so they differ there - but a lost end is far off
    diff := 0;
    for best := 0 to EDGE - 1 do
    begin
      KeepMax(diff, Abs(got[best] - y[best]));
      KeepMax(diff, Abs(got[m - 1 - best] - y[m - 1 - best]));
    end;
    CheckUtf8(diff < EDGE_TOL, '% Hz: the ends differ by %', [rate, diff]);
    KeepMax(worstEdge, diff);
  end;
  AddConsole(FormatString('resampling: the ends differ by up to %', [worstEdge]));
  // a tone above the output Nyquist frequency must vanish, not fold down
  x := fAudio.F32('resample/alias/in', n);
  InferResample(x, n, 48000, 16000, got);
  energy := 0;
  for i := EDGE to length(got) - EDGE - 1 do
    energy := energy + Sqr(got[i]);
  energy := Sqrt(energy / (length(got) - 2 * EDGE));
  CheckUtf8(energy < 1e-3, 'alias rms %', [energy]);
  // an impulse keeps its position: 2400 at 48 kHz is 800 at 16 kHz
  x := fAudio.F32('resample/impulse/in', n);
  InferResample(x, n, 48000, 16000, got);
  best := 0;
  for i := 1 to length(got) - 1 do
    if got[i] > got[best] then
      best := i;
  CheckUtf8(best = 800, 'impulse peak at %', [best]);
  // the same rate copies every sample
  InferResample(x, n, 16000, 16000, got);
  Check((length(got) = n) and CompareMem(pointer(got), x, n * 4), 'same rate');
  // full scale of single: the filter overshoots, the result is held at the
  // largest single instead of becoming infinite (or trapping)
  SetLength(big, 4);
  bits := $7f7fffff;
  big[0] := PSingle(@bits)^;
  big[1] := big[0];
  big[2] := -big[0];
  big[3] := -big[0];
  InferResample(pointer(big), 4, 8000, 16000, got);
  held := 0;
  for i := 0 to high(got) do
    if PCardinal(@got[i])^ and $7fffffff = $7f7fffff then
      inc(held)
    else
      Check(PCardinal(@got[i])^ and $7f800000 <> $7f800000, 'finite');
  CheckUtf8((length(got) = 8) and (held > 0), '% of % held at the edge',
    [held, length(got)]);
  // with the sign of the overshoot: up after the positive step, down after
  // the negative one
  Check((length(got) = 8) and (PCardinal(@got[1])^ = $7f7fffff) and
    (PCardinal(@got[5])^ = $ff7fffff),
    'held with its sign');
end;


// a reproducible pseudo-random sequence (the numbers of Numerical Recipes)
function NextSeed(var aSeed: cardinal): cardinal;
begin
  // in Int64, so that no overflow check fires
  aSeed := cardinal((Int64(aSeed) * 1664525 + 1013904223) and $ffffffff);
  result := aSeed;
end;

procedure TTestInferAudio.ResampleStream;
const
  RATES: array[0..5] of integer = (16000, 44100, 48000, 8000, 22050, 44099);
  SIZES: array[0..7] of integer = (1, 159, 160, 161, 1279, 1281, 100000, 0);
var
  rs: TInferResampler;
  x, whole, got: TSingleDynArray;
  r, m, n, i, pos, cnt, gotCount, extra, prefix, sum, lower, late, lag: PtrInt;
  seed: cardinal;
  refused: boolean;

  // true when aCall raised EInferAudio: 0 nil samples, 1 a negative output
  // count, 2 a count past the output, 3 samples inside the output
  function ArgRefused(aCall: integer): boolean;
  var
    t: TInferResampler;
    o: TSingleDynArray;
    c: PtrInt;
  begin
    result := false;
    t := TInferResampler.Create(48000, 16000);
    try
      SetLength(o, 10);
      c := 0;
      try
        case aCall of
          0:
            t.Feed(nil, 5, o, c);
          1:
            begin
              c := -1;
              t.Feed(pointer(x), 5, o, c);
            end;
          2:
            begin
              c := 11;
              t.Finish(o, c);
            end;
        else
          t.Feed(@o[2], 5, o, c);
        end;
      except
        on EInferAudio do
          result := true;
      end;
    finally
      t.Free;
    end;
  end;

begin
  seed := 12345;
  for r := 0 to high(RATES) do
  begin
    // noise with impulses on the borders of the fixed packet sizes; 44099 Hz
    // has no polyphase table (every weight computed): shorter
    if RATES[r] = 44099 then
      n := RATES[r] div 4 + 37
    else
      n := RATES[r] + 37;
    SetLength(x, n);
    for i := 0 to n - 1 do
      x[i] := (NextSeed(seed) / 4294967296.0 - 0.5) * 0.8;
    for i := 0 to n - 1 do
      if (i mod 159 = 0) or (i mod 160 = 0) or (i mod 161 = 0) or
         (i mod 1279 = 0) or (i mod 1281 = 0) then
        x[i] := 0.9;
    InferResample(pointer(x), n, RATES[r], 16000, whole);
    // an output waits for the half filter after its position: 32 / 0.94
    // periods of the lower rate, and one input sample
    lower := RATES[r];
    if lower > 16000 then
      lower := 16000;
    lag := (16000 * 36 + lower - 1) div lower + 2;
    for m := 0 to high(SIZES) do
    begin
      rs := TInferResampler.Create(RATES[r], 16000);
      try
        // one layout appends to an output that holds samples already
        got := nil;
        prefix := 0;
        if SIZES[m] = 1279 then
        begin
          prefix := 3;
          SetLength(got, prefix);
          for i := 0 to prefix - 1 do
            got[i] := 7;
        end;
        gotCount := prefix;
        pos := 0;
        sum := 0;
        late := 0;
        while pos < n do
        begin
          cnt := SIZES[m];
          if cnt = 0 then
            cnt := NextSeed(seed) mod 3000 + 1; // random sizes
          if cnt > n - pos then
            cnt := n - pos;
          inc(sum, rs.Feed(@x[pos], cnt, got, gotCount));
          inc(pos, cnt);
          // given as soon as the input has arrived, not only at Finish
          if gotCount - prefix < (Int64(pos) * 16000) div RATES[r] - lag then
            inc(late);
        end;
        Check((late = 0) and (sum = gotCount - prefix) and
          (rs.Given = gotCount - prefix), 'given while fed');
        inc(sum, rs.Finish(got, gotCount));
        extra := rs.Finish(got, gotCount); // a second Finish gives nothing
        CheckUtf8((gotCount - prefix = length(whole)) and (extra = 0) and
          (sum = gotCount - prefix) and ((prefix = 0) or (got[0] = 7)) and
          ((gotCount = prefix) or CompareMem(@got[prefix], pointer(whole),
            (gotCount - prefix) * SizeOf(single))),
          '% Hz in packets of %: % samples <> %, % late',
          [RATES[r], SIZES[m], gotCount - prefix, length(whole), late]);
        Check(rs.Received = n, 'received');
        refused := false;
        try
          rs.Feed(pointer(x), 1, got, gotCount);
        except
          on EInferAudio do
            refused := true;
        end;
        Check(refused, 'Feed after Finish');
      finally
        rs.Free;
      end;
    end;
  end;
  // the arguments refused
  Check(ArgRefused(0) and ArgRefused(1) and ArgRefused(2) and ArgRefused(3),
    'arguments');
  // no input at all, and empty packets
  rs := TInferResampler.Create(48000, 16000);
  try
    got := nil;
    gotCount := 0;
    Check(rs.Feed(nil, 0, got, gotCount) = 0, 'empty packet');
    Check((rs.Finish(got, gotCount) = 0) and (gotCount = 0), 'no input');
  finally
    rs.Free;
  end;
end;

type
  // reaches the protected LogMel
  TMelAccess = class(TInferMelFrontEnd);

procedure TTestInferAudio.MelStream;
const
  LENGTHS: array[0..7] of integer = (1, 159, 160, 199, 200, 455, 16037, 4801);
  SIZES: array[0..5] of integer = (1, 160, 161, 1000, 100000, 0);
var
  cfg: TInferMelConfig;
  fe: TInferMelFrontEnd;
  ms: TInferMelStream;
  x: TSingleDynArray;
  ref: TDoubleDynArray;
  frames, valid, l, m, d, n, i, pos, cnt, checked, reach, expect, bad, f,
    variant: PtrInt;
  seed: cardinal;
  refused: boolean;

  // true when the front end of cfg is refused by the stream
  function StreamRefused: boolean;
  var
    e: TInferMelFrontEnd;
  begin
    result := false;
    e := TInferMelFrontEnd.Create(cfg);
    try
      try
        TInferMelStream.Create(e).Free;
      except
        on EInferAudio do
          result := true;
      end;
    finally
      e.Free;
    end;
  end;

begin
  seed := 777;
  // Parakeet, then without pre-emphasis and with the window as long as the
  // DFT (its first and last weight not zero)
  for variant := 0 to 2 do
  begin
  InferMelConfigParakeet(cfg);
  if variant = 1 then
    cfg.Preemphasis := 0
  else if variant = 2 then
  begin
    cfg.WindowSize := cfg.FftSize;
    cfg.PeriodicWindow := true;
  end;
  fe := TInferMelFrontEnd.Create(cfg);
  try
    // frame t reads up to sample t * Hop + reach
    reach := TMelAccess(fe).fWinLast - cfg.FftSize div 2;
    for l := 0 to high(LENGTHS) do
    begin
      n := LENGTHS[l];
      SetLength(x, n);
      for i := 0 to n - 1 do
        x[i] := (NextSeed(seed) / 4294967296.0 - 0.5) * 0.8;
      TMelAccess(fe).LogMel(pointer(x), n, ref, frames, valid);
      for m := 0 to high(SIZES) do
        for d := 0 to 2 do // 1: drop every frame once compared; 2: all but 3
        begin
          ms := TInferMelStream.Create(fe);
          try
            pos := 0;
            checked := 0;
            bad := 0;
            while pos < n do
            begin
              cnt := SIZES[m];
              if cnt = 0 then
                cnt := NextSeed(seed) mod 700 + 1; // random sizes
              if cnt > n - pos then
                cnt := n - pos;
              ms.Feed(@x[pos], cnt);
              inc(pos, cnt);
              // each frame as soon as its window has arrived, no later
              if pos > reach then
                expect := (pos - reach - 1) div cfg.Hop + 1
              else
                expect := 0;
              if ms.Frames <> expect then
                inc(bad);
              while checked < ms.Frames do
              begin
                if not CompareMem(ms.Row(checked), @ref[checked * cfg.MelBins],
                     cfg.MelBins * SizeOf(double)) then
                  inc(bad);
                inc(checked);
              end;
              if d = 1 then
                ms.Drop(ms.Frames)
              else if d = 2 then
              begin
                // the frames kept move to the front: still those of LogMel
                ms.Drop(ms.Frames - 3);
                for f := ms.FirstFrame to ms.Frames - 1 do
                  if not CompareMem(ms.Row(f), @ref[f * cfg.MelBins],
                       cfg.MelBins * SizeOf(double)) then
                    inc(bad);
                ms.Drop(ms.FirstFrame - 1); // nothing: before the first
              end;
            end;
            ms.Finish;
            ms.Finish; // a second Finish does nothing
            while checked < ms.Frames do
            begin
              if not CompareMem(ms.Row(checked), @ref[checked * cfg.MelBins],
                   cfg.MelBins * SizeOf(double)) then
                inc(bad);
              inc(checked);
            end;
            CheckUtf8((bad = 0) and (ms.Frames = frames) and
              (ms.Valid = valid) and (ms.Received = n),
              '% samples in packets of % (drop %): % bad, % frames <> %',
              [n, SIZES[m], d, bad, ms.Frames, frames]);
            refused := false;
            try
              ms.Feed(pointer(x), 1);
            except
              on EInferAudio do
                refused := true;
            end;
            Check(refused, 'Feed after Finish');
            refused := false;
            try
              if ms.FirstFrame > 0 then
                ms.Row(ms.FirstFrame - 1) // dropped
              else
                ms.Row(ms.Frames);
            except
              on EInferAudio do
                refused := true;
            end;
            Check(refused, 'Row outside');
          finally
            ms.Free;
          end;
        end;
    end;
    // no samples at all
    ms := TInferMelStream.Create(fe);
    try
      ms.Feed(nil, 0);
      refused := false;
      try
        ms.Finish;
      except
        on EInferAudio do
          refused := true;
      end;
      Check(refused and (ms.Frames = 0), 'no samples');
    finally
      ms.Free;
    end;
  finally
    fe.Free;
  end;
  end;
  // the Whisper front end, reflect padding and a minimum length are refused
  InferMelConfigQwen3Asr(cfg);
  Check(StreamRefused, 'Whisper style');
  InferMelConfigParakeet(cfg);
  cfg.ReflectPad := true;
  Check(StreamRefused, 'reflect padding');
  InferMelConfigParakeet(cfg);
  cfg.MinSamples := 16000;
  Check(StreamRefused, 'a minimum length');
end;

procedure TTestInferAudio.LimitPeakRunning;
var
  v, w, step, up: TSingleDynArray;
  peak, top: single;
  i: PtrInt;
begin
  // quiet audio stays as it is, as with InferAudioLimitPeak
  SetLength(v, 4);
  v[0] := 0.25;
  v[1] := -0.5;
  v[2] := 1;
  v[3] := -1;
  peak := 0;
  InferAudioLimitPeakRunning(pointer(v), 4, peak);
  Check((v[0] = 0.25) and (v[1] = -0.5) and (v[2] = 1) and (v[3] = -1) and
    (peak = 1), 'quiet unchanged');
  // a late peak: earlier samples stay, later ones are divided by the peak so far
  SetLength(v, 6);
  v[0] := 0.5;
  v[1] := -0.25;
  v[2] := 2;
  v[3] := 1;
  v[4] := -4;
  v[5] := 0.5;
  w := copy(v);
  peak := 0;
  InferAudioLimitPeakRunning(pointer(v), 6, peak);
  Check((v[0] = 0.5) and (v[1] = -0.25) and (v[2] = 1) and (v[3] = 0.5) and
    (v[4] = -1) and (v[5] = 0.125) and (peak = 4), 'late peak');
  // split across calls: the same
  peak := 0;
  for i := 0 to 5 do
    InferAudioLimitPeakRunning(@w[i], 1, peak);
  Check(CompareMem(pointer(v), pointer(w), 6 * SizeOf(single)), 'split');
  // input within +-1 can still pass 1 after resampling: a step from 0 to 1 at
  // 48 kHz overshoots at 16 kHz (the case docs/native-asr-live.md names)
  SetLength(step, 4800);
  for i := 2400 to 4799 do
    step[i] := 1;
  InferResample(pointer(step), length(step), 48000, 16000, up);
  top := 0;
  for i := 0 to high(up) do
    if up[i] > top then
      top := up[i];
  CheckUtf8((top > 1.08) and (top < 1.1), 'step overshoot %', [top]);
end;

end.
