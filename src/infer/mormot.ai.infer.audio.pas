/// native inference engine - audio front ends of the speech recognition models
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - log-mel features as the reference feature extractors of transformers 5.19
//   compute them (docs/native-asr.md): Qwen3ASRFeatureExtractor (the log-mel of
//   Whisper large-v3: periodic Hann, reflect padding, log10, clamp to max - 8,
//   (x + 4) / 4) and ParakeetFeatureExtractor (the log-mel of NeMo:
//   pre-emphasis, symmetric Hann centred in the FFT, zero padding, natural log
//   with an additive guard, per-feature normalisation over the valid frames)
// - WAV decoding as libsndfile reads the samples, and a resampler checked
//   against librosa.resample (soxr_hq) on band-limited signals
// - the spectrum is a plain DFT from cosine and sine tables, accumulated in
//   double: the frames are short (400 and 512 points), and double keeps the
//   quiet bins close to the float32 FFT of the reference
// - the mel filters follow the Slaney scale and norm, in double
unit mormot.ai.infer.audio;

{
  *****************************************************************************

    - TInferMelConfig: the settings of a log-mel front end, and the two presets
    - InferMelFilters: the triangular Slaney mel filter bank
    - TInferMelFrontEnd: samples to log-mel features
    - InferWavDecode / InferWavLoad: RIFF/WAVE files to mono samples
    - InferAudioLimitPeak: the input gain rule
    - InferResample: band-limited resampling (windowed sinc, polyphase)
    - TInferResampler / InferAudioLimitPeakRunning: the same for a stream

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

{$ifndef FPC}{$ifdef CPUX64}
  {$EXCESSPRECISION OFF} // single expressions in single, as FPC computes them
{$endif}{$endif}

uses
  sysutils,
  mormot.core.base,
  mormot.core.os,
  mormot.core.text;

const
  /// the largest FFT a front end accepts: its cosine and sine tables hold
  // (FftSize div 2 + 1) * FftSize doubles each, 16 MiB at this size
  INFER_AUDIO_MAX_FFT = 2048;
  /// the largest number of mel filters a front end accepts
  INFER_AUDIO_MAX_MELS = 1024;
  /// the largest FramesMultiple a front end accepts
  INFER_AUDIO_MAX_FRAMES_MULTIPLE = 65536;

type
  /// raised on an invalid front-end configuration or input
  EInferAudio = class(ESynException);

  /// which family of log-mel features is computed
  // - imsWhisper: log10, clamped to the clip maximum - 8, then (x + 4) / 4;
  // output mel-major [MelBins, frames]
  // - imsNemo: natural log with an additive guard, normalised per mel bin over
  // the valid frames; output frame-major [frames, MelBins]
  TInferMelStyle = (
    imsWhisper,
    imsNemo);

  /// the settings of a log-mel front end
  TInferMelConfig = record
    /// the family of the features
    Style: TInferMelStyle;
    /// samples per second the input must have
    SampleRate: integer;
    /// points of the DFT, even, at most INFER_AUDIO_MAX_FFT; FftSize div 2 + 1
    // frequency bins
    FftSize: integer;
    /// length of the Hann window, centred in FftSize (<= FftSize)
    WindowSize: integer;
    /// samples between two frames
    Hop: integer;
    /// number of mel filters, at most INFER_AUDIO_MAX_MELS
    MelBins: integer;
    /// lowest and highest frequency of the filter bank, in Hz
    FMin, FMax: double;
    /// y[t] = x[t] - Preemphasis * x[t-1] before the spectrum; 0 = none
    Preemphasis: double;
    /// true: periodic Hann (torch.hann_window default); false: symmetric
    PeriodicWindow: boolean;
    /// true: reflect padding of FftSize div 2 at both ends; false: zeros
    ReflectPad: boolean;
    /// a shorter input is zero-padded to this many samples (0 = never)
    MinSamples: integer;
    /// imsWhisper: the frame axis is zero-padded to a multiple of this (0 = no)
    FramesMultiple: integer;
  end;

/// the front end of Qwen3-ASR (preprocessor of Qwen/Qwen3-ASR-*-hf)
procedure InferMelConfigQwen3Asr(out aConfig: TInferMelConfig);

/// the NeMo normalisation of Compute: per mel bin, mean and standard deviation
// (N - 1) over the first aValid frames of aLogMel [frames, aMels]; those
// frames (x - mean) / (std + 1e-5), the frames after them zero
// - aFeatures = [aFrames, aMels] in single
procedure InferNemoNormalize(aLogMel: PDoubleArray; aValid, aFrames,
  aMels: PtrInt; out aFeatures: TSingleDynArray);

/// the front end of Parakeet TDT (preprocessor of nvidia/parakeet-tdt-0.6b-v3)
procedure InferMelConfigParakeet(out aConfig: TInferMelConfig);

/// the Slaney-scale, Slaney-normalised triangular mel filter bank
// - result[k * aMels + m] = weight of frequency bin k (0..aBins-1, spread
// evenly over 0..aSampleRate/2) in mel filter m - the layout of transformers'
// mel_filter_bank; librosa.filters.mel is its transpose
function InferMelFilters(aBins, aMels, aSampleRate: integer;
  aFMin, aFMax: double): TDoubleDynArray;

type
  /// computes log-mel features from mono samples
  // - holds the window, the DFT tables and the filter bank of one
  // configuration; Compute is reentrant (no state between calls)
  TInferMelFrontEnd = class
  protected
    fConfig: TInferMelConfig;
    fBins: integer;
    fWindow: TDoubleDynArray;   // [FftSize], zero outside the centred window
    fWinFirst, fWinLast: integer; // the non-zero range of fWindow
    fCos, fSin: TDoubleDynArray; // [fBins * FftSize]
    fFilters: TDoubleDynArray;  // [fBins * MelBins]
    fMelFirst, fMelLast: TIntegerDynArray; // non-zero bins per filter
    /// the power spectrum of frame aFrame: aSignal[0] is sample aFirst of the
    // (pre-emphasised) signal, which ends before sample aCount
    procedure Spectrum(aSignal: PDoubleArray; aFirst, aCount: PtrInt;
      aFrame: PtrInt; aFrameBuf, aPower: PDoubleArray);
    /// the log-mel of one frame from its power spectrum, MelBins values
    procedure MelRow(aPower, aRow: PDoubleArray);
    procedure LogMel(aSamples: PSingleArray; aCount: PtrInt;
      out aLogMel: TDoubleDynArray; out aFrames, aValid: PtrInt);
  public
    /// prepare the tables of aConfig - raises EInferAudio when it is invalid
    constructor Create(const aConfig: TInferMelConfig);
    /// the features of aCount samples at Config.SampleRate
    // - imsWhisper: aFeatures = [MelBins, aFrames], mel-major; aValid frames
    // from the audio (n div Hop, n after MinSamples), then zeros up to a
    // multiple of FramesMultiple
    // - imsNemo: aFeatures = [aFrames, MelBins], frame-major; aFrames =
    // aValid + 1 (the last frame of the centred STFT is padding and zero),
    // aValid = n div Hop; each mel bin normalised over the valid frames,
    // (x - mean) / (std + 1e-5) with the sample std (n - 1); with fewer than
    // two valid frames the std counts as 0
    procedure Compute(aSamples: PSingleArray; aCount: PtrInt;
      out aFeatures: TSingleDynArray; out aFrames, aValid: PtrInt);
    /// imsNemo only: the log-mel before the normalisation, [aFrames, MelBins]
    // - every frame of the centred STFT, the padding frame included
    procedure ComputeLogMel(aSamples: PSingleArray; aCount: PtrInt;
      out aLogMel: TSingleDynArray; out aFrames, aValid: PtrInt);
    /// the configuration given to Create
    property Config: TInferMelConfig
      read fConfig;
    /// FftSize div 2 + 1
    property Bins: integer
      read fBins;
    /// the filter bank, [Bins * MelBins] as InferMelFilters
    property Filters: TDoubleDynArray
      read fFilters;
  end;

  /// the unnormalised log-mel of a NeMo-style front end for audio that
  // arrives in packets (the frames of TInferMelFrontEnd.LogMel, in double)
  // - a frame is computed once, as soon as every sample its window reads has
  // arrived; Finish computes the frames whose window reaches past the end
  // (zeros there) and the padding frame: then the frames are those of LogMel
  // over all the audio fed, bit for bit, whatever the packet sizes
  // - the pre-emphasis starts at the first sample fed, as LogMel's
  // - keeps the input samples the next frames read, and the frames from
  // FirstFrame on (Drop releases earlier ones)
  // - up to about 37 h at 16 kHz in a 32-bit process (frame positions in
  // PtrInt), EInferAudio beyond
  // - not thread-safe; the front end must outlive the stream
  TInferMelStream = class
  protected
    fFrontEnd: TInferMelFrontEnd;
    fSignal: TDoubleDynArray;   // pre-emphasised; fSignal[0] is sample fFirst
    fFirst, fKept: PtrInt;
    fReceived: PtrInt;
    fLastSample: double;        // the sample before the next one (pre-emphasis)
    fRows: TDoubleDynArray;     // [frame - fFirstFrame, MelBins]
    fFirstFrame, fFrames, fValid: PtrInt;
    fFinished: boolean;
    fFrameBuf, fPower: TDoubleDynArray;
    procedure AddFrame(aEnd: PtrInt);
  public
    /// raises EInferAudio unless aFrontEnd is NeMo style without reflect padding
    // and MinSamples
    constructor Create(aFrontEnd: TInferMelFrontEnd);
    /// append aCount samples at Config.SampleRate and compute the frames they
    // complete; EInferAudio after Finish
    procedure Feed(aSamples: PSingleArray; aCount: PtrInt);
    /// the end of the audio: the last frames, then Valid is set; a second
    // call does nothing
    procedure Finish;
    /// release the frames before aFrame (at most Frames)
    procedure Drop(aFrame: PtrInt);
    /// the log-mel of frame aFrame (FirstFrame <= aFrame < Frames), MelBins
    // doubles
    function Row(aFrame: PtrInt): PDoubleArray;
    /// samples fed so far
    property Received: PtrInt
      read fReceived;
    /// frames computed so far
    property Frames: PtrInt
      read fFrames;
    /// the first frame still held
    property FirstFrame: PtrInt
      read fFirstFrame;
    /// after Finish: the valid frames (samples div Hop); Frames is Valid + 1
    // (the padding frame); 0 before
    property Valid: PtrInt
      read fValid;
    property Finished: boolean
      read fFinished;
  end;


{ ************ WAV, gain and resampling }

/// decode a RIFF/WAVE file in memory to mono samples
// - PCM with 8 (unsigned), 16, 24 or 32 bits, IEEE float with 32 or 64 bits,
// as plain format or WAVE_FORMAT_EXTENSIBLE; other chunks are skipped
// - integers scaled as libsndfile reads them: x / 2^(bits - 1), 8 bits as
// (x - 128) / 128; the channels are averaged
// - a data chunk longer than the file (written while streaming, often with
// the size 0xFFFFFFFF) is cut to it; a last partial frame is dropped; an
// empty data chunk gives no samples; chunks after data are not read, so a
// fmt chunk behind it counts as missing
// - float samples that are NaN or infinite are refused
// - raises EInferAudio on anything else
procedure InferWavDecode(aData: PByteArray; aLen: PtrInt;
  out aSamples: TSingleDynArray; out aSampleRate, aChannels: integer);

/// InferWavDecode of a file
procedure InferWavLoad(const aFileName: TFileName;
  out aSamples: TSingleDynArray; out aSampleRate, aChannels: integer);

/// the input gain: when the peak exceeds 1, divide by it - quiet audio is not
// raised; then clipped to [-1, 1], which changes no finite value
// - the same bits as float_range_normalize of the qwen-asr package 0.0.6
// (compared by tools/infer-ref/oracle_qwen_asr.py, docs/native-asr.md)
procedure InferAudioLimitPeak(aSamples: PSingleArray; aCount: PtrInt);

/// band-limited resampling from aFrom to aTo samples per second
// - windowed sinc (Kaiser, 32 zero crossings), cut off at 0.94 of the lower
// Nyquist frequency; polyphase tables when they fit in 1M weights (all usual
// rates), else the weights are computed per sample
// - reductions beyond 64:1 are refused
// - ceil(aCount * aTo / aFrom) samples, as librosa.resample returns them
// - aFrom = aTo copies
// - our rule: a sample the filter takes past the single range (it overshoots
// near full-scale steps) is held at +-MaxSingle, so that
// finite input gives finite output on every platform
procedure InferResample(aSamples: PSingleArray; aCount: PtrInt;
  aFrom, aTo: integer; out aResult: TSingleDynArray);

type
  /// the filter of a resampling, shared by InferResample and TInferResampler
  TInferResampleSetup = record
    InRate, OutRate: integer;
    Up, Down: Int64;      // output i sits at input time i * Down / Up
    Taps: PtrInt;         // input samples one output reads
    Cut, Half, I0Beta: double;
    Table: TDoubleDynArray; // polyphase weights, nil: computed per sample
    Copy: boolean;        // InRate = OutRate
  end;

  /// InferResample for audio that arrives in packets
  // - the samples are those of one InferResample call over all the audio fed,
  // bit for bit, whatever the packet sizes: an output is given as soon as the
  // last input its filter reads has arrived, the rest at Finish, where the
  // audio after the end counts as zero as in InferResample
  // - an output waits for about Taps / 2 input samples after its own position
  // (RESAMPLE_ZEROS / RESAMPLE_ROLLOFF periods of the lower rate: about 2.1 ms
  // when the lower rate is 16 kHz); about Taps input samples are held
  // - aSamples must not point into aOutput (EInferAudio)
  // - not thread-safe
  TInferResampler = class
  protected
    fSetup: TInferResampleSetup;
    fInput: TSingleDynArray; // fInput[0] is input sample fFirst
    fFirst: Int64;
    fKept: PtrInt;           // samples held in fInput
    fReceived, fGiven: Int64;
    fFinished: boolean;
    procedure Give(aUpTo: Int64; aEnd: Int64; var aOutput: TSingleDynArray;
      var aOutCount: PtrInt);
  public
    /// raises EInferAudio on the rates InferResample refuses
    constructor Create(aFrom, aTo: integer);
    /// resample aCount more samples, appended to aOutput from aOutCount on
    // (aOutput grown as needed, aOutCount moved on); returns how many
    // - EInferAudio after Finish, for aOutCount outside 0 .. length(aOutput)
    // and for aSamples inside aOutput
    function Feed(aSamples: PSingleArray; aCount: PtrInt;
      var aOutput: TSingleDynArray; var aOutCount: PtrInt): PtrInt;
    /// the end of the audio: the samples still held back, as Feed appends
    // them; a second call gives nothing
    function Finish(var aOutput: TSingleDynArray; var aOutCount: PtrInt): PtrInt;
    /// input samples fed so far
    property Received: Int64
      read fReceived;
    /// how long an output waits after its own position for the input its
    // filter reads, in seconds: (Taps div 2 + 1) input samples, 0 for equal
    // rates
    function DelaySeconds: double;
    /// output samples given so far
    property Given: Int64
      read fGiven;
  end;

/// the input gain of a stream (our rule, causal): aPeak is the largest
// absolute value seen so far (start with 0); once it exceeds 1 every later
// sample is divided by it, earlier ones are not rescaled; then clipped to
// [-1, 1] as InferAudioLimitPeak
// - where the audio never exceeds 1 the samples are those of
// InferAudioLimitPeak: unchanged
procedure InferAudioLimitPeakRunning(aSamples: PSingleArray; aCount: PtrInt;
  var aPeak: single);


implementation


{ ************ TInferMelConfig }

procedure InferMelConfigQwen3Asr(out aConfig: TInferMelConfig);
begin
  FillCharFast(aConfig, SizeOf(aConfig), 0);
  aConfig.Style := imsWhisper;
  aConfig.SampleRate := 16000;
  aConfig.FftSize := 400;
  aConfig.WindowSize := 400;
  aConfig.Hop := 160;
  aConfig.MelBins := 128;
  aConfig.FMin := 0;
  aConfig.FMax := 8000;
  aConfig.Preemphasis := 0;
  aConfig.PeriodicWindow := true;
  aConfig.ReflectPad := true;
  aConfig.MinSamples := 8000;    // 0.5 s (min_length)
  aConfig.FramesMultiple := 100; // 2 * n_window
end;

procedure InferMelConfigParakeet(out aConfig: TInferMelConfig);
begin
  FillCharFast(aConfig, SizeOf(aConfig), 0);
  aConfig.Style := imsNemo;
  aConfig.SampleRate := 16000;
  aConfig.FftSize := 512;
  aConfig.WindowSize := 400;
  aConfig.Hop := 160;
  aConfig.MelBins := 128;
  aConfig.FMin := 0;
  aConfig.FMax := 8000;
  aConfig.Preemphasis := 0.97;
  aConfig.PeriodicWindow := false;
  aConfig.ReflectPad := false;
  aConfig.MinSamples := 0;
  aConfig.FramesMultiple := 0;
end;


{ ************ InferMelFilters }

// the Slaney mel scale: linear below 1 kHz, logarithmic above
const
  SLANEY_F_SP = 200.0 / 3.0;
  SLANEY_MIN_LOG_HZ = 1000.0;
  SLANEY_MIN_LOG_MEL = SLANEY_MIN_LOG_HZ / SLANEY_F_SP; // 15

function SlaneyLogStep: double;
begin
  result := Ln(6.4) / 27.0;
end;

function HzToMel(f: double): double;
begin
  if f >= SLANEY_MIN_LOG_HZ then
    result := SLANEY_MIN_LOG_MEL + Ln(f / SLANEY_MIN_LOG_HZ) / SlaneyLogStep
  else
    result := f / SLANEY_F_SP;
end;

function MelToHz(m: double): double;
begin
  if m >= SLANEY_MIN_LOG_MEL then
    result := SLANEY_MIN_LOG_HZ * Exp(SlaneyLogStep * (m - SLANEY_MIN_LOG_MEL))
  else
    result := SLANEY_F_SP * m;
end;

function InferMelFilters(aBins, aMels, aSampleRate: integer;
  aFMin, aFMax: double): TDoubleDynArray;
var
  pts: TDoubleDynArray; // aMels + 2 filter edges, in Hz
  k, m: PtrInt;
  melMin, melMax, f, down, up, w: double;
begin
  if (aBins < 2) or (aBins > INFER_AUDIO_MAX_FFT div 2 + 1) or (aMels < 1) or
     (aMels > INFER_AUDIO_MAX_MELS) or (aSampleRate <= 0) or (aFMin < 0) or
     (aFMax <= aFMin) then
    EInferAudio.RaiseUtf8('InferMelFilters: invalid bins=% mels=% rate=% ' +
      'fmin=% fmax=%', [aBins, aMels, aSampleRate, aFMin, aFMax]);
  SetLength(pts, aMels + 2);
  melMin := HzToMel(aFMin);
  melMax := HzToMel(aFMax);
  for m := 0 to aMels + 1 do
    pts[m] := MelToHz(melMin + (melMax - melMin) * m / (aMels + 1));
  result := nil; // Delphi may hand in the caller's array: start from scratch
  SetLength(result, aBins * aMels);
  for k := 0 to aBins - 1 do
  begin
    f := (aSampleRate / 2) * k / (aBins - 1);
    for m := 0 to aMels - 1 do
    begin
      down := (f - pts[m]) / (pts[m + 1] - pts[m]);
      up := (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
      if down < up then
        w := down
      else
        w := up;
      if w > 0 then
        // Slaney norm: every filter has the same area
        result[k * aMels + m] := w * 2.0 / (pts[m + 2] - pts[m])
      else
        result[k * aMels + m] := 0;
    end;
  end;
end;


{ ************ TInferMelFrontEnd }

constructor TInferMelFrontEnd.Create(const aConfig: TInferMelConfig);
var
  n, k, m, off, nfft: PtrInt;
  a: double;
begin
  inherited Create;
  fConfig := aConfig;
  nfft := aConfig.FftSize;
  if (aConfig.SampleRate <= 0) or (nfft < 2) or (nfft > INFER_AUDIO_MAX_FFT) or
     (nfft and 1 <> 0) or (aConfig.MelBins > INFER_AUDIO_MAX_MELS) or
     (aConfig.WindowSize < 2) or
     (aConfig.WindowSize > nfft) or (aConfig.Hop < 1) or (aConfig.MelBins < 1) or
     (aConfig.MinSamples < 0) or (aConfig.FramesMultiple < 0) or
     (aConfig.FramesMultiple > INFER_AUDIO_MAX_FRAMES_MULTIPLE) or
     (aConfig.FMax > aConfig.SampleRate / 2) then
    EInferAudio.RaiseUtf8('%.Create: invalid configuration', [self]);
  fBins := nfft div 2 + 1;
  // the Hann window of WindowSize, centred in the FFT as torch.stft pads it
  SetLength(fWindow, nfft);
  off := (nfft - aConfig.WindowSize) div 2;
  fWinFirst := off;
  fWinLast := off + aConfig.WindowSize - 1;
  for n := 0 to aConfig.WindowSize - 1 do
  begin
    if aConfig.PeriodicWindow then
      a := 2 * PI * n / aConfig.WindowSize
    else
      a := 2 * PI * n / (aConfig.WindowSize - 1);
    fWindow[off + n] := 0.5 - 0.5 * Cos(a);
  end;
  // DFT tables: the angle from (k * n) mod nfft keeps them exact for large k * n
  SetLength(fCos, fBins * nfft);
  SetLength(fSin, fBins * nfft);
  for k := 0 to fBins - 1 do
    for n := 0 to nfft - 1 do
    begin
      a := 2 * PI * ((k * n) mod nfft) / nfft;
      fCos[k * nfft + n] := Cos(a);
      fSin[k * nfft + n] := Sin(a);
    end;
  fFilters := InferMelFilters(fBins, aConfig.MelBins, aConfig.SampleRate,
    aConfig.FMin, aConfig.FMax);
  // the non-zero range of every filter, so that a frame skips the zeros
  SetLength(fMelFirst, aConfig.MelBins);
  SetLength(fMelLast, aConfig.MelBins);
  for m := 0 to aConfig.MelBins - 1 do
  begin
    fMelFirst[m] := fBins;
    fMelLast[m] := -1;
    for k := 0 to fBins - 1 do
      if fFilters[k * aConfig.MelBins + m] <> 0 then
      begin
        if k < fMelFirst[m] then
          fMelFirst[m] := k;
        fMelLast[m] := k;
      end;
  end;
end;

// raise when aCount elements of aSize bytes do not fit in the address space
// (a Win32 process with a long recording)
procedure CheckAlloc(aCount: Int64; aSize: integer; const aWhat: RawUtf8);
begin
  if (aCount < 0) or (aCount > High(PtrInt) div aSize) then
    EInferAudio.RaiseUtf8('% of % elements is too large', [aWhat, aCount]);
end;

procedure TInferMelFrontEnd.Spectrum(aSignal: PDoubleArray; aFirst, aCount: PtrInt;
  aFrame: PtrInt; aFrameBuf, aPower: PDoubleArray);
var
  n, k, i, half, nfft: PtrInt;
  re, im: double;
  c, s: PDoubleArray;
begin
  // the windowed frame of the centred STFT: sample i of the padded signal is
  // aSignal[i - half], reflected or zero outside 0..aCount-1
  nfft := fConfig.FftSize;
  half := nfft div 2;
  for n := fWinFirst to fWinLast do
  begin
    i := aFrame * fConfig.Hop + n - half;
    if (i < 0) or (i >= aCount) then
      if fConfig.ReflectPad then
      begin
        if i < 0 then
          i := -i
        else
          i := 2 * (aCount - 1) - i;
        aFrameBuf[n] := aSignal[i - aFirst] * fWindow[n];
      end
      else
        aFrameBuf[n] := 0
    else
      aFrameBuf[n] := aSignal[i - aFirst] * fWindow[n];
  end;
  for k := 0 to fBins - 1 do
  begin
    c := @fCos[k * nfft];
    s := @fSin[k * nfft];
    re := 0;
    im := 0;
    for n := fWinFirst to fWinLast do
    begin
      re := re + aFrameBuf[n] * c[n];
      im := im + aFrameBuf[n] * s[n];
    end;
    aPower[k] := re * re + im * im;
  end;
end;

procedure TInferMelFrontEnd.MelRow(aPower, aRow: PDoubleArray);
var
  m, k, mels: PtrInt;
  acc: double;
begin
  mels := fConfig.MelBins;
  for m := 0 to mels - 1 do
  begin
    acc := 0;
    for k := fMelFirst[m] to fMelLast[m] do
      acc := acc + fFilters[k * mels + m] * aPower[k];
    if fConfig.Style = imsWhisper then
    begin
      if acc < 1e-10 then
        acc := 1e-10;
      aRow[m] := Ln(acc) / Ln(10.0);
    end
    else
      aRow[m] := Ln(acc + 5.9604644775390625e-8); // 2^-24
  end;
end;

procedure TInferMelFrontEnd.LogMel(aSamples: PSingleArray; aCount: PtrInt;
  out aLogMel: TDoubleDynArray; out aFrames, aValid: PtrInt);
var
  signal, frame, power: TDoubleDynArray;
  n, t, mels, half: PtrInt;
begin
  if (aCount < 0) or ((aCount > 0) and (aSamples = nil)) then
    EInferAudio.RaiseUtf8('%.LogMel: no samples', [self]);
  // the signal in double: zero-padded to MinSamples, pre-emphasised
  n := aCount;
  if n < fConfig.MinSamples then
    n := fConfig.MinSamples;
  half := fConfig.FftSize div 2;
  if n = 0 then
    EInferAudio.RaiseUtf8('%.LogMel: no samples', [self]);
  if fConfig.ReflectPad and (n <= half) then
    EInferAudio.RaiseUtf8('%.LogMel: % samples are too few to reflect % ' +
      'at the edges', [self, n, half]);
  CheckAlloc(n, SizeOf(double), 'TInferMelFrontEnd: the signal');
  SetLength(signal, n);
  for t := 0 to aCount - 1 do
    signal[t] := aSamples[t];
  if fConfig.Preemphasis <> 0 then
    for t := n - 1 downto 1 do
      signal[t] := signal[t] - fConfig.Preemphasis * signal[t - 1];
  // the centred STFT gives n div Hop + 1 frames; the last one only covers the
  // padding: both references drop it (Whisper) or mask it (NeMo)
  aValid := n div fConfig.Hop;
  aFrames := aValid + 1;
  mels := fConfig.MelBins;
  CheckAlloc(Int64(aFrames) * mels, SizeOf(double), 'TInferMelFrontEnd: the log-mel');
  SetLength(aLogMel, aFrames * mels);
  SetLength(frame, fConfig.FftSize);
  SetLength(power, fBins);
  for t := 0 to aFrames - 1 do
  begin
    Spectrum(pointer(signal), 0, n, t, pointer(frame), pointer(power));
    MelRow(pointer(power), @aLogMel[t * mels]);
  end;
end;

procedure TInferMelFrontEnd.ComputeLogMel(aSamples: PSingleArray;
  aCount: PtrInt; out aLogMel: TSingleDynArray; out aFrames, aValid: PtrInt);
var
  lm: TDoubleDynArray;
  i: PtrInt;
begin
  if fConfig.Style <> imsNemo then
    EInferAudio.RaiseUtf8('%.ComputeLogMel: NeMo style only', [self]);
  LogMel(aSamples, aCount, lm, aFrames, aValid);
  SetLength(aLogMel, length(lm));
  for i := 0 to length(lm) - 1 do
    aLogMel[i] := lm[i];
end;

procedure TInferMelFrontEnd.Compute(aSamples: PSingleArray; aCount: PtrInt;
  out aFeatures: TSingleDynArray; out aFrames, aValid: PtrInt);
var
  lm: TDoubleDynArray;
  t, m, mels, total: PtrInt;
  padded: Int64;
  top, d: double;
begin
  LogMel(aSamples, aCount, lm, total, aValid);
  mels := fConfig.MelBins;
  if fConfig.Style = imsWhisper then
  begin
    // the maximum over the valid frames, as the reference drops the last one
    // before it searches
    top := lm[0];
    for t := 0 to aValid - 1 do
      for m := 0 to mels - 1 do
        if lm[t * mels + m] > top then
          top := lm[t * mels + m];
    padded := aValid;
    if (fConfig.FramesMultiple > 1) and (padded mod fConfig.FramesMultiple <> 0) then
      inc(padded, fConfig.FramesMultiple - padded mod fConfig.FramesMultiple);
    CheckAlloc(padded * mels, SizeOf(single), 'TInferMelFrontEnd: the features');
    aFrames := padded;
    SetLength(aFeatures, mels * aFrames); // zeroed: the padding frames
    for t := 0 to aValid - 1 do
      for m := 0 to mels - 1 do
      begin
        d := lm[t * mels + m];
        if d < top - 8.0 then
          d := top - 8.0;
        aFeatures[m * aFrames + t] := (d + 4.0) / 4.0;
      end;
  end
  else
  begin
    aFrames := total;
    InferNemoNormalize(pointer(lm), aValid, aFrames, mels, aFeatures);
  end;
end;

procedure InferNemoNormalize(aLogMel: PDoubleArray; aValid, aFrames,
  aMels: PtrInt; out aFeatures: TSingleDynArray);
var
  t, m: PtrInt;
  mean, std, d: double;
begin
  if (aValid < 0) or (aFrames < aValid) or (aMels <= 0) or
     ((aValid > 0) and (aLogMel = nil)) then
    EInferAudio.RaiseUtf8('InferNemoNormalize: % valid frames of %, % mels',
      [aValid, aFrames, aMels]);
  CheckAlloc(Int64(aFrames) * aMels, SizeOf(single), 'InferNemoNormalize');
  SetLength(aFeatures, aFrames * aMels); // zeroed: the frames after aValid
  for m := 0 to aMels - 1 do
  begin
    mean := 0;
    for t := 0 to aValid - 1 do
      mean := mean + aLogMel[t * aMels + m];
    if aValid > 0 then
      mean := mean / aValid;
    std := 0;
    if aValid > 1 then
    begin
      for t := 0 to aValid - 1 do
      begin
        d := aLogMel[t * aMels + m] - mean;
        std := std + d * d;
      end;
      std := Sqrt(std / (aValid - 1));
    end;
    for t := 0 to aValid - 1 do
      aFeatures[t * aMels + m] := (aLogMel[t * aMels + m] - mean) / (std + 1e-5);
  end;
end;


{ ************ TInferMelStream }

constructor TInferMelStream.Create(aFrontEnd: TInferMelFrontEnd);
begin
  inherited Create;
  if (aFrontEnd = nil) or (aFrontEnd.fConfig.Style <> imsNemo) or
     aFrontEnd.fConfig.ReflectPad or (aFrontEnd.fConfig.MinSamples <> 0) then
    EInferAudio.RaiseUtf8('%.Create: a NeMo-style front end expected', [self]);
  fFrontEnd := aFrontEnd;
  SetLength(fFrameBuf, aFrontEnd.fConfig.FftSize);
  SetLength(fPower, aFrontEnd.fBins);
end;

procedure TInferMelStream.AddFrame(aEnd: PtrInt);
var
  mels, row: PtrInt;
begin
  mels := fFrontEnd.fConfig.MelBins;
  row := fFrames - fFirstFrame;
  if (row + 1) * mels > length(fRows) then
    SetLength(fRows, NextGrow((row + 1) * mels));
  fFrontEnd.Spectrum(pointer(fSignal), fFirst, aEnd, fFrames,
    pointer(fFrameBuf), pointer(fPower));
  fFrontEnd.MelRow(pointer(fPower), @fRows[row * mels]);
  inc(fFrames);
end;

procedure TInferMelStream.Feed(aSamples: PSingleArray; aCount: PtrInt);
var
  i, hop, reach, need, drop: PtrInt;
  v, pre: double;
begin
  if fFinished then
    EInferAudio.RaiseUtf8('%.Feed after Finish', [self]);
  if (aCount < 0) or ((aCount > 0) and (aSamples = nil)) then
    EInferAudio.RaiseUtf8('%.Feed: no samples', [self]);
  if aCount = 0 then
    exit;
  {$ifdef CPU32}
  // frame positions (frame * Hop + FftSize) stay within PtrInt: about 37 h
  // at 16 kHz
  if Int64(fReceived) + aCount + fFrontEnd.fConfig.Hop +
     fFrontEnd.fConfig.FftSize > High(PtrInt) then
    EInferAudio.RaiseUtf8('%.Feed: % samples are too many', [self,
      Int64(fReceived) + aCount]);
  {$endif CPU32}
  if fKept + aCount > length(fSignal) then
    SetLength(fSignal, NextGrow(fKept + aCount));
  pre := fFrontEnd.fConfig.Preemphasis;
  for i := 0 to aCount - 1 do
  begin
    // as LogMel: the signal in double, then signal[t] - p * signal[t - 1]
    v := aSamples[i];
    if (pre <> 0) and (fReceived + i > 0) then
      fSignal[fKept + i] := v - pre * fLastSample
    else
      fSignal[fKept + i] := v;
    fLastSample := v;
  end;
  inc(fKept, aCount);
  inc(fReceived, aCount);
  // frame t reads up to sample t * Hop + WinLast - FftSize div 2
  hop := fFrontEnd.fConfig.Hop;
  reach := fFrontEnd.fWinLast - fFrontEnd.fConfig.FftSize div 2;
  while Int64(fFrames) * hop + reach < fReceived do
    AddFrame(fReceived);
  // drop the samples no later frame reads
  need := fFrames * hop + fFrontEnd.fWinFirst - fFrontEnd.fConfig.FftSize div 2;
  drop := need - fFirst;
  if drop > fKept then
    drop := fKept;
  if drop > 0 then
  begin
    if fKept > drop then
      MoveFast(fSignal[drop], fSignal[0], (fKept - drop) * SizeOf(double));
    dec(fKept, drop);
    inc(fFirst, drop);
  end;
end;

procedure TInferMelStream.Finish;
var
  total: PtrInt;
begin
  if fFinished then
    exit;
  if fReceived = 0 then
    EInferAudio.RaiseUtf8('%.Finish: no samples', [self]);
  fFinished := true;
  // as LogMel: n div Hop valid frames and the padding frame; the samples
  // past the end count as zero
  fValid := fReceived div fFrontEnd.fConfig.Hop;
  total := fValid + 1;
  while fFrames < total do
    AddFrame(fReceived);
end;

procedure TInferMelStream.Drop(aFrame: PtrInt);
var
  mels, n: PtrInt;
begin
  if aFrame > fFrames then
    aFrame := fFrames;
  n := aFrame - fFirstFrame;
  if n <= 0 then
    exit;
  mels := fFrontEnd.fConfig.MelBins;
  if fFrames > aFrame then
    MoveFast(fRows[n * mels], fRows[0], (fFrames - aFrame) * mels * SizeOf(double));
  fFirstFrame := aFrame;
end;

function TInferMelStream.Row(aFrame: PtrInt): PDoubleArray;
begin
  if (aFrame < fFirstFrame) or (aFrame >= fFrames) then
    EInferAudio.RaiseUtf8('%.Row: frame % outside % .. %', [self, aFrame,
      fFirstFrame, fFrames - 1]);
  result := @fRows[(aFrame - fFirstFrame) * fFrontEnd.fConfig.MelBins];
end;


{ ************ WAV, gain and resampling }

const
  // bytes 2..15 of KSDATAFORMAT_SUBTYPE_PCM / _IEEE_FLOAT (bytes 0..1: the tag)
  WAV_SUBFORMAT_TAIL: array[0..13] of byte = (
    $00, $00, $00, $00, $10, $00, $80, $00, $00, $aa, $00, $38, $9b, $71);

function WavWord(p: PByteArray; i: PtrInt): cardinal;
begin
  result := p[i] or (cardinal(p[i + 1]) shl 8);
end;

function WavCardinal(p: PByteArray; i: PtrInt): cardinal;
begin
  result := p[i] or (cardinal(p[i + 1]) shl 8) or (cardinal(p[i + 2]) shl 16) or
    (cardinal(p[i + 3]) shl 24);
end;

function WavId(p: PByteArray; i: PtrInt; const aId: RawUtf8): boolean;
begin
  result := (p[i] = ord(aId[1])) and (p[i + 1] = ord(aId[2])) and
            (p[i + 2] = ord(aId[3])) and (p[i + 3] = ord(aId[4]));
end;

// one sample at p of aBits bits, integer (aFloat = false) or IEEE float
function WavSample(p: PByteArray; aBits: integer; aFloat: boolean): double;
var
  i: integer;
  c: cardinal;
  q: QWord;
begin
  if aFloat then
    if aBits = 32 then
    begin
      c := WavCardinal(p, 0);
      if (c shr 23) and $ff = $ff then
        EInferAudio.RaiseU('InferWavDecode: a float sample is NaN or infinite');
      result := PSingle(@c)^;
    end
    else
    begin
      q := QWord(WavCardinal(p, 0)) or (QWord(WavCardinal(p, 4)) shl 32);
      if (WavCardinal(p, 4) shr 20) and $7ff = $7ff then
        EInferAudio.RaiseU('InferWavDecode: a float sample is NaN or infinite');
      result := PDouble(@q)^;
    end
  else
    case aBits of
      8:
        result := (integer(p[0]) - 128) / 128.0;
      16:
        result := SmallInt(WavWord(p, 0)) / 32768.0;
      24:
        begin
          i := p[0] or (integer(p[1]) shl 8) or (integer(p[2]) shl 16);
          if i >= $800000 then
            dec(i, $1000000);
          result := i / 8388608.0;
        end;
    else // 32
      result := integer(WavCardinal(p, 0)) / 2147483648.0;
    end;
end;

procedure InferWavDecode(aData: PByteArray; aLen: PtrInt;
  out aSamples: TSingleDynArray; out aSampleRate, aChannels: integer);
var
  pos, fmtPos, fmtSize, dataPos, dataSize, frames, f, c, bytes, align: PtrInt;
  size, next: Int64; // a chunk size is unsigned 32-bit: beyond PtrInt on Win32
  tag, bits: integer;
  isFloat: boolean;
  acc, pinv, pdiv: double;
  p: PtrInt; // channels are 16-bit: p <= 65536
begin
  aSampleRate := 0;
  aChannels := 0;
  if (aData = nil) or (aLen < 12) or not WavId(aData, 0, 'RIFF') or
     not WavId(aData, 8, 'WAVE') then
    EInferAudio.RaiseU('InferWavDecode: not a RIFF/WAVE file');
  fmtPos := -1;
  fmtSize := 0;
  dataPos := -1;
  dataSize := 0;
  pos := 12;
  while pos <= aLen - 8 do
  begin
    size := WavCardinal(aData, pos + 4);
    if WavId(aData, pos, 'fmt ') then
    begin
      fmtPos := pos + 8;
      if size > aLen - fmtPos then
        fmtSize := aLen - fmtPos
      else
        fmtSize := size;
    end
    else if WavId(aData, pos, 'data') then
    begin
      // a size beyond the file (0xFFFFFFFF from a writer that streamed it)
      // means: up to the end of the file
      dataPos := pos + 8;
      if size > aLen - dataPos then
        dataSize := aLen - dataPos
      else
        dataSize := size;
      break; // samples follow; nothing after them is needed
    end;
    next := Int64(pos) + 8 + size + (size and 1); // padded to even sizes
    if next > aLen then
      break;
    pos := PtrInt(next);
  end;
  if (fmtPos < 0) or (dataPos < 0) then
    EInferAudio.RaiseU('InferWavDecode: no fmt or data chunk');
  if fmtSize < 16 then
    EInferAudio.RaiseUtf8('InferWavDecode: fmt chunk of % bytes', [fmtSize]);
  tag := WavWord(aData, fmtPos);
  aChannels := WavWord(aData, fmtPos + 2);
  if WavCardinal(aData, fmtPos + 4) > cardinal(MaxInt) then
    EInferAudio.RaiseU('InferWavDecode: invalid sample rate');
  aSampleRate := WavCardinal(aData, fmtPos + 4);
  align := WavWord(aData, fmtPos + 12);
  bits := WavWord(aData, fmtPos + 14);
  if tag = $fffe then
  begin
    // WAVE_FORMAT_EXTENSIBLE: 22 <= cbSize <= what the chunk holds after
    // its 18 bytes, SubFormat at 24 is the GUID
    // xxxx0000-0000-0010-8000-00aa00389b71 with the format tag in front
    if (fmtSize < 40) or (WavWord(aData, fmtPos + 16) < 22) or
       (PtrInt(WavWord(aData, fmtPos + 16)) > fmtSize - 18) or
       not CompareMem(@aData[fmtPos + 26], @WAV_SUBFORMAT_TAIL, 14) then
      EInferAudio.RaiseUtf8('InferWavDecode: unsupported extensible format ' +
        '(fmt chunk of % bytes)', [fmtSize]);
    tag := WavWord(aData, fmtPos + 24);
  end;
  isFloat := tag = 3;
  if not (((tag = 1) and ((bits = 8) or (bits = 16) or (bits = 24) or
            (bits = 32))) or
          (isFloat and ((bits = 32) or (bits = 64)))) then
    EInferAudio.RaiseUtf8('InferWavDecode: unsupported format % with % bits',
      [tag, bits]);
  bytes := bits shr 3;
  if (aChannels < 1) or (aSampleRate <= 0) or (align <> aChannels * bytes) then
    EInferAudio.RaiseUtf8('InferWavDecode: invalid layout (% channels, ' +
      '% Hz, block %)', [aChannels, aSampleRate, align]);
  frames := dataSize div align;
  CheckAlloc(frames, SizeOf(single), 'InferWavDecode: the samples');
  p := 1;
  while p < aChannels do
    p := p * 2;
  pinv := 1 / p;
  pdiv := aChannels / p;
  SetLength(aSamples, frames);
  for f := 0 to frames - 1 do
  begin
    // the mean of the channels: each scaled by the exact power of two 1/p
    // first (p >= channels), so finite samples cannot overflow the sum, then
    // divided once by channels / p, exact as a double (1 for one or two
    // channels: those stay exact)
    acc := 0;
    for c := 0 to aChannels - 1 do
      acc := acc + WavSample(@aData[dataPos + f * align + c * bytes], bits,
        isFloat) * pinv;
    acc := acc / pdiv;
    // a finite double beyond the single range would become infinite
    if Abs(acc) > 3.4028234663852886e38 then
      EInferAudio.RaiseU('InferWavDecode: a sample is beyond the single range');
    aSamples[f] := acc;
  end;
end;

procedure InferWavLoad(const aFileName: TFileName;
  out aSamples: TSingleDynArray; out aSampleRate, aChannels: integer);
var
  data: RawByteString;
begin
  data := StringFromFile(aFileName);
  if data = '' then
    EInferAudio.RaiseUtf8('InferWavLoad: cannot read %', [aFileName]);
  InferWavDecode(pointer(data), length(data), aSamples, aSampleRate, aChannels);
end;

procedure InferAudioLimitPeak(aSamples: PSingleArray; aCount: PtrInt);
var
  i: PtrInt;
  peak, v: single;
begin
  peak := 0;
  for i := 0 to aCount - 1 do
  begin
    v := Abs(aSamples[i]);
    if v > peak then
      peak := v;
  end;
  if peak > 1 then
    for i := 0 to aCount - 1 do
      aSamples[i] := aSamples[i] / peak;
  for i := 0 to aCount - 1 do
    if aSamples[i] > 1 then
      aSamples[i] := 1
    else if aSamples[i] < -1 then
      aSamples[i] := -1;
end;

const
  RESAMPLE_ZEROS = 32;       // zero crossings of the sinc on each side
  RESAMPLE_ROLLOFF = 0.94;   // cut-off as a fraction of the lower Nyquist
  RESAMPLE_BETA = 9.0;       // Kaiser window, about -90 dB side lobes
  RESAMPLE_MAX_TABLE = 1 shl 20; // weights; more: computed per sample
  RESAMPLE_MAX_RATIO = 64;   // largest accepted aFrom / aTo

function BesselI0(x: double): double;
var
  term, k: double;
begin
  result := 1;
  term := 1;
  k := 1;
  repeat
    term := term * (x / (2 * k)) * (x / (2 * k));
    result := result + term;
    k := k + 1;
  until term < 1e-14 * result;
end;

function Gcd(a, b: Int64): Int64;
var
  t: Int64;
begin
  while b <> 0 do
  begin
    t := a mod b;
    a := b;
    b := t;
  end;
  result := a;
end;

// the weight of an input sample at distance d (in input samples) from the
// output instant; aCut in cycles per input sample (Nyquist = 0.5)
function ResampleWeight(d, aCut, aHalf, aI0Beta: double): double;
var
  x, r: double;
begin
  if Abs(d) >= aHalf then
  begin
    result := 0;
    exit;
  end;
  x := 2 * aCut * d;
  if x = 0 then
    result := 2 * aCut
  else
    result := 2 * aCut * Sin(PI * x) / (PI * x);
  r := d / aHalf;
  result := result * BesselI0(RESAMPLE_BETA * Sqrt(1 - r * r)) / aI0Beta;
end;

procedure ResampleInit(aFrom, aTo: integer; out aSetup: TInferResampleSetup);
var
  g: Int64;
  phase, j: PtrInt;
begin
  if (aFrom <= 0) or (aTo <= 0) then
    EInferAudio.RaiseUtf8('InferResample: invalid rates % -> %', [aFrom, aTo]);
  aSetup.InRate := aFrom;
  aSetup.OutRate := aTo;
  aSetup.Copy := aFrom = aTo;
  aSetup.Table := nil;
  aSetup.Up := 1;
  aSetup.Down := 1;
  aSetup.Taps := 0;
  if aSetup.Copy then
    exit;
  // the filter spans RESAMPLE_ZEROS periods of the lower rate on each side:
  // a reduction beyond RESAMPLE_MAX_RATIO would need a needlessly wide one
  if Int64(aFrom) > Int64(aTo) * RESAMPLE_MAX_RATIO then
    EInferAudio.RaiseUtf8('InferResample: % -> % Hz is beyond a ratio of %',
      [aFrom, aTo, RESAMPLE_MAX_RATIO]);
  // the cut-off in cycles per input sample: half the lower rate, rolled off
  if aTo < aFrom then
    aSetup.Cut := 0.5 * RESAMPLE_ROLLOFF * aTo / aFrom
  else
    aSetup.Cut := 0.5 * RESAMPLE_ROLLOFF;
  aSetup.Half := RESAMPLE_ZEROS / (2 * aSetup.Cut); // in input samples
  aSetup.I0Beta := BesselI0(RESAMPLE_BETA);
  g := Gcd(aFrom, aTo);
  aSetup.Up := aTo div g;
  aSetup.Down := aFrom div g;
  aSetup.Taps := 2 * (trunc(aSetup.Half) + 1);
  if aSetup.Up * aSetup.Taps <= RESAMPLE_MAX_TABLE then
  begin
    // polyphase: the fraction of every output instant is phase / up;
    // [phase * taps + j]: weight of input base + j - taps div 2 + 1
    SetLength(aSetup.Table, PtrInt(aSetup.Up) * aSetup.Taps);
    for phase := 0 to PtrInt(aSetup.Up) - 1 do
      for j := 0 to aSetup.Taps - 1 do
        aSetup.Table[phase * aSetup.Taps + j] := ResampleWeight(
          (j - aSetup.Taps div 2 + 1) - phase / aSetup.Up, aSetup.Cut,
          aSetup.Half, aSetup.I0Beta);
  end;
end;

// output aIndex of a resampling: aSamples[0] is input sample aFirst, the
// input ends before sample aEnd (the filter reads no further)
function ResampleOne(const aSetup: TInferResampleSetup; aSamples: PSingleArray;
  aFirst, aEnd, aIndex: Int64): single;
var
  topBits: cardinal;
  top: double; // the largest single, widened from its bits: exact everywhere
  pos, base, first, last: Int64;
  phase, j, n, src, w: PtrInt;
  t, acc: double;
begin
  topBits := $7f7fffff;
  top := PSingle(@topBits)^;
  pos := aIndex * aSetup.Down;
  base := pos div aSetup.Up;
  phase := pos mod aSetup.Up;
  acc := 0;
  first := base - aSetup.Taps div 2 + 1;
  last := first + aSetup.Taps - 1;
  if first < 0 then
    first := 0;
  if last > aEnd - 1 then
    last := aEnd - 1;
  // the inputs first..last in order, counted from first (a PtrInt loop)
  n := last - first;
  src := first - aFirst;
  if aSetup.Table <> nil then
  begin
    w := phase * aSetup.Taps + PtrInt(first - base) + aSetup.Taps div 2 - 1;
    for j := 0 to n do
      acc := acc + aSamples[src + j] * aSetup.Table[w + j];
  end
  else
  begin
    t := pos / aSetup.Up;
    for j := 0 to n do
      acc := acc + aSamples[src + j] *
        ResampleWeight((first + j) - t, aSetup.Cut, aSetup.Half, aSetup.I0Beta);
  end;
  if acc > top then
    acc := top
  else if acc < -top then
    acc := -top;
  result := acc;
end;

procedure InferResample(aSamples: PSingleArray; aCount: PtrInt;
  aFrom, aTo: integer; out aResult: TSingleDynArray);
var
  setup: TInferResampleSetup;
  outCount: Int64;
  i: PtrInt;
begin
  if aCount < 0 then
    EInferAudio.RaiseUtf8('InferResample: % samples', [aCount]);
  ResampleInit(aFrom, aTo, setup); // the rates checked, also without samples
  aResult := nil;
  if aCount = 0 then
    exit;
  if aSamples = nil then
    EInferAudio.RaiseU('InferResample: no samples');
  if setup.Copy then
  begin
    CheckAlloc(aCount, SizeOf(single), 'InferResample: the result');
    SetLength(aResult, aCount);
    MoveFast(aSamples^[0], aResult[0], aCount * SizeOf(single));
    exit;
  end;
  if Int64(aCount) > (High(Int64) - aFrom) div aTo then
    EInferAudio.RaiseUtf8('InferResample: % samples are too many', [aCount]);
  outCount := (Int64(aCount) * aTo + aFrom - 1) div aFrom;
  if outCount > MaxInt then
    EInferAudio.RaiseUtf8('InferResample: % samples are too many', [outCount]);
  CheckAlloc(outCount, SizeOf(single), 'InferResample: the result');
  SetLength(aResult, PtrInt(outCount));
  for i := 0 to PtrInt(outCount) - 1 do
    aResult[i] := ResampleOne(setup, aSamples, 0, aCount, i);
end;


{ ************ TInferResampler }

constructor TInferResampler.Create(aFrom, aTo: integer);
begin
  inherited Create;
  ResampleInit(aFrom, aTo, fSetup);
end;

function TInferResampler.DelaySeconds: double;
begin
  if fSetup.Copy then
    result := 0
  else
    result := (fSetup.Taps div 2 + 1) / fSetup.InRate;
end;

procedure TInferResampler.Give(aUpTo: Int64; aEnd: Int64;
  var aOutput: TSingleDynArray; var aOutCount: PtrInt);
begin
  while fGiven < aUpTo do
  begin
    if aOutCount >= length(aOutput) then
      SetLength(aOutput, NextGrow(aOutCount));
    aOutput[aOutCount] := ResampleOne(fSetup, pointer(fInput), fFirst, aEnd,
      fGiven);
    inc(aOutCount);
    inc(fGiven);
  end;
end;

procedure ResamplerCheckOutput(aOwner: TObject; const aOutput: TSingleDynArray;
  aOutCount: PtrInt);
begin
  if (aOutCount < 0) or (aOutCount > length(aOutput)) then
    EInferAudio.RaiseUtf8('%: % output samples of %', [aOwner, aOutCount,
      length(aOutput)]);
end;

function TInferResampler.Feed(aSamples: PSingleArray; aCount: PtrInt;
  var aOutput: TSingleDynArray; var aOutCount: PtrInt): PtrInt;
var
  ready, need, drop: Int64;
begin
  if fFinished then
    EInferAudio.RaiseUtf8('%.Feed after Finish', [self]);
  if (aCount < 0) or ((aCount > 0) and (aSamples = nil)) then
    EInferAudio.RaiseUtf8('%.Feed: % samples', [self, aCount]);
  ResamplerCheckOutput(self, aOutput, aOutCount);
  // the copy below would read a moved array when aOutput grows
  if (aOutput <> nil) and (PtrUInt(aSamples) >= PtrUInt(pointer(aOutput))) and
     (PtrUInt(aSamples) < PtrUInt(pointer(aOutput)) +
       PtrUInt(length(aOutput)) * SizeOf(single)) then
    EInferAudio.RaiseUtf8('%.Feed: the samples lie in the output', [self]);
  result := 0;
  if aCount = 0 then
    exit;
  if fSetup.Copy then
  begin
    if aOutCount + aCount > length(aOutput) then
      SetLength(aOutput, NextGrow(aOutCount + aCount));
    MoveFast(aSamples^[0], aOutput[aOutCount], aCount * SizeOf(single));
    inc(aOutCount, aCount);
    inc(fReceived, aCount);
    inc(fGiven, aCount);
    result := aCount;
    exit;
  end;
  if fKept + aCount > length(fInput) then
    SetLength(fInput, NextGrow(fKept + aCount));
  MoveFast(aSamples^[0], fInput[fKept], aCount * SizeOf(single));
  inc(fKept, aCount);
  inc(fReceived, aCount);
  // output i reads up to input floor(i * Down / Up) + Taps div 2: it is ready
  // when that sample has arrived, i.e. i * Down < (fReceived - Taps div 2) * Up
  ready := fReceived - fSetup.Taps div 2;
  if ready > 0 then
    ready := (ready * fSetup.Up - 1) div fSetup.Down + 1
  else
    ready := 0;
  result := ready - fGiven;
  if result <= 0 then
  begin
    result := 0;
    exit;
  end;
  Give(ready, fReceived, aOutput, aOutCount);
  // drop the input no later output reads
  need := (fGiven * fSetup.Down) div fSetup.Up - fSetup.Taps div 2 + 1;
  drop := need - fFirst;
  if drop > fKept then
    drop := fKept;
  if drop > 0 then
  begin
    if fKept > drop then
      MoveFast(fInput[drop], fInput[0], (fKept - drop) * SizeOf(single));
    dec(fKept, drop);
    inc(fFirst, drop);
  end;
end;

function TInferResampler.Finish(var aOutput: TSingleDynArray;
  var aOutCount: PtrInt): PtrInt;
var
  total: Int64;
begin
  result := 0;
  if fFinished then
    exit;
  ResamplerCheckOutput(self, aOutput, aOutCount);
  fFinished := true;
  if fSetup.Copy or (fReceived = 0) then
    exit;
  total := (fReceived * fSetup.OutRate + fSetup.InRate - 1) div fSetup.InRate;
  result := total - fGiven;
  Give(total, fReceived, aOutput, aOutCount);
end;

procedure InferAudioLimitPeakRunning(aSamples: PSingleArray; aCount: PtrInt;
  var aPeak: single);
var
  i: PtrInt;
  v: single;
begin
  for i := 0 to aCount - 1 do
  begin
    v := Abs(aSamples[i]);
    if v > aPeak then
      aPeak := v;
    if aPeak > 1 then
      aSamples[i] := aSamples[i] / aPeak;
    if aSamples[i] > 1 then
      aSamples[i] := 1
    else if aSamples[i] < -1 then
      aSamples[i] := -1;
  end;
end;

end.
