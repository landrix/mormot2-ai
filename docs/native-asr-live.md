# Live dictation (streaming ASR) — concept

Status: 2026-12-16, concept, reviewed in five rounds (Claude, Codex; findings worked in);
L0a measured (see Measurements); L1 built (2026-12-17, the resumable search below); L0b
measured (2026-12-17, starting values kept, quality bound not shown yet); L2 built
(2026-12-18: the stream behind `IAsrStream` - see "Built in L2"); L3 built (2026-12-20:
idle, pause and longest stretch - see "Built in L3"); word loss looked into (2026-12-20:
`Right` 3 s, the final search over the whole stretch - see "Word loss"); L5 measured
(2026-12-21, on the i9: one live session on the CPU, two with `Hop` 1.04 s - see
"Several streams"); the revision at a stretch end built (2026-12-21, see "Revision").
Decided by the
user: live dictation
comes. Builds on
[native-asr.md](native-asr.md) (Qwen3-ASR and Parakeet TDT behind `IAsrTranscriber`,
both checked against transformers, Parakeet v3 also against NeMo).

## Goal

Text appears while someone speaks, a few words behind the voice, and the text that stays
is about as good as the offline transcription of the same audio. Typical use: dictating
a note, a measurement or a report on a phone or laptop, minutes long, with pauses.

Two kinds of text:

- **Tentative**: may still change; replaced on every update.
- **Committed**: never changes again in the stream. (After every stretch end the stream
  offers the stretch searched anew as a whole, as a separate event (`aseRevision`, see
  "Revision"); the consumer decides whether to use it. The committed text itself stays
  as it was.)

Lag, as the design gives it (worst case inside a stretch, without backlog; the opening of
a stretch adds `MinSpeechSeconds`, see Units and clocks):

- tentative: `Hop + compute`
- committed: `Hop + Right + compute`

where `compute` is everything an update does: resampler delay (2 ms), the last frame
window of a row (40 samples past its end, 2.5 ms), front end, encoder, the committed and
the tentative search, and the wait for the model lock. With the starting values of the
API (`HopSeconds` 0.5 s and `RightSeconds` 1.5 s, rounded to 0.48 s and 1.52 s) and the
encoder alone on the M5 Pro (0.35 s for a 6 s window, measured in L0a) that is at least
0.83 s and 2.35 s. (Since 2026-12-20 `RightSeconds` is 3 s, 3.04 s after rounding: the
committed lag is about 1.5 s longer - see "Word loss".)
Targets (decided 2026-12-16): tentative about 1 s, committed about 2.5 s; L0 measures
what the machines give.

Quality: the committed text of a dictation has no more word errors against the spoken
text than the offline transcription of the same audio, plus at most one per started
minute of audio (our bound, counted with `WordErrors` over the whole test clip; numbers
and units are reported apart, since the models write them differently).

Sessions of an hour run with bounded memory and without growing lag; several sessions
on one server share one copy of the weights.

Out of scope here: capturing the microphone and carrying the audio to the engine. That
is the consumer's part (browser, mobile app, desktop client, transport); the library
takes samples and gives text. A section below lists what a consumer has to provide.

## Model: Parakeet for the live text

Parakeet TDT (v3 or Ultra) is the live engine:

- Its decoder is tiny (an LSTM and the joint) and its search walks the encoder rows
  frame by frame; every token has a frame (80 ms each). The frame lets a stream commit
  text by time instead of comparing strings.
- On `de_long` (17.75 s) the encoder is the cost: 1.05 s (M5 Pro, FPC), 1.86 s (i9, FPC),
  2.06 s (i9, Delphi 13); decoding 0.03 s (M5 Pro) to 0.19 s (i9, Delphi 13).

Qwen3-ASR stays the offline model. Its decoder generates the whole text of a piece
autoregressively, so redoing it every few hundred milliseconds costs many times more, and
its text has no frame per token. It may serve as an optional second pass per stretch
(L6, in place of Parakeet's own revision).

## The problem: Parakeet is an offline model

The encoder of Parakeet TDT 0.6B v3 attends over the whole input (full attention), and the
front end normalises every mel bin over all valid frames of the input. A row computed
while the audio still grows is therefore not the row of the offline pass. Our own
reference data show how much: `de_cut` is the first 61,440 samples of `de_short`
(`asr-parakeet`). Already the features of frame 0 differ by up to 0.12 between the two
(the statistics of the input differ), the projected encoder rows by up to 0.78 (row 0),
2.52 (row 12) and 1.36 (row 40), and the first token (2445) sits on frame 12 in the whole
clip and on frame 15 in the shorter one; the texts differ in the second last word
("montiert" against "monter", the cut falls into it). So:

1. Rows near the end of the audio heard so far lack right context and are unreliable.
2. Whether rows further back settle, and how far back, is not known; the data above say
   they keep moving by more than rounding. L0 measures how much that matters for the
   tokens and their frames.
3. Re-encoding everything heard so far on every update costs time growing with the
   session; that is not possible for an hour.

## Design

### Units and clocks

- All positions are `Int64` sample counts at 16 kHz since the start of the stream; an
  interval is half open `[a, b)`.
- One encoder row is 8 front-end frames of 160 samples = 1,280 samples (80 ms) for the
  Parakeet checkpoints we load (`SubStages` = 3); another subsampling is refused by the
  stream until it is handled.
- `Hop`, `Left` and `Right` are whole rows: the options in seconds are rounded to the
  nearest row, halves up (0.5 s gives 6 rows = 0.48 s, 1.5 s gives 19 rows = 1.52 s);
  measurements report the rounded values.
- A **stretch** (below) starts on a row boundary; inside it, rows and front-end frames
  are counted from its start, so they lie on the grid of an offline pass over the
  stretch alone.
- Updates are driven by the audio, never by the wall clock or by how the audio arrived
  (see `Process`): an update is due when `e` (below) reaches the next multiple of `Hop`
  rows counted from the stretch start - 40 samples after the hop's last row, plus the
  resampler delay. The first update of a stretch is due one `Hop` after its start, at
  the latest one `Hop` after it opens (hops already due when it opens are processed at
  once, as a backlog), and the first words of a stretch reach the
  tentative text at most about `MinSpeechSeconds + Hop + compute` after their start.

### Audio in

`Transcribe` today resamples the whole input at once (a symmetric windowed sinc that
treats the audio outside the input as zero) and then divides it by its peak when the
peak exceeds 1. Neither works packet by packet. The stream needs:

- **A resampler with state**: the input position and phase carried across `Feed` calls,
  the input of the last half filter held back until the samples after it arrive, and a
  flush at `Finish` that treats the end as the offline resampler does. The half filter is
  `RESAMPLE_ZEROS / (RESAMPLE_ROLLOFF * lower rate)` = 32 / (0.94 * 16,000) = 2.13 ms when
  the lower rate is 16 kHz - a delay to add to the lag. Check: any packet sizes give the
  samples of one call over the whole input, bit for bit. Built in L2:
  `TInferResampler` (`mormot.ai.infer.audio`); `InferResample` runs on the same code.
- **A causal level rule** (our rule), on the resampled samples: the running peak of
  their absolute values; once it exceeds 1, every later sample is divided by it; earlier
  samples are not rescaled. Where the resampled audio never exceeds ±1 the stream sees
  the samples of the offline pass. Input within ±1 does not guarantee that: resampling a
  step can overshoot (a 48 kHz step from 0 to 1 gives about 1.088 at 16 kHz). Built in
  L2: `InferAudioLimitPeakRunning`.

### Features in

The front end is split in two:

- **Log-mel frames** of the stretch, each computed once as soon as its centred window
  (400 samples in 512) has all its samples, in stretch coordinates: zeros before the
  stretch start (as the offline front end pads its input) and the pre-emphasis started
  afresh there. These frames are kept unnormalised in double, as the offline code holds
  them before it normalises. When the stretch ends, the frames whose window reaches past
  the end are computed again with zeros after it, and the padding frame of the offline
  pass is added: the frames of a finished stretch are exactly those of an offline pass
  over its audio. Built in L2: `TInferMelStream` keeps the frames in double, as
  `LogMel` computes them (`Spectrum` and `MelRow` are shared, so the arithmetic is the
  same), and `InferNemoNormalize` is the normalisation of `Compute`, also used by it.
- **Normalisation**, applied to a window of frames when it is encoded. Options, to be
  measured in L0 against the offline features, rows and text:
  - **a)** statistics of the window (what the offline code does to its input);
  - **b)** running statistics of the stretch so far (each frame counted once, the
    sample variance with N - 1 as offline, `+1e-5` on the deviation);
  - **c)** statistics of the last N seconds (a ring of frames).
  None of them reproduces the offline features of a window that starts after the stretch
  start: the stream's frames there see the audio before the window (pre-emphasis,
  centred windows), an offline pass over the window alone sees zeros. a) uses the
  offline statistic, over the window's frames; b) and c) differ by design.

Frame and row counts follow the offline code: `valid` frames = samples div 160, `total`
= valid + 1 (the padding frame), rows `(n + 7) div 8` of each. While the stretch runs,
`e` is the number of rows whose eight frames are all computed; the last partial row and
the padding frame exist only once the stretch has ended.

### Windows

Every update (one `Hop` of new audio). Two positions are kept apart:

- `NextRow`: where the search goes on (a TDT step may jump up to four rows, so it may
  lie past what was committed and even past `e`);
- `CommitEnd`: up to which row the text is final, `min(NextRow, e)`; what is reported
  as committed audio.

```
          |<----- Left ----->|<--- commit --->|<-- Right -->|
rows:     ...................................................e
window:   [ max(0, CommitEnd - Left) ......................... e )
commit:                      [ NextRow ...... e - Right )
tentative:                                    [ .............. e )
```

1. Front end (frames, normalisation) and encoder on the window.
2. **Commit**, when `NextRow < e - Right`: the search goes on from its saved state and
   pauses at the first step whose row reaches `e - Right`. Its tokens are committed,
   `NextRow` and `CommitEnd` move on, the state is saved. Before `Right + 1` rows are
   heard nothing is committed.
3. **Tentative**: on a deep copy of the state the search goes on to `e` (from
   `NextRow`; nothing if `NextRow >= e`). Its tokens are the tentative text; the copy is
   dropped.

Nothing is decoded twice; a window never starts after `NextRow`.

### The search state (L1)

`TParakeetGreedy.Search` ran from the start token on row 0 to the end in one call; since
L1 it is one call of the resumable search. It calls `Predict` for a token only right
before the next step needs it - so only when rows and budget remain - a blank
keeps the predictor output of the token before it, and it has three ends: the rows run
out, the end token (v3: id 3; Ultra has none), and the length bound
(`MaxSymbols * RowCount(total frames)` steps, the start token counted); rows and bound
are checked before every step, the end token after the step that gives it. L1
makes the search resumable with an explicit state:

- the LSTM `h` and `c` of every layer and the predictor output of the last token that
  was predicted, or the token whose `Predict` is still due;
- `NextRow`, relative to the stretch;
- the steps taken in the stretch;
- the row of its last step;
- why it stopped: **paused** (it reached the stop row given by the caller; it goes on
  when more rows come), or **ended** (the end token, the budget, or the token limit).

Built in L1 (`mormot.ai.infer.model.parakeet`): `TParakeetState` holds these fields
and the networks' state (`Net`: the LSTM state and the predictor output, nil for zero),
`TParakeetRules` the tokens, the offline length bound or the per-row budget, and the
token limit with the tokens that give text; `TParakeetGreedy.Resume(state, stop row,
final, rules, steps)` goes on to the stop row, pausing there or - final - ending
(`pstRows`); a copy of the state is an independent (tentative) search, since `Resume`
allocates `Net` anew (its steps need arrays of their own: a copy of `TParakeetSteps`
shares them); an exception leaves the state as it was. `ParakeetCutFloor` gives `CutFloor`; `TParakeetSearch.SetRows`
gives the rows a step may read (a stream's window: a step outside raises an error),
`TParakeetDecoder.StreamRules` the stream's rules. The L1 checks run in
`tests/test.infer.parakeet.pas` (`ParakeetResumable`, `ParakeetResumableRows`).

**`CutFloor`** = `max(1, NextRow, 1 + row of the last step)`: the first row boundary a
stretch may end at without cutting into what the search has done. Every stretch end
below falls at or after it, except the one `Finish` makes (at the end of the audio).

**Budget** (our rule, causal): before a step on row `r` the steps taken in the stretch
must be fewer than `MaxSymbols * (r + 1)`, the start token counted. Offline the bound is
`MaxSymbols` times all rows of the input; the stream cannot know them, so it bounds by
the rows up to the step. Every stretch end is at least `r + 1` for every searched row,
so the stream's bound is never looser than the offline one of the same stretch; the two
decide alike as long as neither is reached (a chain of `MaxSymbols` steps on average per
row - not met by speech). A committed search that reaches the budget ends, and the
stretch ends at `CutFloor` (`Complete` false), as offline the length bound ends the
search.

`MaxNewTokens` of the options counts per stretch the tokens that give text, as
`TextIds` does offline: exactly `MaxNewTokens` of them is complete; the committed search
ends before a further one, and the stretch ends at `CutFloor` (`Complete` false; what the
search would have found on the rows before `CutFloor` is lost, as offline the rest of the
input). When the committed search ends on the end token, the stretch ends at `CutFloor`
too. The next stretch starts there - at least one row after the start of the one that
ended, so the stream always makes progress.

This holds for the committed search while the stretch runs. The **final search** - the
rest of a stretch whose end `c` is already decided (pause, longest stretch, `Finish`) -
runs on the rows before `c` only; an end it meets (end token, budget, token limit, rows
run out, also a last jump past `c`) ends the search, not the stretch: the rows up to `c`
give no more text, as offline, and the stretch still ends at `c`.

Only committed searches end stretches. The tentative search runs on a copy with the same
rules; when it reaches an end, it stops and its tokens are the tentative text.

### Text out

`TParakeetText.Decode` drops the space the first piece starts with, so decoding the new
tokens of each update alone would glue words (`Decode([▁Im]) + Decode([▁Bad, ezimmer])`
is "ImBadezimmer"). The stream decodes all committed tokens of the stretch and hands out
the part after the text it already gave (decoding a longer list of the same tokens only
appends); the tentative text is the decoding of committed plus tentative tokens minus the
committed text. Stretches are joined as `AsrJoin` joins pieces (a space, or none for the
languages written without).

### Stretches (endpointing)

A session is cut into **stretches**, each searched as if it were its own utterance.
Every cut but the one of `Finish` (below) is causal: it falls on a row boundary `c` with
`CutFloor <= c <= e`, never into what is committed or already searched and never past
what was heard. When a rule below asks for a cut while `CutFloor > e` (a jump of the
search past the heard rows), the cut waits for the update at which `e` reaches
`CutFloor` and falls there. All values are our rules, tuned in L3 on synthetic signals
(silence, a tone, noise, speech with pauses) and on the clips.

- **Quiet frames**: 10-ms frames of energy (sum of squares, as `AsrSplit`); a frame is
  quiet below `max(Floor, NoiseFactor * noise)`, where `noise` is the 10th percentile of
  the frame energies heard so far, at most the last 10 s, and 0 before 1 s of them
  (`Floor` is an absolute floor, so digital silence counts as quiet, also in the first
  frames). Built: `Floor` 1.6e-4 per frame (a mean square of 1e-6, -60 dBFS),
  `NoiseFactor` 10 (10 dB) - chosen on the clips: their room noise lies near -70 dBFS,
  their speech near -35 dBFS, and the pauses of `de_dictation` are found.
- **Idle**: the stream starts idle; no stretch is open, and only the audio a stretch
  could still start in is kept: `PreRoll` (e.g. 0.3 s) plus `MinSpeechSeconds` (e.g.
  0.2 s) plus one row. The idle rule runs frame by frame over all heard audio (not per
  update): a stretch opens at the frame that completes `MinSpeechSeconds` of
  consecutive non-quiet frames, starting at the row boundary at or before `PreRoll`
  ahead of the first of them - but not before the start of the stream or the end of the
  previous stretch. Long silence keeps the stream idle: no stretches, no events, no
  cost. After a pause the idle rule judges the frames from the cut on again.
- **Pause**: an open stretch ends after `PauseSeconds` (e.g. 0.8 s) of quiet frames in a
  row after the sound that opened it (the pre-roll is not looked at; a stretch opened at
  once after a longest-stretch cut is looked at from its start), at the row boundary
  nearest the middle of the pause (halves up), or at `CutFloor` if that lies later
  (the search may already have passed the middle: a long `Right` makes that rarer, a
  jump of up to four rows and a pause noticed up to one `Hop` late make it possible);
  the stream turns idle.
- **Longest stretch**: on the first update at which the open stretch is `MaxStretchSeconds`
  (e.g. 30 s) long or longer without a pause, it ends at the quietest row boundary of
  `[CutFloor, e - 1]` - by the energy of the four frames around it, two either side;
  `e` itself is left out, as the frames after it may not be heard yet (ties: the latest);
  at `CutFloor` when `CutFloor > e - 1`. The next stretch opens there at once.
- A cut `c` is fixed when it is decided; the final search (above) then commits the rest
  of the stretch (its right context is the pause or what was heard) - for a pause or a
  longest-stretch cut over frames computed afresh from the stretch's own audio up to
  `c`, encoded as one window from the stretch's first row, as offline (since
  2026-12-20; before, the window began at `CommitEnd - Left` - see "Word loss") (a cut at the end of a committed search has nothing left to search,
  as in L2) - the search state is
  reset, and the next stretch starts with no left context from the old one. The audio
  after the cut is kept for it.
- `Finish` ends the open stretch at the end of the audio, whatever `CutFloor` is (a
  waiting cut included): the final search runs over the valid rows of the stretch, the
  last partial row included, with the length bound from its total frames - as an offline
  pass over its audio (the frames computed afresh and encoded from the first row, as for
  a cut).
- The vad head of Parakeet Ultra stays unused (native-asr.md, B4): its wiring has no
  oracle.

The stream keeps the audio of the open stretch from its start (built so in L3: a pause or
longest-stretch cut searches its own audio again), the frames from `CommitEnd - Left` on, the tokens of the open stretch and the idle audio above: memory is bounded
by the longest stretch, not by the session. (The revision of a stretch (see "Revision")
runs at the stretch's end on its audio, so it keeps nothing longer. With L6 on,
the whole audio of the stretches waiting for their second pass would be kept, at most
`MaxPendingRevisions` of them; when more end, the oldest waiting one gets no second
pass. The waiting revisions come before `aseFinished`.)

### Cost

Encoder time of one window, measured in L0a (`demos/asr/window-bench --time`, best of
three after a warm-up, `de_long`, CPU, default threads; on Windows with power throttling
switched off):

| Machine | window 2 s | 4 s | 6 s | 8 s | 17 s |
|---|---|---|---|---|---|
| M5 Pro, FPC | 0.12 s | 0.24 s | 0.35 s | 0.47 s | 1.08 s |
| i9, FPC | 0.13 s | 0.22 s | 0.32 s | 0.44 s | 1.11 s |
| i9, Delphi 13 | 0.13 s | 0.24 s | 0.38 s | 0.51 s | 1.21 s |
| Snapdragon X Elite, FPC 3.3.1 | 0.29 s | 0.51 s | 0.83 s | 1.14 s | 2.78 s |

About 0.055 to 0.06 s per second of window on the M5 Pro and the i9 (the M5 Pro gave 0.055 in
an earlier run of the same build); the front end adds about 0.012 s per second (and is
computed once per frame in a stream). An update costs `(Left + Hop + Right) * 0.06 s`,
per second of audio that divided by `Hop`: with the starting values below (window 6 s,
`Hop` 0.48 s) about 0.75 s per second of audio: one session per machine on the CPU of these two,
since the encoder calls of all sessions are serialised. The simulation measures 0.64 s
per second for these values on `de_long` (column `enc/s`, every update encoded; the
windows near the start are shorter). Two sessions (decision 3) need about 1.5 s per
second and do not keep up; levers: a longer `Hop` (with `Hop` 1.04 s and a window of
6.5 s about 0.38 s per second, but a tentative lag of about 1.4 s), Q8_0 encoder
weights, or the encoder on the GPU (L4). L5 measured it ("Several streams"):
two streams cost twice one and fall behind at the default hop; with `Hop` 1.04 s they keep up
on the i9. (An earlier estimate of 1.86 s for the whole
clip on the i9 came from a run slowed by Windows power throttling over SSH.)

## Measurements (L0a, 2026-12-16)

`demos/asr/window-bench` simulates the windows over the existing offline code: the
unnormalised frames of a whole clip (one stretch) in double, windows
`[CommitEnd - Left, e)` cut out of them every `Hop`, normalised by option a, b or c,
encoded; the committed rows of all windows put together and searched once - the
committed search of a stream that carries its state from window to window (it reads
every row from the window that committed it; `CommitEnd` comes from the search over the
rows committed so far). A stretch that ends on the end token is followed by a new
search from `CutFloor`, as above (the windows and the normalisation stay those of the
clip; the final search ends on it); no measured setting met an end token (column
`ends` 0 everywhere). Every update is encoded, also those with nothing to commit yet (column
`windows`). The bench differs from a stream where no measured case reaches: the step
bound is the offline one, there is no token limit, and the audio peak is limited over
the whole clip. A window over the whole clip (`--left 30 --right 30`) gives the offline
features, rows and text exactly with options a and b; option c (the last 10 s) changes
the features and rows of `de_long` but not its text. Measured on the M5 Pro (FPC) on
the two clips (4.95 s and 17.75 s; the offline text of both equals what was spoken),
`Left` 1.04 to 8 s, `Right` 0.48 to 3.04 s (rounded to rows), `Hop` 0.48 and 1.04 s on
`de_long`, `Hop` 0.48 s on `de_short` (raw output kept with the run, not in the
repository):

- **`Right` of 0.48 s does not work**: 16 to 37 of the 39 words of `de_long` differ from
  the offline text at `Hop` 0.48 s (4 to 15 at `Hop` 1.04 s); the rows near a window's
  end are far off. From about 1 s on, the text is close: `de_short` equals the offline
  text with every `Left` and every `Right` of 1 s or more; `de_long` differs in 1 to 10
  words.
- **Many differences are how numbers are written** (at `Right` of 1 s or more about a
  third to a half of the word differences): the windows give "15 mm", "6" and
  "7.30 Uhr" where the offline pass writes "fünfzehn Millimetern", "sechs" and "sieben
  Uhr dreißig" (the model decides the form from the context it sees). With option a,
  `Hop` 0.48 s, `Left` 2, 4 or 8 s and `Right` 1.52 or 2 s, every other word is right
  (one lower-case "arbeiten" aside); with `Hop` 1.04 s one of these settings writes
  "dreißig Uhr" with a second "Uhr" and two write "arbeiten". Options b and c do not
  hold this: at `Hop` 0.48 s in the same settings both write "Durchschmesser" at
  `Left` 2 s, and with b at `Left` 4 s the text stops after "ab sieben." Such a stop
  also comes with option a outside these settings (`Left` 1.04 s; `Left` 4 s with
  `Right` 1.04 s; `Hop` 1.04 s with `Left` 8 s and `Right` 3.04 s). It is not the end
  token: the search that carries its state gives no text on the last rows (in the two
  cases of b the windows searched alone have fewer word differences).
- **The normalisation option decides little and not for b or c**: on `de_long` at
  `Hop` 0.48 s and `Right` 1.52 s, b brings the features closest (rms 0.20 against 0.23
  for c and 0.23 to 0.30 for a) but not the text (above); on `de_short` with `Left` 4
  or 8 s the three are equal (rms 0.197).
- **Encoder rows of a window stay far from the offline rows** even with long context
  (relative difference about 0.42 at `Left` 8 s, `Right` 2 s): the full attention over
  the whole clip shapes every row; the search is robust to it.
- **Searching every window alone from the start token is mostly worse** than carrying
  the state: on `de_long` at `Hop` 0.48 s and `Right` of 1 s or more, 3 to 24 word
  differences against 2 to 10; on `de_short` 0 to 2 against none.

Starting defaults: `Hop` 0.48 s, `Left` 4 s, `Right` 1.52 s, option a (the offline
statistic, no state; b and c are kept for L0b). Lag by the design's worst case (above):
about 0.83 s tentative and 2.35 s committed on the M5 Pro (window 6 s: 0.35 s encoder);
measured per token in L0b (below). Two clips are too few
to tune more finely; the new recording (decision 5, `de_dictation`, 160 s) is there for
L0b and L3. The Snapdragon laptop (measured on 2026-12-21, row above) needs about 0.13 to
0.16 s per second of window, two and a half times the others; see "Several streams" for
what that means for a live session there.

## Measurements (L0b, 2026-12-17)

`demos/asr/window-bench` now also runs the stream's search with the resumable search of L1:
per update the committed search goes on from its state on the window's rows to `e - Right`
and pauses, a tentative search on a copy of the state goes on to `e`, at the end of the
clip the final search; a committed search that ends (end token, per-row budget) ends the
stretch at `CutFloor` and a new search goes on there (no end token met: column `ends` 0
everywhere; a stop by the per-row budget is not counted and so not ruled out - speech is
not expected to reach it, `MaxSymbols` steps per row on average). The clip is still one stretch (no pause rule before L3). Its committed text
equals that of the joined search of L0a token for token in every measured setting (54 on
`de_short` and `de_long` with options a, b and c, 9 on `de_dictation` with option a, those
with `Left` 4 s twice), so
the word numbers of L0a stand. New: the lags and how often the tentative text is taken
back, per text token of the committed text, from the end of its encoder row: **commit** to
the update that committed it, **tentative** to the first update from which every later
update shows it unchanged; an update happens at `e` (the 40 samples and the resampler
delay left out), the last one at the end of the clip, plus its measured time (encoder and
searches). M5 Pro, FPC, CPU, option a,
`Hop` 0.48 s, `Left` 4 s:

| Clip | `Right` | commit lag mean / max | tentative lag mean / 90 % / max | updates taking back | word edits vs offline | encoder s per audio s |
|---|---|---|---|---|---|---|
| `de_short` (4.95 s) | 1.04 s | 1.30 / 1.66 s | 0.41 / 0.78 / 1.26 s | 4 of 11 | 0 of 8 | 0.36 |
| | 1.52 s | 1.64 / 2.20 s | 0.38 / 0.70 / 1.26 s | 4 of 11 | 0 of 8 | 0.36 |
| | 2.00 s | 1.89 / 2.60 s | 0.37 / 0.70 / 1.26 s | 4 of 11 | 0 of 8 | 0.36 |
| `de_long` (17.75 s) | 1.04 s | 1.53 / 1.78 s | 0.69 / 1.13 / 1.69 s | 21 of 37 | 9 of 39 | 0.59 |
| | 1.52 s | 1.99 / 2.29 s | 0.65 / 1.09 / 1.97 s | 21 of 37 | 4 of 39 | 0.63 |
| | 2.00 s | 2.45 / 2.80 s | 0.97 / 2.06 / 2.55 s | 23 of 37 | 3 of 39 | 0.66 |
| `de_dictation` (160.34 s) | 1.04 s | 1.57 / 1.80 s | 0.84 / 1.47 / 1.80 s | 162 of 335 | 94 of 249 | 0.70 |
| | 1.52 s | 2.10 / 2.31 s | 0.96 / 1.74 / 2.30 s | 177 of 335 | 62 of 249 | 0.77 |
| | 2.00 s | 2.60 / 2.83 s | 1.19 / 2.26 / 2.82 s | 190 of 335 | 57 of 249 | 0.82 |

- **Committed**: the lag is about `Right` plus half a `Hop` plus the update's time, its
  maximum within the design's worst case (`Hop + Right + compute`). With `Right` 1.52 s the
  mean stays at about 2 s on the longer clips (1.64 s on `de_short`) and the maximum below
  the 2.5 s of the target; with 2 s the mean of the longer clips reaches the target and
  the maximum passes it.
- **Tentative**: the mean lag is below about 1 s with `Right` up to 1.52 s; the 90 % and
  the maximum are not (at 1.52 s the 90 % is 0.70, 1.09 and 1.74 s on the three clips,
  the maximum 1.26, 1.97 and 2.30 s). Measured to the update from which a token
  stays, this is longer than the design's worst case for its first showing
  (`Hop + compute`): a token shown early and taken back counts from its last showing. On the two longer clips about half of the
  updates take back tokens an earlier update showed: the tentative text flickers.
- **`de_dictation` as one stretch** (160 s without the cuts of L3): the offline pass over
  the whole clip in one piece is itself far from what was spoken (104 word edits of 269,
  many of them the form of numbers: the transcript writes them as words, the model mostly
  as digits); the stream with `Right` 1.52 s has 90. With `Left` 8 s and `Right` 1.04 s
  (a first run of the day, with an earlier build of the bench; the timings of a setting
  vary between runs: the defaults gave 2.08 and 2.10 s mean commit lag, 0.74 and 0.77
  encoder s per audio s) the stream has 64 word edits against offline (commit lag mean
  1.81 s), but its encoder needs 1.21 s per second of audio: slower than real time on this
  CPU.
- **Numbers break**: the committed text mixes digits and words inside one number
  ("kostet 4 neunundachtz9,90 Euro" where the offline pass writes "489,90"; with `Right`
  2 s still "vier hundert neunch9,90"). Likely where two updates commit parts of the
  number and their windows chose different forms; the bench output does not show which
  update committed which token, so that is not shown yet. Open for L2/L3 (not decided: a
  longer `Right`, or holding the commit inside a number).

Defaults kept as the starting values: `Hop` 0.48 s, `Left` 4 s, `Right` 1.52 s, option a.
At these values options b and c did not bring the text closer on `de_long` (L0a; elsewhere
c sometimes does, e.g. 2 instead of 4 word edits at `Left` 2 s, `Right` 1.04 s) and would
carry state; `Right` 1.04 s has clearly more word errors, 2 s passes the commit target. The
commit lag meets its target; the tentative lag only in the mean; the quality bound
(Quality, above) is **not** shown: on `de_long` the stream has 4 word errors against the
spoken text where the offline pass has none (bound: one more), mostly the form of numbers,
which the bench does not report apart yet; on `de_dictation` 90 against 104. L2 and L3 have
to show it with stretches and numbers counted apart. The Snapdragon laptop: see "Several
streams".

## Built in L2 (2026-12-18)

`TNativeAsrParakeet` implements `IAsrStreamer`; `OpenStream` gives a
`TNativeAsrParakeetStream` (`mormot.ai.asr.native`). What it does, in the terms above:

- **Audio in**: `Feed` takes the packet under a short lock of its own (all or nothing, see
  API); `Process` takes what was fed, resamples it (`TInferResampler`), applies the
  running peak rule and feeds the open stretch's `TInferMelStream`.
- **Updates**: one at every `Hop` rows of the stretch whose eight frames are computed; all
  that are due run in one `Process`, in audio order. An update encodes the window
  `[max(0, CommitEnd - Left), e)` with option a (the window's own statistics, as
  `InferNemoNormalize` over its frames) only when it commits; the tentative search of the
  last update encodes it if that update did not.
- **Stretch ends in L2**: only a committed search that ends (end token, per-row budget,
  token limit) ends a stretch, at `CutFloor` - once `e` reaches it, as above; the next
  stretch starts there with its own `TInferMelStream` over the audio kept from the cut on
  (zeros before it, the pre-emphasis started afresh). `Finish` ends the last stretch at
  the end of the audio after the final search with the offline length bound
  (`MaxSymbols` times the rows of its total frames, the per-row budget off). The pause and
  longest-stretch rules come with L3: until then a session without such an end is one
  stretch, and the frames of its windows, its tokens and its search grow with it. One
  consequence seen on `de_dictation`: with the default `MaxNewTokens` of 512 the stretch
  reached the token limit after 99.7 s, inside a word ("Euro net" for "Euro netto."),
  and the next stretch started without left context.
- **Memory**: the audio is kept from `CommitEnd` of the open stretch on (a cut falls at or
  after it; released in steps of a second, also when a stretch opens), the frames from the
  window start on; the resampler and the frame stream hold only what their next outputs
  read.
- **The model lock**: `Process` holds the transcriber's lock while it encodes and searches,
  so streams and `Transcribe` calls of one transcriber take turns.
- **Positions**: `CommittedSeconds` is the end of `CommitEnd` (at most the audio heard; also
  while a cut waits), the cut when a stretch has just ended; `BacklogSeconds` is the audio
  fed (at the input rate) minus `CommittedSeconds`. `Feed` refuses packets while it is
  `MaxBacklogSeconds` or more (see API).
- **Ownership**: the stream holds an interface reference to its transcriber; open it
  through `IAsrStreamer` (an instance no interface holds would be freed with the stream).
- **Not in L2**: the options of L3 and L6 (`PauseSeconds`, `MinSpeechSeconds`,
  `PreRollSeconds`, `MaxStretchSeconds`, `MaxPendingRevisions`) are not in
  `TAsrStreamOptions` yet; `aseRevision` is declared and never given; no idle state (a
  stream that has heard audio always has an open stretch).

Checks (`tests/test.infer.audio.pas`, `tests/test.infer.parakeet.pas`, `ParakeetStream`,
v3 and Ultra):

- `TInferResampler`: packets of 1, 159, 160, 161, 1,279, 1,281, 100,000 samples and random
  sizes at 16, 44.1, 48, 8, 22.05 and 44.099 kHz, impulses on packet borders: the samples
  of `InferResample`, bit for bit, and no output later than about 36 periods of the lower
  rate after its input arrived; `InferResample` itself unchanged (checked once outside the
  suite: the SHA-256 of its output at seven rates before and after the refactoring).
- `TInferMelStream`: random packets give the frames of `LogMel` bit for bit, each as soon
  as its window has arrived, also with frames dropped, without pre-emphasis and with a
  window as long as the DFT.
- The stream against offline (`Left` and `Right` 300 s, so the only committed search is the
  final one): the text and tokens of `Transcribe` on `de_short` and `de_long`, the rows of
  the last window equal to those of the offline features bit for bit, and the text at
  48 kHz too. Counterproof: normalising one frame fewer keeps the text but breaks the rows.
- Determinism on `de_long` with the defaults: packets of 1,600 and of 640 samples with
  `Process` after each give the same events (compared while no stretch ends early - none
  does on `de_long`); random packets with `Process` every second and everything fed before
  `Process` give the same committed text and stretches.
- The token limit (`MaxNewTokens` 3): stretches of at most three tokens, some not
  complete, following each other from 0 to the end, their texts joined as `AsrJoin` joins
  them.
- A stretch waiting for its cut (`CutFloor` past `e`): no run of the checkpoints made one
  (`de_long`, `Right` of 0 to 3 rows, 1 to 4 tokens a stretch: the token limit and the
  end token ended them inside the rows searched), so the test sets the search's end by
  hand - ended, its last row past `e` - and then `NextRow` at the cut: while waiting
  `CommittedSeconds` moves on with `e`, the stretch ends at the cut, the next one goes on
  to the end of the audio. Counterproofs: keeping `CommitEnd` while waiting, or not
  publishing it, fails the test.
- Options and input refused (rates, rows, backlog, NaN, after `Finish`); `Feed` all or
  nothing at the backlog; no audio gives `aseFinished` alone, silence one stretch without
  text.
- Against the simulation of L0b: `demos/asr/dictate --max-tokens 2000` on `de_dictation`
  commits the text of `window-bench` at the defaults, character for character (1,637
  characters).

## Measurements (L2, 2026-12-18)

`demos/asr/dictate` (M5 Pro, FPC, CPU, defaults: `Hop` 0.48 s, `Left` 4 s, `Right` 1.52 s,
option a), packets of 20 ms, `Process` after each; the commit lag of an update is the audio
fed minus `CommittedSeconds` plus the time of that `Process` (as fast as it goes), or the
wall time since the start minus `CommittedSeconds` (`--realtime`):

| Clip | feeding | `Process` per audio second | `Process` per update mean / max | commit lag mean / 90 % / max |
|---|---|---|---|---|
| `de_dictation` (160.34 s) | as fast as it goes | 0.76 s | 0.36 / 0.39 s | 1.84 / 1.92 / 1.92 s |
| `de_long` (17.75 s) | real time | 0.65 s | 0.30 / 0.35 s | 1.75 / 1.89 / 1.89 s |

One session keeps up on this CPU; the commit lag stays below the 2.5 s target. (This lag is
measured per update to the end of the committed audio; L0b measured per token from the
end of its row, so the numbers are not the same quantity.) The tentative lag per token is
measured by `window-bench` (L0b), whose committed text the stream reproduces.

## Built in L3 (2026-12-20)

The stretch rules above in `TNativeAsrParakeetStream`, the quiet rule in `TAsrQuiet`
(`mormot.ai.asr`, with `AsrFrameEnergy`); the defaults `PauseSeconds` 0.8,
`MinSpeechSeconds` 0.2, `PreRollSeconds` 0.3, `MaxStretchSeconds` 30.

- **Idle**: the stream starts idle. `Process` judges every whole 10-ms frame once, in
  order (the partial last frame of the audio is not); while idle it runs the idle rule
  and keeps the audio from `PreRoll` and a row before the current run of non-quiet frames
  on (not before the last end), released in steps of a second. Silence gives no events;
  `CommittedSeconds` is the end of the frames judged. Since a stretch starts `PreRoll`
  before its sound, rounded down to a row boundary (up to a row more), its `StartSeconds` may lie before an earlier
  `CommittedSeconds` - the audio there gave no text before. `CommittedSeconds` never moves
  back, so in the first updates of such a stretch it stays ahead of `CommitEnd` (and the
  commit lag measured from it is that much shorter) until `CommitEnd` passes it.
- **Open stretch**: its audio is kept from its start (a pause or longest-stretch cut runs
  the final search over it), so memory is bounded by `MaxStretchSeconds`, a hop and the
  second of the release step and a packet; when it opens, it holds its pre-roll and all
  audio heard since its sound began - plus the input not yet taken by `Process`, at most
  `MaxBacklogSeconds` and a packet (a stream far behind takes it all at once into the
  open stretch). The rules run in each update after its committed search, a
  pause first: a cut at or before `e` falls in that update, a later one waits as in L2.
- **Order in an update**: the committed search; if it ends, the stretch ends at
  `CutFloor` (L2); else the pause rule over the frames up to `e`, else the
  longest-stretch rule. A pause turns the stream idle, the other ends open the next
  stretch at once.
- `Finish` while idle gives no stretch end; a run of non-quiet frames shorter than
  `MinSpeechSeconds` at the end opens none.

Checks (`tests/test.infer.asr.pas` `Quiet`, `tests/test.infer.parakeet.pas`
`ParakeetStretches` and the adapted `ParakeetStream`, v3 and Ultra):

- `TAsrQuiet` against a recomputation from scratch (insertion sort over the history) on
  3,500 frames of silence, ties, sound and values around the floor; the floor alone
  before 100 frames; a negative energy refused.
- The options refused: pause and speech of less than half a frame, a negative or not
  finite pre-roll, a longest stretch not past `Right`, lengths over an hour.
- Bursts of noise (amplitude 0.1) between digital silence, against the rules written
  apart in the test (`RuleStretches`, itself checked against boundaries worked out by
  hand): a stretch from the pre-roll to the middle of the pause, a gap shorter than the
  pause inside a stretch, a burst shorter than `MinSpeechSeconds` giving none, a burst
  in the first 100 ms, a pre-roll longer than the pause (the second stretch starts at the
  first one's end); the same stretches for packets of 1,600 samples, random packets
  with `Process` every second and everything fed first.
- A minute of silence (a stream of `Right` 19 rows): no stretch, `Feed` never refuses at a backlog of 3 s, the audio
  kept below the pre-roll, the speech rule, a row and a second.
- `de_long` with 2 s of silence after it, `Left` and `Right` 300 s (no committed search
  before a cut): with the default pause one stretch (0.80 to 17.52 s), with a pause of
  0.4 s two (0.80 to 13.12 s, 13.12 to 17.28 s, the second at the first one's end) -
  the boundaries of the rules, and the text and tokens of each stretch those of
  `Transcribe` on its own audio (hop 1.2 s); with the pause of 0.4 s the same stretches
  with a hop of 0.48 s.
- The longest stretch (4 s, no pause, from row 0) on `de_long`: each cut at the update at
  54 rows, every later boundary up to `e - 1` louder than the cut and none from `e - 16`
  on (where `CutFloor` lies at the latest with `Right` 19 rows: the search steps only from
  rows before `e - 19`, at most four rows a step) quieter, the cut not before `e - 19`
  (the committed search paused there, so `CutFloor` is not earlier); the boundaries
  `e - 19` to `e - 17` before the cut are not checked, as `CutFloor` may lie among them. The next stretch
  at the cut, at least four stretches and the audio kept below the stretch, a hop, a row,
  the release second and a packet (seen: six stretches, at most 68,800 samples, 4.3 s).
- The L2 checks run with a pre-roll back to the start and no pause where they need one
  stretch from row 0 (stream against offline, the waiting cut, the token limit); silence
  now gives `aseFinished` alone.
- Counterproofs (each fails the test): no release of audio while idle (960,000 samples
  kept), the pause looked for from the stretch start, the longest-stretch cut at
  `CutFloor`, the middle of the pause rounded down; a stretch starting before the last end
  reads audio already released (an access violation in the test).

## Measurements (L3, 2026-12-20)

`demos/asr/dictate` (M5 Pro, FPC, CPU, defaults, packets of 20 ms; new options `--pause`,
`--min-speech`, `--pre-roll`, `--max-stretch`, `--backlog`, `--loop n --gap s` - the file n
times with digital silence after each, the audio not held in memory - and `--flood`, which
feeds until `Feed` refuses and only then calls `Process`); peak memory from
`/usr/bin/time -l`:

| Session | audio | `Process` per audio s | commit lag mean / 90 % / max | stretches | refused | peak memory |
|---|---|---|---|---|---|---|
| `de_dictation` | 160.34 s | 0.57 s | 1.67 / 1.91 / 1.92 s | 12 | 0 | 5.09 GB |
| 3 times, gaps of 4 s | 493.02 s | 0.57 s | 1.68 / 1.91 / 1.91 s | 34 | 0 | 5.09 GB |
| the same, `--flood` | 493.02 s | 0.58 s | 4.72 / 8.14 / 9.39 s | 34 | 58 | 5.09 GB |
| 22 times, gaps of 4 s | 3,615.51 s | 0.58 s | 1.68 / 1.91 / 1.92 s | 243 | 0 | 5.09 GB |

- **Long session**: an hour keeps the memory and the lag of 160 s; `Process` per audio
  second stays the same (pauses and gaps cost nothing while idle).
- **Behind**: with `--flood` `Feed` refused 58 packets; the backlog `Process` reported
  was at most 8.08 s - measured after its commits, so before them it reached the limit
  (`Feed` takes a packet while the backlog is below 10 s: at most 10 s and a packet). The
  committed text is the same as fed in real time, character for character (refused
  packets are fed again, so no audio is lost).
- **Stretches on `de_dictation`**: the 11 pauses of the rules (as `RuleStretches`
  computes them) and one longest-stretch cut inside the stretch from 45.6 to 89.4 s.
- **Pre-roll** (`de_dictation`; word edits against the spoken text, 269 words, and against
  the offline pass of `transcribe`, which itself has 100 against the spoken text; on
  `de_long` 4 or 6 edits of 39 for every value):

| `PreRollSeconds` | against spoken | against offline | "Baustellenbericht" | "zwölf Pressfittings, Bogen 90 Grad" | "Gefälle" | "24 Stunden" | end of `de_long` |
|---|---|---|---|---|---|---|---|
| 0.3 | 85 | 63 | lost | kept | lost | garbled | kept |
| 0.5 | 87 | 54 | kept | lost | kept | kept | lost |
| 0.75 | 99 | 59 | kept | lost | lost | garbled | kept |
| 1 | 88 | 53 | kept | lost | kept | garbled | lost |
| 1.5 | 86 | 57 | kept | lost | kept | garbled | kept |

  (Spot checks of words the offline pass has, not a full count; "garbled" is e.g.
  "vierdzwierst"; the end of `de_long` is "ab 7.30 Uhr durchgeführt werden", lost as
  "ab sieben.".) The pre-roll moves the row grid of the stretch, and with it every window.
  Words are lost where the windowed search commits an end of a sentence or skips a word
  start that the offline pass keeps: at 0.3 s the first committed search reads a window
  of 1.92 s that starts right before "Baustellenbericht"; at 0.5 s on `de_long` later
  windows commit "ab sieben." after an earlier tentative "ab 7.30 Uhr durchgeführt", and
  the search gives no token for the rest (with `Right` 3 s a second mechanism takes the
  same words, the final search - see "Word loss"). `Transcribe` on the audio of these stretches
  keeps the words. The losses move with the grid and no value avoids them; the default
  stays 0.3 s, the value of the concept, since no other value is better on both clips.
  These losses are part of the open quality bound below, not of the stretch rules.

- The quality bound is still not shown: against the spoken text the stream (85 to 99) is
  even nearer than the offline pass (100), because both mostly differ in number forms -
  but the stream loses words the offline pass has (above), and the number breaking of L0b
  ("vier hundert neunundachtzig,90") remains. (The losses: see "Word loss" below.)

## Word loss (2026-12-20)

After L3 the stream lost words the offline pass has (see the pre-roll table above).
Looked into before L5; what was found and changed:

**Where the words went** (a diagnostic run that prints every update's window, the
committed steps with their rows and the tentative text, next to the steps of an offline
pass over the stretch's audio; not in the repository):

- **The first word of a stretch**: at a pre-roll of 0.3 s on `de_dictation` the first
  committed search reads a short window whose left edge lies right before
  "Baustellenbericht"; it commits blanks up to the word and steps over it. An earlier
  tentative text had the word.
- **A committed end of a sentence**: on `de_long` at `Right` 1.52 s and a pre-roll of
  0.5 s the windows commit "ab sieben" and then "." (a later window than the one whose
  tentative text read "ab 7.30 Uhr durchgeführt"); the final search after it gives no
  token for the rest.
- **The final search**: it ran over a window from `CommitEnd - Left` to the cut,
  normalised by its own statistics. On `de_long` at `Right` 3 s and a pre-roll of 0.3 s
  the stream had committed up to "Donn" and the tentative text read "ab 7.30 Uhr
  durchgeführt werden."; the final search gave "erstag ab sieben." and then only blanks
  up to the end of its rows (it stopped on its rows, not on the end token). The same
  mechanism took "Gefälle" on `de_dictation` at `Right` 1.52 s (a pause cut, its final
  search over a window from `CommitEnd - Left` to the cut).

**Context swept** (`dictate`, M5 Pro, the defaults of L3 but the context; word edits on
`de_dictation` against the offline pass of `transcribe` and against the spoken text, 269
words):

| `Left` / `Right` | against offline | against spoken | commit lag mean / max | `Process` per audio s | "Baustellenbericht" | "Gefälle" | "24 Stunden" |
|---|---|---|---|---|---|---|---|
| 4 / 1.52 s | 63 | 85 | 1.66 / 1.91 s | 0.56 s | lost | lost | lost |
| 4 / 2 s | 48 | 85 | 2.08 / 2.42 s | 0.60 s | lost | kept | kept |
| 4 / 3 s | 38 | 79 | 2.92 / 3.53 s | 0.68 s | kept | kept | kept |
| 8 / 1.52 s | 65 | 75 | 1.77 / 2.17 s | 0.78 s | lost | kept | kept |
| 300 / 1.52 s | 66 | 75 | 1.90 / 3.64 s | 1.05 s | lost | kept | lost |
| 300 / 3 s | 49 | 69 | 3.10 / 5.16 s | 1.06 s | kept | kept | kept |

(`Right` 3 s is 38 rows, 3.04 s. "zwölf Pressfittings, Bogen 90 Grad" was kept in every
row; "Fehlerstromschutzfallter" (a slip of the tongue in the recording) and "Dichtschlämme"
came out wrong in every row - not a loss of the stream. The offline pass is no yardstick for the spoken text: it has 100 edits against
it.) A longer `Right` gives the first window enough audio to commit the first word; a
longer `Left` costs up to twice the time and gains little. The end of `de_long` came and
went between the settings - by both mechanisms above; the context settings moved the
window of the final search (from `CommitEnd - Left`) but did not remove either.

**Changed**:

- `ASR_STREAM_RIGHT` is 3 s (38 rows; user decision 2026-12-20). The commit lag rises to
  about 2.9 s mean and 3.5 s at most, past the target of about 2.5 s; the floor of
  `MaxBacklogSeconds` with the defaults is now 3.6 s.
- The final search encodes the whole stretch from its first row, as offline (the stretch's
  audio is kept anyway): for a pause or a longest-stretch cut over the frames computed
  afresh up to the cut, at `Finish` over the frames of the stretch's audio computed
  afresh (the stream's own frame store has dropped the frames before its window).

**Tried and dropped**: holding a punctuation mark back from the commit until the next word
is committed (or until it lies a further `Right` back). Measured with `Right` 3 s and the
new final search it changed only punctuation and the form of one number ("6" against
"sechs") on
`de_dictation` (75 against 76 edits against the spoken text, the same on `de_long`) and
raised the most commit lag from 3.53 to 3.91 s; it helped in one case only, with the old
`Right` of 1.52 s. Not built in (user decision 2026-12-20).

**Measured** (`dictate`, M5 Pro, the new defaults; `de_long` at the pre-roll of 0.3 s and
0.5 s, word edits of 39 against the spoken text):

| Setting | `de_dictation` against offline / spoken | commit lag mean / max | `Process` per audio s | `de_long` 0.3 s / 0.5 s |
|---|---|---|---|---|
| L3 (`Right` 1.52 s) | 63 / 85 | 1.66 / 1.91 s | 0.56 s | 4 / 6, the end lost at 0.5 s |
| `Right` 3 s, final search over the whole stretch | 42 / 76 | 2.92 / 3.53 s | 0.70 s | 2 / 4, the end kept |

On `de_dictation` "Baustellenbericht", "Gefälle", "zwölf Pressfittings", "24 Stunden",
"Fliesen" and "489,90" now come through; "Position 3,2" is lost instead ("Position drei
Komma Vorwandelement"; kept at `Right` 1.52 s and offline), and the final search over the
whole stretch turns "9. Januar 2027" (`Right` 3 s with the old final search) into "9. Januar
2020" (spoken: "zweitausendsiebenundzwanzig"). The commit lag and the
`Process` time per update (at most 0.47 s) are measured on the updates only; a stretch
end is a `Process` of its own, which `dictate` now times apart (`Right` 3 s, a later run
of the same build):

| Final search | `Process` per stretch end on `de_dictation` (12) mean / 90 % / max |
|---|---|
| window from `CommitEnd - Left` (before) | 0.91 / 1.04 / 1.17 s |
| the whole stretch | 1.25 / 1.59 / 2.84 s |

The updates after a stretch end wait that long; the backlog stayed at 3.52 s at most. Parakeet Ultra still loses "Uhr dreißig" at the end of
`de_long` with the defaults ("ab sieben. durchgeführt werden.", 6 edits; found in the
test log, not looked into).

Checks (`tests/test.infer.parakeet.pas` `ParakeetStream`, v3 and Ultra): `de_long` with the
defaults gives one stretch ended by the end of the audio; the rows of its final search are
those of the stretch's own audio encoded offline, bit for bit, and its text that of the
other runs with the defaults. Counterproof: the final search over a window from
`CommitEnd - Left` fails it. The checks of the option floors follow the new default.

## Several streams (L5, 2026-12-21)

`demos/asr/dictate --streams n [--stagger s]` runs n sessions at once, each in a thread of
its own with a stream of its own on the one transcriber; session k starts k times s seconds
after the first. `--threads n` sets the threads of the CPU backend; on Windows `dictate`
opts out of power throttling (EcoQoS) like `demos/infer/embed-bench`, since a process
started over SSH is otherwise slowed down.

**Measured** on the RTX machine (i9, 32 logical processors, FPC, CPU, default threads, the
defaults of the stream, `de_dictation`, 160 s):

| Run | Wall time | `Process` per second of audio | Commit lag mean / max |
|---|---|---|---|
| 1 stream, as fast as it goes | 102 s | 0.64 s | - |
| 2 streams at once, as fast as they go | 203 / 204 s | 1.27 / 1.28 s | - |
| 1 stream, real time | 161 s | 0.67 s | 2.99 / 4.56 s |
| 2 streams, real time | 215 / 214 s | 1.32 / 1.32 s | 32.5 / 58.5 s, 31.8 / 58.1 s |
| 2 streams, real time, the second 7 s later | 233 / 233 s | 1.42 / 1.44 s | 47.6 / 77.4 s, 53.4 / 80.4 s |
| 1 stream, real time, `--hop 1.04` | 161 s | 0.37 s | 3.08 / 4.07 s |
| 2 streams, real time, `--hop 1.04` | 161 / 162 s | 0.72 / 0.72 s | 3.51 / 7.26 s, 3.58 / 7.43 s |

With two streams the time of `Process` includes the wait for the other stream's turn on
the lock. Both sessions give the text of one alone in every run. Two streams cost twice
one (the wall times as fast as they go): the streams take turns on the transcriber's lock,
nothing is gained or lost by it. The i9 serves one live session on the CPU; two do not
keep up in real time (their lag grows with the audio), as the estimate under "Cost" said.
With `Hop` 1.04 s two streams keep up: the mean commit lag rises a little (3.5 s against
3.0 s for one stream at the default hop), and a stretch end of one stream holds the
other's updates up (lag up to 7.4 s); the tentative text then follows the audio in steps
of 1.04 s instead of 0.48 s, and the text changes a little (on `de_dictation` 80 instead
of 76 word edits against the spoken text, 17 edits between the two texts).
In `dictate` a session feeds its next packet only after `Process` returned, so a stream
that waits for the lock waits with its feed: its backlog stays low (3.52 s at most, 4.08 s
with `Hop` 1.04 s, no packet refused) and the delay shows in the lag against the wall
clock. A consumer that captures in a thread of its own fills the backlog instead, up to
`MaxBacklogSeconds`, and then sees `Feed` refuse.

**Measured** on the M5 Pro (FPC, CPU, default threads, the defaults of the stream,
`de_dictation`; measured again on 2026-12-21 with nothing else running, with the revision
of the next section in place; on the i9 a stretch end costs about the same with it, see
there):

| Run | Wall time | `Process` per second of audio | Commit lag mean / max |
|---|---|---|---|
| 1 stream, as fast as it goes | 110 s | 0.68 s | - |
| 2 streams at once, as fast as they go | 223 / 224 s | 1.39 / 1.40 s | - |
| 1 stream, real time | 161 s | 0.71 s | 3.01 / 4.61 s |
| 2 streams, real time | 235 / 233 s | 1.45 / 1.44 s | 41.3 / 75.5 s, 41.1 / 75.1 s |
| 2 streams, real time, the second 7 s later | 225 / 225 s | 1.37 / 1.40 s | 34.5 / 67.4 s, 38.7 / 68.7 s |
| 1 stream, real time, `--hop 1.04` | 161 s | 0.42 s | 3.10 / 4.08 s |
| 2 streams, real time, `--hop 1.04` | 162 / 162 s | 0.83 / 0.83 s | 4.23 / 8.76 s, 4.33 / 8.96 s |

The M5 Pro behaves as the i9: it serves one live session at the default hop, two cost
twice one, and two keep up with `Hop` 1.04 s, with a little more lag than on the i9
(mean 4.2 and 4.3 s, up to 9.0 s). Again both sessions give the text of one alone in
every run, the committed text and the revisions (compared with the runs of one stream).
An earlier measurement there, while simulator and emulator tests of other jobs ran (load
average above 100), took 349 s once and 229 s later for the same run of two streams; it
is left out.

**The Snapdragon laptop** (Snapdragon X Elite X1E80100, 12 cores, on mains power, FPC
3.3.1 aarch64-win64, CPU; measured on 2026-12-21 with the revision in place) does not
serve a live session on the CPU. One stream as fast as it goes needs 1.79 s of `Process`
per second of audio at the default hop (287 s for the 160 s of `de_dictation`; an update
0.85 s, a stretch end 3.24 s in the mean), 1.05 s with `Hop` 1.04 s (168 s). In real
time with `Hop` 1.04 s and all 12 threads (8 by default; 12 save about 5 % of the
encoder time) the commit lag grows to 26.6 s (mean 13.3 s). At the default hop the
committed text and the revisions are those of the i9, word for word. A live
session there needs the encoder on its GPU (L4) or a server.

**The lock.** `Process` holds the transcriber's lock for its updates and final searches.
It is not what keeps two streams correct: the encoder computes in buffers of its own
call, and the CPU backend runs a second caller's operation on that caller's thread alone
while its pool serves another. Without the lock both streams still give their text
(checked: the two-stream check below passes), but the second one computes on its own
thread alone while the first holds the pool.
The lock gives the pool to one stream at a time.

Checks (`tests/test.infer.parakeet.pas` `ParakeetStream`, v3 and Ultra): two streams on the
transcriber at once, each in a thread of its own, one with packets of 0.1 s, the other
with random packets, `Process` once at least a second of audio was fed since the last,
`de_long` with the defaults: each gives the committed text and the stretches of a stream
alone. Counterproof: the feature buffer of the window shared by the streams, without the
lock, fails it (one session stops with an access violation in the run of v3; the run of
Ultra passed - a race is not met every time).

## Revision (2026-12-21)

After the word-loss changes the stream still lost facts the offline pass of a stretch has.
To count them, a script (not in the repository) looks for 42 facts of `de_dictation`
(numbers, measures, prices, the phone number, dates, names), each in digit or word form;
the word edits against the spoken text count a number written in digits as wrong, since
the spoken text spells numbers out. Where they went: at a commit seam of the windows. A
window commits the first part of a number and leaves the rest tentative; the next window
reads the rest differently ("fünfundsechz" committed, the tentative text "~ig über";
"Januar 20" committed, the tentative text "~27."; "Position drei" committed, the
tentative text "~ Komma zwei"). The pass over the whole stretch has them.

**Built**: after every stretch end the stream searches the stretch again from its first
row over the rows of its own audio up to its end, encoded as one window from the first
row - the rows of the final search, which is encoded so since "Word loss"; a stretch
that ended at the end of a committed search has no final search and is encoded for it.
The search runs as `Transcribe` runs on one piece: the offline length bound, the per-row
budget off, `MaxNewTokens` of the stretch. The next `Process` gives it as `aseRevision`
with the stretch's `StretchId`, its start and end, the text, tokens and completeness in
`Stretch`, and no `Committed` text; then the stream goes on. The committed text is not
changed: a consumer that wants the better text replaces the stretch's committed text with
the revision. Every stretch end has its revision, also the last one before `aseFinished`.

**Measured** (`dictate`, the i9, FPC, CPU, the defaults; facts of 42 and word edits on
`de_dictation` against the spoken text, 269 words):

| Text | v3 facts | v3 edits | Ultra facts | Ultra edits |
|---|---|---|---|---|
| committed by the stream | 39 | 76 | 40 | 92 |
| revised (the revisions joined) | 41 | 70 | 40 | 93 |
| `Transcribe` per stretch of the stream | 41 | 70 | 40 | 93 |
| `Transcribe` in pieces of 30 s | 37 | 100 | 39 | 99 |

The revised text equals the joined `Transcribe` of the stretches character for character
(v3 1,702, Ultra 1,599 characters). With v3 the revision brings back "1,65 m", "Position
3,2" and "9. Januar 2027"; "7.30 Uhr" is missing in both the revised and the offline
text. With Ultra it keeps the count: it brings back "Herr Beispiel" and loses "9. Januar
2027" (both offline too). On `de_dictation` the time of `Process` per stretch end stays as
it was (1.18 s mean, 2.94 s at most with v3, against 1.19 s and 2.91 s before): after a
final search the rows are those of that search, and the search over them is small next to
the encoder. A stretch ended by its committed search (end token, per-row budget, token
limit) has no final search: its revision encodes the stretch once more, which a stretch
end did not cost before.

Checks (`tests/test.infer.parakeet.pas` `ParakeetStream` and `ParakeetStretches`, v3 and
Ultra): every stretch end is followed by one revision at the next `Process`, with the
stretch's id and positions and no committed text; the revisions' text, tokens and
completeness equal `Transcribe` on the audio of each stretch - on `de_long` with the
defaults, with a token limit of three tokens per stretch, and
with a longest stretch of 4 s. Counterproofs: the revision that gives the committed text
fails the comparisons; the revision over the rows of the last window instead of the whole
stretch fails earlier (the decoder refuses more rows than the stretch's frames give: the
last window reaches past the cut).

## API

In `mormot.ai.asr` next to `IAsrTranscriber`, in the style of the unit (no generics, no
anonymous methods; records and interfaces with GUIDs):

```pascal
type
  TAsrStreamOptions = record
    Options: TAsrOptions;              // Language, Context, MaxNewTokens (per stretch);
                                       // PieceSeconds is not used by a stream
    HopSeconds: double;                // default 0.5 (0.48 after rounding)
    LeftSeconds, RightSeconds: double; // defaults 4 and 3 (L0a; Right 3 since
                                       // 2026-12-20, "Word loss")
    PauseSeconds, MinSpeechSeconds, PreRollSeconds: double; // 0.8, 0.2, 0.3
    MaxStretchSeconds: double;         // default 30
    MaxBacklogSeconds: double;         // audio fed but not committed; default 10
    MaxPendingRevisions: integer;      // L6 only (not built): stretches
                                       // waiting for the second pass; default 2
  end;

  TAsrStreamEvent = (aseNone, aseUpdate, aseStretchEnd, aseRevision, aseFinished);

  TAsrStreamUpdate = record
    Event: TAsrStreamEvent;
    StretchId: integer;                // the stretch of the event (0, 1, 2 ... in
                                       // order); aseFinished: the number of stretches
    Committed: RawUtf8;                // committed by this event: append it
    Tentative: RawUtf8;                // aseUpdate: the whole tentative text now,
                                       // replace it; empty in the other events
    Stretch: TAsrPiece;                // aseStretchEnd: the stretch, its whole text;
                                       // aseRevision: the stretch searched anew as
                                       // a whole (Committed empty)
    AudioSeconds, CommittedSeconds, BacklogSeconds: double;
  end;

  IAsrStream = interface
    ['{...}']
    /// append mono samples at the rate the stream was opened with
    // - may run on another thread than Process (a short lock on the input)
    // - all or nothing: false, nothing taken, while the audio fed but not
    // committed is MaxBacklogSeconds or more (a packet taken may pass it);
    // EAsrError for a packet longer than MaxBacklogSeconds itself, samples
    // that are not finite, or a call after Finish
    function Feed(aSamples: PSingleArray; aCount: PtrInt): boolean;
    /// one event per call; call until aseNone - from one thread only
    // - aseUpdate covers every hop due (and heard) up to a stretch end: they
    // commit in audio order, the tentative search runs once, on the last
    // - aseStretchEnd: Committed holds the rest of the stretch; the next
    // call gives its aseRevision
    // - aseNone when nothing is due (also while idle); after aseFinished
    // always aseNone; an exception leaves the stream broken (every later
    // call raises EAsrError)
    function Process(out aUpdate: TAsrStreamUpdate): TAsrStreamEvent;
    /// the end of the audio (same thread rules as Feed): the next Process
    // calls give the rest, the last stretch end, its revision and then
    // aseFinished; a
    // stream without audio gives aseFinished alone; a second Finish does
    // nothing
    procedure Finish;
  end;

  IAsrStreamer = interface(IAsrTranscriber)
    ['{...}']
    function OpenStream(aSampleRate: integer;
      const aOptions: TAsrStreamOptions): IAsrStream;
  end;

procedure AsrStreamOptionsInit(out aOptions: TAsrStreamOptions);
```

- `OpenStream` checks the options as `Transcribe` checks its own: finite, in range,
  `Hop`, `Right` and `Left` at least one row after rounding, `Right` less than
  `MaxStretchSeconds`, `MaxBacklogSeconds` at least `Hop + Right` plus one row and the
  resampler delay (compared in samples); EAsrError otherwise.
- `CommittedSeconds` is the end of `CommitEnd`, at most the audio heard (the last row of
  a stretch may reach past the end of the audio); while idle the end of the frames judged.
  It never moves back: a stretch that opens with its pre-roll before it leaves it ahead of
  `CommitEnd` until `CommitEnd` passes it (L3).
- **What is deterministic**: the committed text (all `Committed` joined), the stretch
  ends and their positions, and the final text are the same for any packet sizes and
  any rhythm of `Process` calls (as long as `Feed` never refuses). How the commits are
  split into events and the tentative texts are not: with a backlog one event covers
  several hops. Parakeet reports the language as given and ignores the context,
  as in `Transcribe`; a 32-bit process is refused at `Create` as today.
- Several streams of one transcriber share its weights; each stream holds a reference to
  the transcriber, so the model lives as long as a stream. A stream's `Process` holds the
  transcriber's lock for its updates and final searches (as `Transcribe` holds it for a
  whole transcription), so the streams take turns on the CPU backend's thread pool. L5
  measured it ("Several streams"): two streams cost twice one; a batch of windows from
  several streams is not pursued (decision 3).
- `TNativeAsrParakeet` implements `IAsrStreamer`, found with `Supports`;
  `TNativeAsrQwen3` does not.
- Built in L2 with the fields `Options`, `HopSeconds`, `LeftSeconds`, `RightSeconds` and
  `MaxBacklogSeconds` (defaults 0.5, 4, 1.5 and 10 s; `RightSeconds` 3 s since 2026-12-20,
  "Word loss"), in L3 with `PauseSeconds`,
  `MinSpeechSeconds`, `PreRollSeconds` and `MaxStretchSeconds` (defaults 0.8, 0.2, 0.3 and
  30 s: pause and speech rounded to frames of 10 ms, halves up, at least one; the pre-roll
  to samples, 0 allowed; the longest stretch to rows, more than `Right`);
  `MaxPendingRevisions` comes with L6. `Hop`, `Left` and `Right` are rounded to the nearest sample, then to rows
  (halves up), `MaxBacklogSeconds` to the nearest input sample only; every length at most
  an hour. The backlog floor is `Hop + Right` plus one row plus the resampler's delay
  (`TInferResampler.DelaySeconds`: 0 at 16 kHz input, about 2.2 ms from 48 kHz, 4.5 ms
  from 8 kHz), compared in samples. Once every update due is made, less
  than `Hop + Right` rows and 40 samples plus that delay are not committed: below the
  floor, so after a `Feed` refused (the backlog reached) `Process`, called until it gives
  `aseNone`, commits enough for the packet to be taken - by updates, or while idle (L3) by
  judging frames, which moves `CommittedSeconds` without an event; a single call may stop
  at a stretch end first - whatever the packet size, as long as it is not longer than the
  backlog. A
  stretch that waits for its cut has committed up to `e` (its `NextRow` is past `e`),
  so the same bound holds.
- A demo `demos/asr/dictate` feeds a WAV file in real time or as fast as possible and
  prints tentative and committed text with their lag; for several sessions at once
  (`--streams`) the committed text and the lag of each; microphone capture is
  platform-specific and stays out of the library.

## What a consumer provides (outside this library)

- Capture: mono at any rate, e.g. 20 to 100 ms per packet.
- Transport: a bidirectional channel (e.g. WebSocket with binary audio frames and JSON
  events); an HTTP request that holds a worker for the whole dictation does not fit a
  server with a small worker pool.
- A worker per stream (or a pool) that calls `Process`; the transport thread only calls
  `Feed` and must not run the model. When `Feed` answers false, the consumer tells the
  client that the server is behind (and drops or buffers audio itself).
- The UI: committed text appended, tentative text replaced; the revision
  (`aseRevision`) offered for the stretch of its `StretchId` - in place of its committed
  text, which the UI then has to know by stretch (`aseStretchEnd` gives it whole).

## Checks

- **L1, exact**: the resumable search, split at any row - several splits, empty
  continuations (no new rows), a split inside a jump of duration 4, one right before
  the end token, the budget running out - gives the steps of one call, the same `Predict`
  calls in the same order and the same saved state; the tentative copy leaves the state
  untouched. On scripted networks whose answers depend on the predicted tokens (so a
  missing `Predict` changes the result), and on the rows of `asr-parakeet` and
  `asr-parakeet-ultra` for every row of the three cases.
- **Audio in**: packets of 1, 159, 160, 161, 1,279, 1,281 samples and random sizes, at
  16, 44.1 and 48 kHz, impulses on packet borders, a late peak above 1: the samples of
  one call over the whole input (bit for bit), and the level rule as written.
- **Determinism**: the same audio in different packetings and with different `Process`
  rhythms (after each packet, every second, only at the end - with `MaxBacklogSeconds`
  large enough) gives the same joined committed text, stretch ends, positions and final
  text; with `Process` after each hop also the same events and tentative texts.
- **Front end at a stretch end**: the frames of a finished stretch equal those of the
  offline front end over its audio, bit for bit (stretch start and end padding, the
  padding frame, pre-emphasis).
- **Stream against offline**: with option a), `Left` covering the whole stretch, `Right`
  longer than any stretch with its pause (so no committed search runs before the final
  one), a resampled peak of at most 1 and the budget not reached, the stream's text
  equals the offline text of each stretch exactly (the only committed search is then the
  final one, on the offline input; an end token or the token limit ends it as offline).
- **Search bounds**: the per-row budget reached while the stretch runs ends it at
  `CutFloor`, reached in the final search only ends that search (the cut stays);
  `MaxNewTokens` reached exactly is complete; the end token, the budget or the token
  limit on the first row of a stretch, also after a chain of duration-0 tokens, still
  moves the next stretch on by a row; an end met only by the tentative search ends
  nothing (scripted networks).
- **Stretches**: on synthetic signals (silence, a tone, noise, bursts with pauses, speech
  in the first 100 ms) the idle state, the stretch starts and ends follow the rules;
  every cut lies in `[CutFloor, e]`, also after a jump past `e` (`Finish` excepted); the
  longest-stretch cut
  and its ties as written. With the defaults, and with commits happening
  before `Finish`, the word errors against the spoken text stay within the bound above.
- **Lag**: per token the time from the end of its row to its commit - the emission lag,
  from the audio clock plus measured compute; per word that of its last token. It is
  measured by the model's own frames, not by where the word ends acoustically; an
  acoustic word lag needs word ends marked by hand on the new recording (optional).
- **Long sessions**: an hour of audio (clips looped, with and without pauses, long
  silences, and fed faster than processed until `Feed` refuses) with bounded memory and
  lag.
- **Several streams**: two streams on one transcriber at once, each in a thread of its
  own, give the text of a stream alone.
- **Revision**: every stretch end is followed by its revision, with the stretch's id and
  positions, before the next event; its text, tokens and completeness are those of
  `Transcribe` on the stretch's audio.
- New test audio: `tests/data/asr/de_dictation.wav` (recorded 2026-12-17, CC0 like the
  other clips), a site report of 160 s with numbers, measurements, prices, a phone number
  and dates, a self-correction ("vier Meter, nein, fünf Meter"), a filler ("äh"), a
  slip of the tongue kept as spoken ("Fehlerstromschutzfallter"), pauses of 2.5 to
  3.7 s and one of about 10 s near 121 s; the spoken text is in `transcripts.json`
  (marked `"reference": false`, so the reference data leave it out).
- No oracle for the streaming rules themselves: they are our rules, checked against our
  own offline result. Whether a framework's streaming mode would decide the same is not
  claimed.

## Slices

| Slice | What | Done when |
|---|---|---|
| L0a | Measurements with a test program over the existing offline code, no stream code: the unnormalised frames of a whole clip (one stretch) in double, windows cut out of them (for the rows of a window they are the frames the stream would have), normalised by option a, b or c: encoder time per window length (M5 Pro, i9, Snapdragon laptop; front end included); how far features, rows, tokens and token frames of windows of the clips differ from the offline pass, per `Left`/`Right` and normalisation option | numbers in this file, starting defaults chosen |
| L1 | Resumable TDT search with explicit state, pause and end | the L1 checks |
| L0b | With L1: windows decoded with the state carried on, against offline, per setting | defaults confirmed |
| L2 | Audio in (resampler with state, level rule), raw frames and normalisation, windows, commit and tentative, text out; `IAsrStream`, `IAsrStreamer` | audio, determinism, stream-against-offline and lag checks |
| L3 | Stretches: pause rule, longest stretch, reset; bounded memory | stretch and long-session checks |
| L4 | Encoder on Vulkan/CUDA - if L0a shows the CPU is not enough. New work: `TParakeetEncoder` refuses GPU backends today, and its attention passes temporary matrices as weights to `Linear`, which the address-keyed weight cache of the GPU backends does not allow; relative positions and scratch lifetimes on the device; own CPU/GPU bounds for the encoder rows (from B2), the TDT steps unchanged, and a check that the work really runs on the device | bounds met, window time measured |
| L5 | Several streams on one transcriber; demo `dictate` | streams per machine measured |
| L6 | Optional second pass with Qwen3-ASR per stretch, as `aseRevision` in place of Parakeet's revision, with `MaxPendingRevisions` | only if Parakeet's revision falls short |

L0a to L3 run on the CPU; L4 is the first that needs the GPUs (RTX, Mac).

## Decisions (user, 2026-12-16)

1. The targets (about 1 s tentative, 2.5 s committed, the word-error bound above):
   confirmed.
2. Where the engine runs: on the device or on a server, depending on the deployment. The
   library does not decide it: the same `IAsrStream` serves a desktop client with the
   native library and a server behind a transport. Phones would need their own build
   of the engine (not planned). L0a therefore measures client machines too (the
   Snapdragon laptop).
3. Simultaneous dictations per machine: one or two for now. L5 checks two streams on one
   transcriber; batching windows of several streams is not pursued until more are
   needed.
4. Second pass with Qwen3-ASR (L6): yes, after the measurements of L0 and L2.
5. A new test recording (2 to 3 min dictation, CC0) by the author: agreed and recorded
   (`de_dictation`, 2026-12-17).
