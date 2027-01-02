# Backlog — native Inferenz und Umfeld

Offene Themen, jedes so beschrieben, dass ein Agent ohne Vorwissen aus dieser Session
loslegen kann. Reihenfolge = grobe Priorität. Stand 2026-12-31.

Erledigte Einträge stehen mit ihrer Nummer (B…, D…) in [`CHANGELOG.md`](../CHANGELOG.md) unter
„[Unreleased]“, bis zum Release; danach in der Datei des Release unter
[`changelog/`](changelog/) (alles bis 0.1.0: [`changelog/0.1.0.md`](changelog/0.1.0.md)). Die
ausführlichen Berichte stehen in [`native-inference.md`](native-inference.md). Ein erledigter
Eintrag wird nicht abgehakt, sondern dorthin verschoben. B16 steht in beiden Dateien: Der
Changelog nennt den erledigten Teil, hier steht der offene Rest unter derselben Nummer. Reste
erledigter Einträge ohne Termin stehen unter „Weitere Punkte nur bei Bedarf“ (etwa aus B2).

**Für jeden Eintrag gilt** (Regeln aus `CONCEPT.md` §1 und `docs/native-inference.md`):

- Stil wie mORMot2: nicht-generischer Kern, kein `exit(wert)`, kein `with`, keine
  anonymen Methoden/Inline-Variablen, ASCII-Literale, Parameter `a…`, Felder `f…`.
  Kommentare im Code und Doku Englisch; nur dieser Backlog ist Deutsch (`CONCEPT.md` §1).
- Compiler: FPC 3.2.4 (Referenz: WSL, `scripts/run-fpc-infer-tests.sh`), Delphi 13
  (`scripts/run-delphi-tests.ps1 -Suite infer`) und Delphi 7
  (`scripts/run-delphi7-tests.ps1 -Suite infer -FastMM4 <Ordner mit FastMM4.pas>`).
  FPC zuerst; die volle Suite unter Delphi 7 auf dem RTX-Rechner erst im letzten Lauf einer
  Scheibe (früher nur bauen ist erwünscht); die x64-Delphi-Suite läuft auf dem ARM-Laptop nur unter Emulation und
  braucht dort Stunden — nativ auf dem RTX-Rechner (dort liegt seit 2026-12-31
  der Checkout samt `vendor/models`; Daten werden vom Exe-Pfad aufwärts gesucht).
- Jeder Kernel bekommt Gegenproben (absichtlich eingebauter Fehler → Test muss
  fehlschlagen) und ein Review (Claude-Finder + Codex).
- Vorlagen nur mit verträglicher Lizenz (Tabelle „Vorlagen und Lizenzen" in
  `native-inference.md`); PasLLM (AGPL) und neural-api (LGPL) nicht als Vorlage.

---

## B30 — Spracherkennung (ASR): Qwen3-ASR, dann Parakeet (aufgenommen 2026-12-07)

Lokal transkribieren mit der eigenen Engine. Plan, Fakten und Scheiben:
[`native-asr.md`](native-asr.md) (Recherche mit Fable, Plan von Codex geprüft). Alles Fertige
liegt in main.

- **Phase A, Qwen3-ASR** (0.6B, dann 1.7B; Apache-2.0): Audio-Encoder + Qwen3-Decoder über
  `CreateStack`/`ForwardEmbeds`. Scheiben A0 Testaudio, A1 Audio-Vorstufe, A2 Decoder mit
  Referenz-Zeilen, A3 Encoder, A4 API und lange Aufnahmen, A5 GPU-Encoder, A6 1.7B.
- **Phase B, Parakeet TDT v3 / Parakeet Ultra** (CC-BY-4.0, Ultra = Moondreams
  Nachtraining mit gleicher Architektur): FastConformer + TDT-Decoder (LSTM), alles neu.
- **Stand:** A1 fertig (`mormot.ai.infer.audio`, `tests/test.infer.audio.pas`): WAV-Leser,
  Pegelregel, Resampler, beide Log-Mel-Varianten, geprüft gegen `asr-frontend`, `asr-audio`
  und die Sprachaufnahmen in `asr-qwen3`; grün unter FPC 3.2.4/3.2.2, Delphi 13 und
  Delphi 7, zwei Review-Runden (Claude + Codex) eingearbeitet. A2 fertig
  (`tests/test.infer.asr.pas`): der Decoder von Qwen3-ASR-0.6B mit Prompt und
  Projektor-Zeilen der Referenz liefert auf beiden Aufnahmen (Deutsch erzwungen und
  automatisch) tokengleich die Greedy-Folge von transformers; Lauf auf dem Mac. A3 fertig
  auf der CPU (`mormot.ai.infer.model.qwen3asr`): alle Encoder-Stufen innerhalb 1e-4,
  Fenstergrenzen 799/800/801, und WAV -> Text tokengleich mit der Referenz auf beiden
  Aufnahmen; Front end + Encoder 0,64 s für 17,75 s Audio (Mac).
  A4 fertig (`mormot.ai.asr`, `mormot.ai.asr.native`, `mormot.ai.infer.asr.qwen3`, Demo
  `demos/asr/transcribe`): Prompt, Sprachnamen, Dekodierung und Textnachbearbeitung gleich
  mit `asr-qwen3-text`; `TranscribeWav` liefert auf allen vier Fällen den Text des
  Processors; lange Aufnahmen nach eigener Regel an leisen Stellen geteilt. Mac M2, CPU,
  F32: 32-44 Token/s, Echtzeitfaktor 0,14-0,17.
  Delphi 13 mit echtem Modell auf der RTX grün (gleiche Texte, 12-14 Token/s), Delphi 7
  ohne Modelltests grün.
  A5 Schritt 1 fertig (2026-12-16): Decoder auf Vulkan/CUDA (`TNativeAsrQwen3.Device`,
  Demo `--vulkan`/`--cuda`), Texte gleich der CPU; Decoder-Gewichte wahlweise Q8_0 (`--q8`).
  `de_long` dekodiert auf der RTX in 0,33 s (CUDA) statt 5,94 s (CPU F32); der Encoder
  bleibt auf der CPU (1,06 s für 17,75 s Audio). Das langsame Dekodieren unter Delphi 13
  lag an der Maschine, nicht am Compiler: FPC ist auf demselben i9 langsamer. Messwerte:
  `native-asr.md`, A5.
  A6 fertig (2026-12-16): Qwen3-ASR-1.7B läuft ohne Engine-Änderung; Referenzsatz
  `asr-qwen3-1.7b` (Mac), `TTestInferAsr17` erbt alle Prüfungen des 0.6B (Encoder-Stufen,
  Logits, Greedy-Tokens, Texte, GPU, Q8_0) und besteht sie. `de_long` dekodiert auf der RTX
  in 0,51 s (CUDA) statt 21,2 s (CPU F32); auf dem M5 Pro ist Q8_0 auf der CPU (1,65 s)
  schneller als Vulkan (2,20 s).
  B1-B3 fertig (2026-12-16, `mormot.ai.infer.model.parakeet`): Parakeet TDT 0.6B v3 auf
  der CPU - Front end, FastConformer-Encoder, TDT-Decoder und Text liefern auf beiden
  Aufnahmen und einem gekürzten Fall mit gepolsterter letzter Encoder-Zeile jeden
  Schritt, jede Dauer und den Text von transformers (Referenzsatz
  `asr-parakeet`, Mac); `de_long` Wort für Wort richtig. Encoder für 17,75 s Audio: 1,05 s
  (M5 Pro), 1,86 s (i9, FPC). Greedy-Eckregeln als eigene Regeln (keine Grenze
  für Tokens der Dauer 0 pro Frame), nur Dauern 0, 1, 2 ... angenommen; Ende-Token,
  Längengrenze und Blank der Dauer 0 sind in den Daten nicht nachweisbar und nur mit
  gescripteten Netzen getestet; die Regel für Gleichstände im Argmax ist ungetestet.
  B4 fertig (2026-12-16, direkt auf main): `TNativeAsrParakeet` hinter `IAsrTranscriber`,
  Demo wählt per `model_type`; `de_long` ohne Wortfehler, auch in 8-s-Stücken. Parakeet
  Ultra läuft mit demselben Code (Referenzsatz `asr-parakeet-ultra`, ohne
  `generation_config.json`: Start beim Blank, kein Ende-Token - eigene Regel); dabei
  gefunden und behoben: Ziffern sind im Tokenizer added tokens und fielen weg.
- **Nächster Schritt:** Phase B ist fertig. NeMo-Gegenprobe erledigt (2026-12-16, NeMo
  3.0.0 in `~/remote-toolchains/asr/venv-nemo`, `tools/infer-ref/oracle_nemo_parakeet.py`):
  Tokens ohne Blank, ihre Frames und Texte gleich der transformers-Referenz, auch die
  Tokens der Dauer 0 (`de_long`, `de_cut`); Ende-Token und Längengrenze kommen in den
  Fällen nicht vor, Blank der Dauer 0 und Gleichstände belegt der Vergleich nicht.
  Live-Diktat kommt (Nutzer 2026-12-16): Konzept und Scheiben L0-L6 in
  [`native-asr-live.md`](native-asr-live.md) - Parakeet mit Fenstern und fortgesetztem
  Decoder-Zustand. L0a erledigt (2026-12-16, `demos/asr/window-bench`, Ergebnisse im
  Konzept): Encoder ~0,055–0,06 s je Fenstersekunde auf M5 Pro und i9 (die alte i9-Zahl
  war gedrosselt gemessen), `Right` 0,48 s unbrauchbar, ab ~1 s nah am Offline-Text,
  Abweichungen meist Zahlenschreibweise (Normierung b/c mit echten Fehlern); Startwerte
  Hop 0,48 s, Left 4 s, Right 1,52 s, Normierung a.
  Snapdragon-Laptop gemessen (2026-12-21, siehe L5 unten). Neue Testaufnahme
  `tests/data/asr/de_dictation.wav` (160 s, CC0, 2026-12-17) liegt vor.
  L1 erledigt (2026-12-17): fortsetzbare Suche (`TParakeetGreedy.Resume`,
  `TParakeetState`), die Offline-Suche läuft darüber; Prüfungen grün auf Mac FPC,
  RTX FPC + Delphi 13 + Delphi 7 (dort ohne die Modellprüfungen, die einen 64-Bit-Prozess brauchen).
  L0b erledigt (2026-12-17, `window-bench` mit der fortsetzbaren Suche, Ergebnisse im
  Konzept): committeter Text gleich der L0a-Simulation in allen Einstellungen; Startwerte
  beibehalten (Hop 0,48 s, Left 4 s, Right 1,52 s, a). Commit-Verzögerung ~2,0-2,1 s im
  Mittel auf den längeren Clips (1,6 s auf `de_short`), max ~2,3 s; vorläufig ~0,4-1,0 s im Mittel, 90 % bis ~1,7 s; vorläufiger Text
  flackert (etwa jedes zweite Update nimmt etwas zurück). Offen für L2/L3: Zahlen brechen
  ("4 neunundachtz9,90" statt "489,90", vermutlich an Commit-Grenzen, noch nicht belegt);
  Qualitätsgrenze bei den Startwerten noch nicht gezeigt (`de_long` 4 Wortfehler gegen 0
  offline, meist Zahlschreibweise).
  L2 erledigt (2026-12-18): der Strom hinter `IAsrStream`/`IAsrStreamer`
  (`TNativeAsrParakeet.OpenStream`), Resampler mit Zustand, laufende Pegelregel,
  Log-Mel im Strom (bitgleich zu offline), Fenster, Commit/vorläufig, Text raus, Demo
  `demos/asr/dictate`; geprüft gegen offline (Text, Tokens, Encoder-Zeilen bitgleich),
  Determinismus über Paketgrößen und Process-Rhythmus, Token-Grenze; der committete Text
  auf `de_dictation` gleich der L0b-Simulation, Zeichen für Zeichen (mit
  `--max-tokens 2000`). M5 Pro: 0,76 s
  Rechenzeit je Audiosekunde, Commit-Verzögerung je Update im Mittel 1,84 s, max 1,92 s.
  L3 erledigt (2026-12-20): Strecken - Leerlauf (`TAsrQuiet`: 10-ms-Frames, Boden
  -60 dBFS, Faktor 10 über dem 10-%-Rauschwert), Pausenregel (Schnitt in der Pausenmitte,
  danach Leerlauf), längste Strecke (leiseste Zeilengrenze), PreRoll, begrenzter Speicher;
  neue Optionen `PauseSeconds` 0,8, `MinSpeechSeconds` 0,2, `PreRollSeconds` 0,3,
  `MaxStretchSeconds` 30. Geprüft gegen die im Test getrennt geschriebenen Regeln (Bursts,
  `de_long`), Streckentext gleich `Transcribe` auf dem Streckenaudio, fünf Gegenproben.
  Mac: eine Stunde Audio (`dictate --loop 22 --gap 4`) mit 5,09 GB Spitzenspeicher wie bei
  160 s und unverändertem Lag (Mittel 1,68 s, max 1,92 s); `--flood` (Rückstau an der
  Grenze, 58 abgelehnte Pakete) gibt denselben Text.
  Wortverlust untersucht (2026-12-20, Details in `native-asr-live.md`, "Word loss"):
  Ursachen: das erste Wort am linken Rand des ersten kurzen Fensters, ein von den Fenstern
  festgeschriebener Punkt (bei `Right` 1,52 s, PreRoll 0,5 s) und die
  Schlusssuche über ein kurzes Endfenster (bei `Right` 3 s). Geändert: `Right` 3 s (Nutzerentscheidung; Commit-Verzögerung im Mittel 2,9 s,
  max 3,5 s, über dem Ziel 2,5 s) und die Schlusssuche über den ganzen Abschnitt wie
  offline. `de_dictation` 76 statt 85 Wortfehler gegen das Gesprochene, die Stichwörter
  kommen an, das Ende von `de_long` bei PreRoll 0,3 und 0,5 s. Satzzeichen zurückhalten
  gemessen und verworfen (kein Gewinn bei `Right` 3 s).
  Offen: Qualitätsgrenze weiter nicht gezeigt; Zahlen brechen weiter (jetzt "Position
  drei Komma Vorwandelement" statt "3,2", "9. Januar 2020" statt "2027"; "489,90" kommt
  dagegen an); ein Abschnittsende kostet auf `de_dictation` jetzt bis 2,84 s (vorher 1,17 s);
  Parakeet Ultra verliert bei `de_long` mit den Vorgaben weiter "Uhr
  dreißig" (aus dem Testlog, nicht untersucht) - nächster Schritt nur nach
  Nutzerentscheidung.
  L5 gemessen (2026-12-21, Details in `native-asr-live.md`, "Several streams"): `dictate
  --streams n [--stagger s] [--threads n]`, jede Sitzung in eigenem Thread am selben
  Transkriber; Test mit zwei Strömen gleichzeitig (Text gleich einem Strom allein,
  Gegenprobe: geteilter Merkmalspuffer ohne Sperre scheitert). RTX-i9: zwei Ströme kosten
  genau das Doppelte (203 s statt 102 s für 160 s Audio); in Echtzeit hält ein Rechner auf
  der CPU eine Sitzung (Lag 3,0 / 4,6 s), zwei fallen zurück (Lag bis 58 s, versetzt bis
  80 s); mit `Hop` 1,04 s halten zwei Schritt (Lag 3,5 / 7,4 s, 80 statt 76 Wortfehler,
  vorläufiger Text in 1,04-s-Schritten). Die Sperre im Transkriber ist für die Korrektheit
  nicht nötig (Encoder und Backend sind wiedereintrittsfähig), sie teilt den Thread-Pool zu.
  Mac-Messung bei ruhigem Mac nachgeholt (2026-12-21, M5 Pro, mit Revision): wie der
  i9 - eine Sitzung beim Standard-Hop (Lag 3,0 / 4,6 s), zwei kosten das Doppelte (223 s
  statt 110 s) und fallen in Echtzeit zurück (Lag bis 76 s), mit `Hop` 1,04 s halten zwei
  Schritt (Lag im Mittel 4,2 und 4,3 s, max 9,0 s); Texte der Sitzungen gleich.
  Snapdragon X Elite (2026-12-21, FPC 3.3.1 aarch64-win64, CPU): Encoder etwa 2,5-mal so
  langsam (0,13-0,16 s je Fenstersekunde); ein Strom braucht 1,79 s je Sekunde Audio
  (Hop 1,04 s: 1,05 s), in Echtzeit mit Hop 1,04 s und 12 Threads wächst der Lag bis
  26,6 s - keine Live-Sitzung auf der CPU; dort braucht es L4 (Adreno) oder einen
  Server. Texte beim Standard-Hop wortgleich mit dem i9.
  Für den Laptop (Einschätzung 2026-12-21, nicht gemessen): L4 brächte dort wohl wenig,
  solange die Shader nicht auf die Adreno abgestimmt sind - beim Prefill ist die Adreno
  mit unseren Shadern langsamer als die CPU (siehe "Adreno-Tempo" unten: 368 gegen 639
  Tokens/s), und der Encoder ist dieselbe Art Arbeit; die Matrix-Einheiten aus B31
  greifen dort nicht. Günstigerer Hebel: Der Parakeet-Encoder rechnet in F32 (es gibt
  keine Q8_0-Option), ein Encoder in Q8_0 auf der CPU (NEON-Dotprod) könnte die
  Zeit spürbar senken. Erst messen (Zeit und Text gegen F32 auf `de_dictation`), dann
  entscheiden; L4 zuerst für RTX und Mac. Das Parakeet-Modell ist auf dem Laptop
  wieder gelöscht (für die Messung von der RTX holen: `vendor/models` im Checkout dort).
  Nächster Schritt (Nutzerentscheidung): zwei gleichzeitige Diktate per `Hop` 1,04 s auf
  der CPU, oder L4 (Encoder auf der GPU) für zwei Sitzungen beim Standard-Hop.
  Revision am Abschnittsende gebaut (2026-12-21, Nutzerentscheidung; Details in
  `native-asr-live.md`, "Revision"): Zahlen brachen an Commit-Nähten der Fenster (ein Fenster
  schreibt "fünfundsechz" fest, das nächste liest den Rest anders). Nach jedem
  Abschnittsende sucht der Strom den Abschnitt neu über die Zeilen seiner Schlusssuche und
  gibt das als `aseRevision` (Text gleich `Transcribe` auf dem Abschnittsaudio); der
  festgeschriebene Text bleibt, der Verbraucher ersetzt ihn. `de_dictation` (RTX-i9): v3 41
  statt 39 von 42 Fakten (Zahlen, Maße, Daten, Namen; Zählskript nicht im Repo), 70 statt
  76 Wortfehler; Ultra 40 von 42 wie vorher (93 statt 92 Wortfehler). Kosten je
  Abschnittsende mit Schlusssuche unverändert (1,18 s im Mittel, max 2,94 s); endet ein
  Abschnitt mit seiner festgeschriebenen Suche (Ende-Token, Budget, Token-Grenze), kodiert die
  Revision ihn einmal mehr. Prüfung: jede Revision gleich `Transcribe` (Vorgaben,
  Token-Grenze 3, längste Strecke 4 s), zwei Gegenproben.
  Offen: "7.30 Uhr" fehlt auch offline (v3); L6 (Qwen3 statt Parakeet als Revision) nur,
  wenn die Revision nicht reicht.
  Nutzerentscheidungen (2026-12-16): Ziele ~1 s / ~2,5 s bestätigt; Gerät oder Server je
  nach Einsatz; erst 1-2 gleichzeitige Diktate; L6 ja, nach Messungen; neue Testaufnahme
  ja (aufgenommen 2026-12-17). GPU-Encoder (A5 Schritt 2) wird voraussichtlich mit L4 nötig;
  Q4/GGUF für Qwen3-ASR nur, wenn Speicher es verlangt. Orakel auf dem Mac
  (`~/remote-toolchains/asr/venv`, Pakete wie `tools/infer-ref/requirements.txt`;
  `qwen-asr` 0.0.6 getrennt in `~/remote-toolchains/asr/venv-qwenasr`,
  `tools/infer-ref/requirements-qwen-asr.txt`). Pegel bitgleich mit `qwen-asr`
  (`asr-qwen-asr`); dessen Teilung weicht ab (Stücke können länger als das Limit werden).
- **Entschieden:** eigene Teilungsregel bleibt, die von `qwen-asr` wird nicht übernommen
  (2026-12-07).
- **Entschieden:** die Aufnahmen (`tests/data/asr/`) sind die eigene Stimme des
  Nutzers, CC0 1.0 (2026-12-07, `de_dictation` 2026-12-17, NOTICE).
- **Offen beim Nutzer:** Canary 1B v2 als weiteres Modell?

## B31 — Prefill über die Matrix-Einheiten der GPU (aufgenommen 2026-12-14, flydevs Messung)

flydev hat im Synopse-Forum (Thread zu mormot2-ai, Beitrag vom 2026-12-11) 0.1.0 gegen
llama.cpp b12977 gemessen (RX 9060 XT, Vulkan, Qwen3-0.6B Q8_0): Prefill 512 Tokens 0,27 von
llama.cpp, Decode 0,96 (Tiefe 512) und 0,80 (Tiefe 0). Nachmessung auf der RTX 5090 am
2026-12-14 mit derselben Datei (SHA-256 `9465e63a…b031`) und demselben llama.cpp-Release
(Vulkan, `-dev Vulkan1 -fa on -ctk f16 -ctv f16`, sonst nimmt es die Intel-iGPU mit):

| Szenario | mormot2-ai | llama.cpp | Verhältnis |
|---|---|---|---|
| pp512 | 16.270 (23.700 nach B31 P1, 35.700 nach P2 Schritt 1, 41.100 nach Schritt 2, 50.200 nach Schritt 3, 51.600 nach Schritt 5, 53.800 nach Schritt 6, 58.000 nach Schritt 7, 59.600 nach Schritt 8) | 51.843 | 0,31 (0,46; 0,69; 0,79; 0,97; 1,00; 1,04; 1,12; 1,15) |
| tg128 @ d512 | 467 | 522 | 0,90 |
| tg128 @ d0 | 461 (494 nach B32) | 563 | 0,82 (0,88) |

- **Befund:** Die Prefill-Lücke ist nicht AMD-spezifisch. Im Profil
  (`LAI_VULKAN_PROFILE=1`) stehen die Linear-Kernel für 79 % der Prefill-Zeit. llama.cpp
  meldet beim Start Matrix-Einheiten (`matrix cores: NV_coopmat2` auf der RTX); unsere
  `gemm8`-Kernel rechnen ohne sie.
- **Die Abweichung zwischen den Tiefen** war das Wachsen des KV-Caches während des Dekodierens
  (erledigt als B32, siehe `CHANGELOG.md`).
- **Vorschlag:** ein GEMM-Kernel über `VK_KHR_cooperative_matrix` (Kachel in F16 oder int8,
  Akkumulator F32) für den Prefill, mit dem heutigen `gemm8` als Rückfall, wo ein Treiber die
  Erweiterung nicht meldet. Für CUDA dasselbe über Tensor-Core-`mma` (Prefill dort heute
  etwa 90 % von Vulkan).
- **P3 Schritt 1 (CUDA-Produkte auf den Tensor-Kernen) erledigt 2026-12-15** - siehe
  `CHANGELOG.md` und `native-inference.md`, „B31 P3, step 1“: `gemmmma` mit Vorausladen und
  Split-K, RTX CUDA pp512/1024/2048/4096 23.980 / 26.480 / 21.200 / 15.350 -> 35.630 /
  35.940 / 27.370 / 18.400 (Vulkan 59.640 / 65.350 / 60.180 / 51.230).
  - **P3 Schritt 3 (CUDA-Prefill-Attention auf den Tensor-Kernen) erledigt 2026-12-15:**
    `attnmma`. Siehe `CHANGELOG.md` und `native-inference.md`, „B31 P3, step 3“.
    - RTX CUDA, pp512/1024/2048/4096: 35.210 / 35.540 / 27.340 / 18.420 -> 38.990 / 44.960 /
      42.800 / 38.380.
    - GPU-Zeit bei pp2048: 44,9 statt 70,3 ms. Davon `gemmmma` 27,1 ms (60 %), `attnmma`
      8,0, `splitsum` 4,0, `attnmerge` 1,3.
    - Halbfloat-Grenze wie bei `flashcm.comp` (Codex-Review 2026-12-15, am Kernel
      dokumentiert, nicht behoben): Ein unendlicher Wert im Halbfloat-Cache macht über die
      gemeinsamen Wertekacheln mehr Zeilen NaN als bei `attention16`.
  - **P3 Schritt 4 (schnellere CUDA-Prefill-Produkte) erledigt 2026-12-15:** `gemmmma` in
    eigenem Modul `mma.cu` (m16n8k16 ab `compute_80`, `PTX_MMA80`), Aktivierungen einmal je
    Eingabe in Halbfloats (`tohalf`, `gemmmmah`, Schlüssel über `TInferCuda.Ops`),
    Split-Budget 256. Siehe `CHANGELOG.md` und `native-inference.md`, „B31 P3, step 4“.
    - RTX CUDA, pp512/1024/2048/4096: 39.240 / 45.080 / 43.020 / 38.440 -> 45.410 / 54.920 /
      51.700 / 45.240 (Vulkan 59.640 / 65.350 / 60.180 / 51.230).
    - GPU-Zeit bei pp2048: 39,9 statt 44,9 ms. Davon `gemmmmah` 23,8 ms (59 %), `attnmma`
      8,0, `splitsum` 1,45, `tohalf` 1,0.
  - **P3 Schritt 5 (Produkte auf einer Eingabe nebeneinander) erledigt 2026-12-16:**
    `EnqueueLinears` mit dem Kernel `gemmmmag` startet Q, K und V sowie gate und up in einem
    Launch, ungeteilt, wo sie x in Halbfloats lesen und ihre Blöcke zusammen das
    Split-Budget erreichen (wie Vulkan P2 Schritt 7). Siehe `CHANGELOG.md` und `native-inference.md`, „B31 P3, step 5“.
    - RTX CUDA, pp512/1024/2048/4096: 46.110 / 55.870 / 52.380 / 45.740 -> 53.480 /
      60.530 / 56.430 / 48.850 (Vulkan 59.640 / 65.350 / 60.180 / 51.230).
    - GPU-Zeit bei pp2048: 32,5 statt 39,9 ms. Davon `gemmmmag` 10,9 ms, `attnmma` 8,0,
      `gemmmmah` (O und down, geteilt) 6,4, `tohalf` 1,0, `splitsum` 0,72.
  - *Offen nach P3 Schritt 5:* (b) Die Produkte selbst: vor Schritt 5 alle Produkte bei
    512 / 2048 Zeilen 6,0 / 16,1 ms gegen 5,25 / 14,0 auf Vulkan (`linear-bench` misst
    jede Form für sich, also ohne die gemeinsamen Launches von Schritt 5). Eine Messprobe ohne jede Dequantisierung
    kam auf 5,53 / 14,65; die Lücke liegt also im Lade- und Entpackpfad der Gewichte, nicht in
    der ALU-Arbeit (eine bitgleiche Q8_0-Entpackung in Halbfloat-Paaren brachte nichts;
    `ldmatrix`, 16-Byte-Stores, doppelter Shared-Puffer, K-Schritte von 64 ebenfalls nicht).
    Kandidaten: Gewichte als ganze Blöcke laden statt 8 Bytes je Thread; `tohalf` (1,0 ms
    bei pp2048, auch nach Schritt 5) entfallen lassen, indem `addnorm`, `swiglu` und `attnmerge` x gleich auch
    in Halbfloats schreiben (wie `HalfInputOf` auf Vulkan); `splitsum` wie auf Vulkan (P2
    Schritt 7) mit den Teilsummen von O und down in `addnorm` falten (0,72 ms bei pp2048
    nach Schritt 5); die vier Projektionen von DeltaNet (`LinQkv`, `LinZ`, `LinB`, `LinA`)
    laufen noch einzeln (`gemmmmag` startet höchstens drei nebeneinander, mehr laufen
    nacheinander). (g) Das CUDA-Profil
    bläht ohne Graphen die kleinen Decode-Kernel auf (5,92 statt 3,04 ms je Token): Die GPU
    läuft zwischen den zusätzlichen Event-Aufrufen leer, und der Launch durch den Host fällt
    dann zwischen die beiden Events einer Operation. Für Anteile taugt es, für absolute
    Zeiten kleiner Kernel ohne Graphen nicht. Kein Plan, solange niemand diese Zahlen
    braucht; sonst Events nur um Gruppen von Operationen (Review 2026-12-15). (h) Ein eigener
    Kernel namens `copy`, `upload`, `download`, `graph` oder `kernel` wird im CUDA-Profil mit
    diesen Operationen zusammengezählt (dokumentiert, kein mitgelieferter Kernel heißt so;
    Codex-Review 2026-12-15). Nächster Schritt nur bei Bedarf: Operationsart mit in den
    Schlüssel. (c) Das Split-Budget (jetzt 256 Blöcke) ist nur auf der RTX 5090 gemessen; auf
    kleineren NVIDIA-GPUs ggf. an der Zahl der Multiprozessoren ausrichten. Der Pfad für
    `compute_75` (`PTX_MMA`) läuft in den Tests auf der RTX (`MmaK16` false), auf echter
    Turing-Hardware ist er nicht gemessen. (e) Halbfloat-Bereich (Codex-Review 2026-12-15,
    dokumentiert an `UseMma`, nicht behoben): eine Aktivierung oder ein entpacktes Gewicht,
    das über den größten Halbfloat (65504) hinaus rundet, wird auf den Tensor-Kernen
    unendlich, wo `gemm8` rechnet (wie auf den Matrix-Einheiten von Vulkan); kein Test hält
    die Grenze fest. Nächster Schritt wie auf Vulkan offen: Zeilen mit einer Zweierpotenz
    skalieren, dann ein Grenzfall-Test. (f) Kein Test erzwingt eine gescheiterte Anlage des
    32-MiB-Puffers der Teilsummen oder der Halbfloats (Rückfall auf einen Launch bzw. auf
    Float-Aktivierungen) - dieselbe Lücke wie auf Vulkan. (i) Der Halbfloat-Cache erkennt
    Schreibzugriffe anderer Threads nur, wenn sie zum Thread des Produkts geordnet sind
    (Lock oder Warten dazwischen). Codex-Review 2026-12-15, Runden 3 bis 5: ungeordnete
    Schreibzugriffe in einen Puffer, den ein Produkt liest, sind ohne Cache genauso ein
    Wettlauf; dokumentiert an `TInferCuda.Ops`, nicht weiter abgesichert. Nächster Schritt
    nur, wenn ein Aufrufer Puffer zwischen Threads ohne Ordnung teilt.
- **Scheiben:** P0 Erkennung und P1 Kernel erledigt (2026-12-14, siehe `CHANGELOG.md`).
  P0: nur die RTX 5090
  meldet die Erweiterung (15 Produkte, darunter f16·f16→f32 16x16x16); MoltenVK 1.4.2 auf
  dem M5 Pro, Adreno X1-85 und Lavapipe melden sie nicht - Kernel damals nur auf der RTX getestet.
  Pipelines mit Koop-Matrizen verlangen volle Subgruppen (`computeFullSubgroups`); die Kernel
  sind für Subgruppen von 32 geschrieben. Wo die Vorgabebreite abweicht und eine Pipeline 32
  verlangen darf (flydevs RX 9060 XT: Vorgabe 64, wählbar 32 bis 64), verlangt sie 32 (PR #6 von flydev, 2026-12-15,
  `CoopSubgroupSize`/`CoopMaxSubgroups`, siehe `CHANGELOG.md`); andere Breiten bräuchten eine
  andere Kachelform. Offen: Decode bei Tiefe 512 auf der RX 9060 XT damit etwa 4 % langsamer,
  Ursache unbekannt (Decode nutzt die Kernel nicht).
  P1: `gemm8.comp -DCOOPMAT`, pp512 mit `llm-bench` 16.220 → 23.700; Linear-Kernel im
  Profil 24,0 von 30,2 ms → 14,1 von 20,4 ms GPU-Zeit (Attention 4,2 ms).
- **Offen P2 (Tuning):** Gemessen auf der RTX (pp512, Qwen3-0.6B Q8_0), Subgruppen × K-Schritt
  × Merkmale: 8×32×64 23.800, 4×32×64 21.200, 4×64×64 21.800, 8×64×64 22.500, 8×32×128
  15.900, 4×32×128 13.400; zwei Zeilenblöcke je Subgruppe 17.800-18.700. Breitere Kacheln
  lassen für 512 Zeilen zu wenige Arbeitsgruppen, mehr Arbeit je Invocation beim Bereitstellen
  bremst - die Grenze ist das Laden, Entpacken und Umwandeln, nicht die Matrix-Einheiten.
  Ohne `[[unroll]]` fielen die Akkumulatoren in den lokalen Speicher (halbe Geschwindigkeit).
  Große Modelle fehlen auf der RTX (neu laden).
  - *Vergleich llama.cpp b12977 (2026-12-14, RTX, dieselbe Datei, `llama-bench -p 512 -n 0`):*
    51.555 Tokens/s mit NV_coopmat2 (Vorgabe), 52.020 mit `GGML_VK_DISABLE_COOPMAT2=1`, also
    nur KHR_coopmat wie bei uns, 23.917 ohne Matrix-Einheiten (`GGML_VK_DISABLE_COOPMAT=1`).
    Das Ziel ist mit derselben Erweiterung erreichbar. GPU-Zeit je Operation
    (`GGML_VK_PERF_LOGGER=1`, nur KHR_coopmat, zweiter Lauf, 11,3 ms gesamt mit Logger):
    Matrixprodukte ~8,5 ms (m×n×k: 1024×512×1024 56× 45 µs, 1024×512×2048 28× 35 µs,
    1024×512×3072 27× 43 µs, 2048×512×1024 28× 47 µs, 3072×512×1024 54× 47 µs),
    Flash-Attention 1,5 ms (28× 53 µs), Normen/RoPE/GLU/Add/Set-Rows zusammen ~1,2 ms
    (Norm+Mul+RoPE+Cache-Schreiben fusioniert). Wir: Linear 14,1, Attention 4,2, Rest ~2,1 ms.
  - *Schritt 1 gemessen (2026-12-14, `linear-bench` mit `LAI_ROWS`, Ausgänge × Eingänge, µs je
    Matrix bei 512 / 256 Zeilen):* 1024×1024 32,8 / 32,8, 1024×2048 63,8 / 63,1, 2048×1024
    32,8 / 32,8, 1024×3072 98,9 / 99,9, 3072×1024 43,0 / 34,9 (ohne Einheiten 48-149).
    Die Zeit wächst mit K und kaum mit den Zeilen: die K-Schleife einer Arbeitsgruppe ist
    latenzgebunden (~1 µs je 32er-Schritt), zu wenige Arbeitsgruppen verdecken das nicht.
    Bei K = 1024 sind wir schneller als llama.cpp, bei K = 2048/3072 1,8-2,3× langsamer.
    Der Prefill lief in Stücken von `CHUNK_MAX = 256` Zeilen (Grenze der 65535
    Arbeitsgruppen, die `ChunkRows` ohnehin je Modell rechnet): Versuch mit 512 ergab pp512
    35.700 statt 23.700, GPU 13,15 ms (Linear 8,1 ms in 113 Profil-Intervallen - ein Stempel je Barriere, Q/K/V und Gate/Up teilen sich eines -, Attention 3,56 ms).
    Erledigt: Stückgröße 1024 (`Qwen3VulkanChunkRows`, `Qwen3CudaChunkRows`; Tests bleiben
    bei 256), pp512/1024/2048 auf der RTX Vulkan 35.700 / 39.200 / 27.200, CUDA 24.000 /
    26.400 / 21.300, M5 Pro +6-15 % (Tabelle in `native-inference.md`, „B31 P2, step 1“).
    Auf Vulkan begrenzen breite FFN-Blöcke die Stückzeilen weiter über die 65535
    Arbeitsgruppen der elementweisen Dispatches (Qwen3.8-27B: 481 Zeilen; CUDA nicht) -
    zweidimensionale Dispatches würden das aufheben.
  - *Offen nach Schritt 2 (Attention im Prefill auf den Matrix-Einheiten, `flashcm.comp`,
    erledigt 2026-12-14 - siehe `CHANGELOG.md` und `native-inference.md`, „B31 P2, step 2“;
    RTX Vulkan pp512/1024/2048/4096 jetzt 41.100 / 53.600 / 50.100 / 44.000, llama.cpp
    52.000 / 49.200 / 51.500 / 50.400):* lange Prompts (pp4096 0,87 - die Kosten wachsen mit
    den Schlüsseln je Zeile; Ideen: P·V ohne Umweg über Shared Memory, K/V-Laden überlappen,
    Bereiche nach Arbeit statt gleich lang, 8 Subgruppen mit weniger Shared Memory) und
    pp512: GPU 11,3 ms bei 12,5 ms Wandzeit gegen 9,8 ms Wandzeit bei llama.cpp - wo der
    Abstand sitzt, ist nicht gemessen (größter Posten Linear 8,1 ms, llama.cpp mit Logger
    ~8,5 ms für seine Matrixprodukte; Kandidaten: Rest und Fusionen, Host-Anteil zwischen
    GPU- und Wandzeit).
  - *Offen nach Schritt 3 (Split-K für die Produkte auf den Matrix-Einheiten, erledigt
    2026-12-14 - siehe `CHANGELOG.md` und `native-inference.md`, „B31 P2, step 3“; RTX Vulkan
    pp512/1024/2048/4096 jetzt 50.200 / 57.700 / 53.500 / 46.400, llama.cpp 52.000 / 49.200 /
    51.500 / 50.400):* pp512 GPU 8,97 ms (Linear 5,29 + `splitsum` 0,57, `flashcm` 1,61),
    Wandzeit 10,2 gegen 9,8 ms. Die Vorgaben (256 Arbeitsgruppen, Bereiche ab 256 Eingängen, nur der letzte kürzer)
    sind nur auf der RTX 5090 gemessen; auf kleineren GPUs können geteilte Produkte, die
    vorher ohne Barriere nebeneinander liefen (Q/K/V, die vier DeltaNet-Projektionen), mehr
    kosten als bringen (Claude-Review 2026-12-14). Nächster Schritt: auf einer anderen GPU
    mit Matrix-Einheiten nachmessen (flydev bietet AMD an), ggf. das Budget an der Zahl der
    Recheneinheiten ausrichten; `splitsum` ließe sich in den nachfolgenden Kernel falten.
    Aus dem Codex-Review (2026-12-14, nicht behoben): (a) Die Zahl der Speicherreservierungen
    wird nirgends gezählt; ist `maxMemoryAllocationCount` (unter Windows oft 4096) schon
    erreicht, ist die Reservierung des Zwischenspeichers (32 MiB, einmal je Backend) ungültig
    statt sicher abgefangen - dasselbe Risiko hat jede Reservierung schon vorher. (b) Kein Test
    erzwingt eine gescheiterte Reservierung des Zwischenspeichers (Rückfall auf einen Dispatch,
    `CmSplitGroups` 0). (c) Der Test prüft die Zahl der Bereiche je Produkt nicht direkt
    (`CmSplits` ist protected). Nächster Schritt: Zähler der Reservierungen in `TInferVulkan`
    mit Prüfung vor jedem `vkAllocateMemory`, dann (b) über ein Limit im Test.
  - *Offen (Review 2026-12-14, nicht gemessen): Arbeit je Command-Buffer.* `BatchFlush` teilt
    einen Batch in höchstens 8 Command-Buffer (Flush nach Schicht 0 und jeder vierten), der
    letzte nimmt den Rest: bei 36 Schichten 12 Schichten plus Kopf. Größere Stücke
    vervielfachen die Arbeit darin (Qwen3-8B: 682 statt 256 Zeilen). Auf einer schwachen
    iGPU unter Windows könnte ein Command-Buffer über die 2 s der TDR-Erkennung kommen
    (Geräteverlust); das Risiko bestand bei 256 Zeilen schon in kleinerem Maß. Nächster
    Schritt: auf einer iGPU mit einem großen Modell messen; falls nötig nach Arbeit statt nach
    Schichten flushen oder die Stückzeilen nach Rechenleistung begrenzen.
  - *Plan (offen; (1), (2) und (3) erledigt - Split-K, 32×32 je Subgruppe, Aktivierungen
    einmal je Eingabe in Halbfloats mit gepackten Stores, siehe `CHANGELOG.md` und
    `native-inference.md`, „B31 P2, step 4“ und „step 5“; aus (4) die Halbfloats aus den
    erzeugenden Kerneln, „step 6“ (2026-12-15); `splitsum.comp` gefaltet bzw. vermieden,
    „step 7“ (2026-12-15): nebeneinander aufgezeichnete Produkte teilen das Split-Budget,
    O und down überlassen ihre Teilsummen `addnorm.comp`; RTX Vulkan pp512/1024/2048/4096
    jetzt 58.000 / 64.400 / 59.400 / 50.700, GPU-Zeit pp512 7,60 ms):* (4) weitere
    Fusionen: `splitsum.comp` läuft nur noch für das down des letzten Layers (dort folgt
    `add.comp` statt `addnorm.comp`); `addnorm.comp` arbeitet seit Schritt 8 (2026-12-15,
    `native-inference.md`, „step 8“) auf Spaltenpaaren (0,56 -> 0,34 ms bei pp512); nebeneinander zählen nur Q/K/V und gate/up (DeltaNet-Projektionen und Experten
    nicht); gemischte Gewichtstypen in gate/up sind ungetestet (Q/K/V prüft
    `Qwen3GgufMatchesCpu` seit 2026-12-15 mit F32-K, `native-inference.md` „step 7“; bleibt
    nur eines der beiden auf den Matrix-Einheiten, zählt es mit und ohne Fehler gleich - bei
    jeder Breite, prüfen ließe es sich nur direkt an `TQwen3Vulkan.SideGroups`); bei
    gemischten Q/K/V rechnet V seine Eingabe erneut in Halbfloats um (K dazwischen erhöht
    `BatchOps`, `RecordProduct` prüft `fCmHalfOps`: eine Barriere und `tohalf.comp` mehr je
    Layer, Review 2026-12-15) - nur für solche Modelle, ungemessen; die erste
    Norm vor Schicht 0 (`rmsnorm.comp`), GeGLU (Gemma), die Normen der übrigen Blöcke
    und ein Merge vor einem Ausgangs-Gate nutzen `tohalf.comp` weiter. Die Bitgleichheit
    der `-DXHALF`-Builds prüft `HalfWritingKernelsMatchPlain` auf jedem Gerät, auf dem die
    Tests laufen; gemessen ist sie bisher nur auf der RTX. `swiglu.comp` dispatcht ab etwa
    16 Mio. Werten (`-DXHALF`; schlicht ab 8,4 Mio.) mehr als die garantierten 65535
    Workgroups (älter als Schritt 6, Claude-Review 2026-12-15; Desktop-GPUs erlauben mehr) -
    bei Bedarf im Shader über die Werte schleifen. pp4096 bleibt bei 0,98 von llama.cpp (Attention, siehe oben). Eingänge über
    32 MiB in Halbfloats bleiben in floats (die Stückzeilen begrenzen Zeilen × breiteste
    elementweise Zeile auf 65535 × 128 Werte, also 16 MiB, den Eingang der O-Projektion auf
    das Doppelte; eine breite DeltaNet-Ausgangsprojektion kann darüber liegen); der Zwischenspeicher wird erst beim ersten
    Produkt auf den Matrix-Einheiten angelegt, aber gleich in voller Größe; der
    Rückfall nach einer gescheiterten Reservierung des Zwischenspeichers ist wie bei Split-K
    nicht getestet (Claude-Review 2026-12-14).
  - *Wertebereich:* f16 endet bei 65504 (größere Aktivierungen oder Gewichte werden
    unendlich) - Zeilen mit einer Zweierpotenz skalieren. Einheiten bleiben per Vorgabe an
    (Nutzerentscheidung 2026-12-14).
- **AMD-Nachmessung von flydev (Forum, 2026-12-18; Werte, Schalter und Skript:
  github.com/flydev-fr/mormot2-ai-sh17, Branch `bench/rx9060xt-v0.1.0`,
  `main-cf77872/RESULTS.md`, von uns nicht nachgerechnet):** RX 9060 XT, Vulkan, `main` bei
  `cf77872`. Der AMD-Treiber wechselte zwischendurch von 26.11.2 auf 26.12.1 und machte alles
  schneller, auch llama.cpp; deshalb hat flydev den Build von PR #6 in derselben Sitzung neu
  gemessen. Die Zahlen sind nur untereinander vergleichbar. Treiber 26.12.1, Median aus 5
  Läufen, Tokens/s:

  | Test | Build PR #6 | main `cf77872` | llama.cpp b12977 | main / llama.cpp |
  |---|---|---|---|---|
  | pp512 | 18.163 | 21.763 | 21.494 | 1,01 |
  | pp1024 | 17.210 | 18.726 | 21.014 | 0,89 |
  | pp2048 | 15.033 | 16.296 | 19.594 | 0,83 |
  | pp4096 | 11.972 | 12.793 | 16.653 | 0,77 |
  | tg128 @ d0 | 307,3 | 305,5 | 351,5 | 0,87 |
  | tg128 @ d512 | 281,8 | 281,4 | 318,3 | 0,88 |

  - Die Schritte seit PR #6 bringen dort +20 % bei pp512 und +6 bis 9 % bei längeren Prompts.
    Ab 1K Tokens bleibt der Abstand zu llama.cpp (0,89 bis 0,77 bei 4K) - auf der RTX lag
    pp4096 bei 0,98; auf AMD ist die lange Seite also der offene Teil.
  - Der Decode-Verlust von 4 % bei Tiefe 512 ist weg (282,6 mit Matrix-Einheiten, 281,3 mit
    `LAI_VULKAN_COOPMAT=0`, der PR-#6-Build ebenso): vermutlich lag er am Treiber.
  - Split-K schadet kaum noch: 0, 64 oder 128 Gruppen etwa +3 % bei pp512 und +1 % bei
    pp2048, 512 Gruppen kosten 20 % bei pp512.
  - `LAI_CM_HALF` und `LAI_FOLD_SUMS` helfen auch dort (etwa +5 % und +1,5 % bei pp512).
  - Token-Hashes auf beiden Builds gleich und gleich wie bei 0.1.0.
  - Der Fehlschlag von `HalfWritingKernelsMatchPlain` (Fall #15, `addnorm` 2 × 2048) auf der
    RX 9060 XT ist mit PR #7 von flydev behoben (gemergt 2026-12-21), siehe CHANGELOG.
- **Messen:** pp512 gegen llama.cpp auf der RTX (Bench-Ordner `.work/flybench`
  mit `llama-bench.exe` b12977 und der Modelldatei). Eine AMD-Karte haben wir nicht; flydev
  misst nach (siehe oben, 2026-12-18).
- **Rückmeldung an flydev** im Forum steht noch aus (Nutzer antwortet selbst).

## B33 — Modelle über dem VRAM nach dem Vorbild von Strata (aufgenommen 2026-12-16)

Kein Auftrag, Plan in Stufen mit einer Messung davor (Nutzerentscheidung 2026-12-16: beide
Ziele - das große Modell auf der RTX 5090 und dasselbe Modell auf kleineren Karten bei Kunden).
Vorlage: Strata (github.com/Niko1221/Strata, MIT, gelesen bei `4f07a6b`, Release 0.2.33).
Gelesen wurden dort `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md` (Abschnitte „How it works“ und
„Memory modes“), `docs/QUANTS.md`, `docs/QWEN4_35B.md` und `docs/VRAM_ELASTIC.md` - **nicht**
der Engine-Code und nicht das Paper (`docs/paper/Strata-Paper.pdf`). Von unserer Seite gelesen:
README, dieser Backlog und die Kopfkommentare von `mormot.ai.infer.decoder` und
`.model.qwen3.cuda` bei `7be39f6`. Alles unten ist vor einer Entscheidung am Code zu prüfen.

- *Prinzip von Strata:* Ein Mixture-of-Experts-Modell braucht je Token nur wenige Experten
  (Qwen3.8-Flash-Next: 512 je Schicht, 10 je Token, 48 Schichten). Deshalb liegt auf der GPU nur,
  was jedes Token braucht (Attention, DeltaNet, Router, geteilte Experten, Ausgabekopf,
  MTP-Schicht, KV-Cache), dazu ein **Experten-Cache**, der den Rest des VRAM mit den
  meistgenutzten Experten füllt und sich im Gespräch anpasst. Alle Experten liegen im RAM
  (gepinnt); was nicht auf der Karte liegt, rechnet die CPU, gleichzeitig mit der GPU. Die
  N-Gramm-Tabelle bleibt auf der SSD (wenige Zeilen je Token). Die MTP-Schicht des Modells
  entwirft bis zu 3 Tokens, ein Durchgang prüft sie (laut Strata 2,4-3,2 Tokens je Durchgang,
  1,6-1,8-fach). Prompts laufen in Blöcken bis 8192 Tokens, die Experten der nächsten Schicht
  werden währenddessen zur GPU gestreamt.
- *Umfang der Vorlage:* rund 1,1 Mio. Zeilen C++/CUDA/HIP/SYCL/Metal, Kernel je Modell und
  Kartengeneration. Ein Port ist kein Ziel; übernommen werden Ideen, kein Code. Strata bindet
  ggml ein (i-Quants auf der CPU) - bei uns ausgeschlossen (Engine ohne fremde Bibliothek).
- *Was die Engine schon hat:* Mixture of Experts auf CPU, CUDA und Vulkan mit Expertenwahl
  auf dem Gerät (Qwen3-30B-A3B, gpt-oss-20b, Gemma 4 26B-A4B); Gated DeltaNet (Qwen3.5/3.8);
  `TDecoderRouteTape` (Wahl je Token und Schicht aufzeichnen und wieder einspielen);
  Prompt-Cache und `TDecoderContext.Truncate`; Forward über mehrere Zeilen mit allen Logits;
  CPU-Kernel mit AVX2 und NEON; geteilte GGUF-Dateien. Vulkan deckt AMD, Intel und Apple mit
  einem Backend ab, wofür Strata drei pflegt.
- *Was fehlt:* (a) ein Modell, das nur zum Teil auf dem Gerät liegt - heute liegt es ganz auf
  einem Backend; (b) MTP-Entwurf mit Prüfdurchgang (B24, zweiter Schritt); (c) die
  N-Gramm-Tabelle (B26); (d) 2- und 3-Bit-Formate (IQ2_XS, IQ3_XXS, IQ3_S und Stratas eigene
  Packs); (e) KV-Cache mit 8 Bit und KV-Streaming aus dem RAM ab 64K (Bezug: B22).
- *Bezug zu früheren Entscheidungen:* Der Vergleich D8 vom 2026-11-16 stellte „ein Modell über
  dem VRAM“ zurück. Stufe 4 wäre die Umkehr dieser Entscheidung und braucht deshalb das
  Ergebnis von Stufe 1 und eine eigene Nutzerentscheidung. Stufen 2 und 3 sind davon
  unabhängig: Qwen4-35B-A3B passt in 4 Bit ohne Tabelle in die 5090 (B26: 21-25 GB).

### Stufe 1 — Messung: Trefferquote eines Experten-Caches (klein, zuerst)

Frage: Welcher Anteil der Expertenaufrufe trifft einen Cache von N Experten, und wie viel
Arbeit bleibt je Token für die CPU? Ohne diese Zahl ist Stufe 4 nicht zu beurteilen.

- *Werkzeug:* ein Demo-Programm `demos/infer/route-stats` (Name Vorschlag), nur CPU oder
  Expertenwahl auf dem Host, `RouteTape` im Modus `drmRecord`. Das Band hält Ids und Gewichte in
  der Reihenfolge der Rechnung (Schicht für Schicht, die Zeilen eines Chunks der Reihe nach);
  das Programm schreibt die Chunk-Längen mit, damit jede Wahl ihrer Schicht und ihrem Token
  zuzuordnen ist. Ausgabe je Lauf als JSONL (Modell, Datei-Hash, Prompt-Id, Phase
  Prefill/Decode, Schicht, Token, Ids). Die Auswertung liest nur diese Dateien, kein Modell.
- *Vorher nötig (2026-12-31, am Code geprüft):* `TDecoderRouteTape` hält Ids und Gewichte nur in
  `protected`-Feldern (`fChosen`, `fWeights`); öffentlich sind `Clear`, `Add`, `Mode`, `Pending` und die
  Zähler des Abspielens. Zuerst einen lesenden Zugang ergänzen (Ids und Gewichte je geroutetem
  Token, dazu die Zahl der Experten je Token), mit Test gegen eine über `Add` bekannte Folge.
- *Modelle:* Qwen3-30B-A3B Q4_K_M und gpt-oss-20b (beide laufen heute); Qwen4-35B-A3B, sobald
  es lädt (Stufe 3) - seine Verteilung zählt, die anderen zeigen nur, ob die Methode trägt.
- *Prompts:* die acht deutschen Aufgaben aus D8 (`tests/data/route-stats/prompts-d8.json`, seit
  2026-12-31 im Repo), dazu je zwei Code-Agent-Verläufe mit
  Tool-Aufrufen und zwei lange Dokumente (32K). Mindestens 20 Gespräche, 256-1024 erzeugte
  Tokens je Antwort. Zwei Hälften: aus der einen entsteht ein Profil, gemessen wird auf der
  anderen (sonst misst man das Auswendiglernen der Prompts).
- *Kennzahlen, getrennt nach Prefill und Decode:*
  1. Verteilung je Schicht: Anteil der Aufrufe, den die N häufigsten Experten decken (N = 1 bis
     alle).
  2. Trefferquote für VRAM-Budgets von 8, 12, 16 und 24 GB: Budget minus dichter Teil,
     KV-Cache und Reserve, geteilt durch die Größe eines Experten im jeweiligen Format, ergibt
     die Zahl der Plätze. Drei Strategien: festes Profil (aus der ersten Hälfte), LFU mit
     Abklingen (passt sich im Gespräch an) und als Obergrenze das Orakel (Belady, kennt die
     Zukunft).
  3. Je Token: Verteilung der Zahl verfehlter Experten über alle Schichten und die Bytes, die
     die CPU dafür liest (Median, 90. und 99. Perzentil - das Tempo bestimmt der schlechte
     Fall, nicht der Mittelwert).
  4. Anteil der (Token, Schicht)-Paare ganz ohne Fehlgriff: So oft bräuchte eine Schicht den
     Host gar nicht.
- *Zeitmodell (grob, nur zur Einordnung):* Zeit je Token = GPU-Zeit + Zahl der Schichten mit
  Fehlgriff × Kosten eines Host-Umwegs + verfehlte Bytes / Durchsatz der CPU-Kernel. Anhalt
  für den Umweg aus unseren Zahlen: Qwen3-30B-A3B decodiert auf CUDA 97 Tokens/s mit Wahl auf
  dem Gerät und 39 mit Wahl auf dem Host, also rund 15 ms je Token für den Umweg über alle
  Schichten. Das ist eine Obergrenze (der alte Host-Pfad war nicht auf wenige Umwege gebaut).
  Den CPU-Durchsatz liefert `llm-bench` (CPU-Decode 25 Tokens/s bei allen Experten auf der
  CPU, 22 Threads, 2027-01-02).
- *Gegenprobe:* Mit gleichverteilt zufälliger Wahl muss die Trefferquote bei
  Plätze / Experten liegen; mit einem Band, das immer dieselben k Experten wählt, bei 100 %,
  sobald k Plätze da sind. Schlägt eins davon fehl, zählt die Auswertung falsch.
- *Schwelle für Stufe 4 (Vorschlag, Nutzer entscheidet):* weiter nur, wenn das Zeitmodell bei
  12 GB auf der zweiten Hälfte mindestens die Hälfte des Tempos mit vollem VRAM und mindestens
  das Doppelte des reinen CPU-Tempos ergibt.

### Stufe 2 — MTP-Entwurf mit Prüfdurchgang (= B24, zweiter Schritt)

- Decode-Graph für k Zeilen auf CUDA und Vulkan, Decode-Attention für 2-8 Zeilen (B22 2e deckt
  eine Zeile ab), Annahme-Regel (Greedy: gleiche Argmax), Rücknahme mit `Truncate` und für die
  DeltaNet-Schichten ein gesicherter Zustand je angenommener Länge.
- Die MTP-Schicht selbst: bei Qwen4-35B-A3B eine Schicht volle Attention im selben File
  (B26: `mtp_num_hidden_layers` 1, eigene `rope_theta`); Tiefe 2 als Vorgabe (Unsloth:
  Annahmerate rund 0,89 / 0,68 / 0,5 bei Tiefe 1 / 2 / 3).
- Zusatz aus Strata, erst nach Messung: Entwurf aus dem Prompt („prompt lookup“, bis 5 Tokens,
  wenn die Antwort Kontext wiederholt; dort 6-11 % bei Code-Edits, sonst nichts).
- Prüfstein: Greedy-Ausgabe mit und ohne Entwurf Token für Token gleich, auf allen drei
  Backends. Gegenprobe: ein Entwurf, der absichtlich falsche Tokens liefert, ändert die
  Ausgabe nicht, nur das Tempo.

### Stufe 3 — N-Gramm-Tabelle auf dem Host (= B26)

- Zweite GGUF-Datei per mmap einblenden, Schlüssel bilden, Zeilen entpacken und in den
  Forward einspeisen; auf CUDA und Vulkan bleibt die Tabelle auf dem Host. Format der
  Unsloth-Dateien: IQ4_NL (nur Zeilen entpacken, kein Matrixprodukt); welche Formate die
  übrigen Tensoren brauchen (etwa Q5_K), gegen die GGUF-Header prüfen. Schlüsselbildung und
  Hashing: `tech_report.pdf` beschreibt sie nicht (gelesen 2026-12-11), der
  Transformers-Code ist noch nicht gelesen (B26, offene Punkte 3).
- Strata liest die Tabelle am OS-Cache vorbei (`--ple-io direct`) und überlappt das Lesen mit
  der Rechnung; bei uns zuerst schlicht per mmap, das Vorauslesen erst nach Messung.
- Ergebnis von Stufe 2 und 3: Qwen4-35B-A3B läuft auf der RTX 5090 ganz im VRAM (Ziel eins).
  Vergleichszahl: Unsloth mit llama.cpp 174,9 Tokens/s, 224,0 mit MTP (B26).

### Stufe 4 — Experten-Cache auf dem Gerät, der Rest auf der CPU (nur nach Stufe 1)

- *Bausteine:* je Schicht eine Belegungstabelle (Experten-Id -> Platz oder -1) auf dem Gerät;
  der Route-Kernel teilt die k gewählten in Treffer und Fehlgriffe; Treffer rechnet das Gerät
  wie heute, für Fehlgriffe gehen Ids, Gewichte und der Eingang der Schicht an den Host, die
  CPU rechnet sie aus dem RAM und liefert die Summe zurück; Zähler je Experte und ein Austausch
  zwischen den Tokens (nie mitten im Graph). Start mit einem festen Profil aus Stufe 1, das
  Anpassen im Gespräch als zweiter Schritt.
- *Hauptrisiko:* der Umweg über den Host je Schicht (siehe Zeitmodell). Zu klären am Prototyp
  einer einzigen Schicht: ob ein CUDA-Graph je Token zu halten ist oder je Schicht mit
  Fehlgriff geteilt werden muss, und was eine Vulkan-Batch dabei kostet. Wie Strata GPU und CPU
  nebeneinander laufen lässt, steht in `engine/src/core/expert_cache.cpp` und im Paper - vor
  dem Konzept lesen.
- *Nur für Karten mit eigenem Speicher:* Auf Apple-GPUs und Adreno teilen sich CPU und GPU den
  Speicher, dort gibt es nichts aufzuteilen.
- *Prüfstein:* Logits gegen den Lauf mit allen Experten auf dem Gerät (dieselbe Regel wie
  heute gegen die CPU); mit `RouteTape` im Modus `drmReplay` bleiben Rechnung und Wahl getrennt
  prüfbar. Gegenproben: ein vertauschter Platz in der Belegungstabelle und ein Experte, der
  während eines Tokens ausgetauscht wird, müssen auffallen.

### Stufe 5 — 2- und 3-Bit-Formate (zuletzt, nur für Qwen3.8-Flash-Next)

- Nötig erst, wenn ein Modell wie Qwen3.8-Flash-Next (125B) in 64 GB RAM soll: Unsloths
  `UD-IQ4_XS` hat 93,7 GB, die Experten allein 55,4 GiB. Eigene Kernel für IQ2_XS, IQ3_XXS und
  IQ3_S auf CPU, CUDA und Vulkan (Codebuch-Formate, je Format eigene Tabellen) - der größte
  Aufwand je Nutzen in dieser Liste und das größte Risiko für die Qualität. Die Lizenz des
  Modells (eigene Community-Lizenz, B26) ist vorher zu klären.
- Zusammen mit dem KV-Cache in 8 Bit und KV-Streaming ab 64K (Strata: rund 13,7 KB RAM je
  Kontext-Token), Bezug B22.

- *Lizenz:* Strata steht unter MIT; als Ideengeber in die Tabelle „Vorlagen und Lizenzen“ in
  `native-inference.md` aufnehmen, bevor etwas daraus entsteht. Die Modelle haben eigene
  Lizenzen.
- *Nächster Schritt:* Stufe 1 nach dem Arbeitsauftrag unten, erweitert um den Nachtrag zu
  inferrax (ein Demo-Programm und eine Auswertung, kein Kernel). Stufen 2
  und 3 können parallel beginnen, sie hängen nicht an der Messung.

### Nachtrag 2026-12-31 — inferrax als zweite Vorlage: Fehlgriffe nachladen statt auf der CPU rechnen

Kein Auftrag, Ergänzung zu den Stufen 1 und 4. Vorlage: inferrax
(github.com/erfanzar/inferrax, MIT, gelesen bei `cf96bb0`). Gelesen wurden dort
`src/experts.rs` (Datenstrukturen, `schedule`, `touch`, `pick_eviction_victim_for`,
`alloc_slab_slice`, `resolve`, `read_job`), `src/checkpoint.rs` (`open`, `prefetch_expert`,
`release_file_cache`) und das README in Auszügen - **nicht** die Metal-Kernel (`native/`),
die Modell-Graphen, `scheduler.rs` und nichts nachgemessen (alle Zahlen sind Angaben des
Autors auf M5 Max / M5 Pro). Rund 82 000 Zeilen Rust, nur Apple Silicon, wenige Commits.
Alles unten ist vor einer Entscheidung am Code zu prüfen.

- *Unterschied zu Strata:* Strata hält alle Experten im RAM und lässt die CPU rechnen, was
  nicht auf der Karte liegt. inferrax hält die Experten **nur in der Datei** (SafeTensors
  per mmap, je Tensor nur Shard, Byte-Bereich, Typ und Form) und **lädt einen verfehlten
  Experten nach**: Lese-Threads schreiben seine zwei bis drei Bereiche (Gewichte, Scales,
  Biases) mit `pread` direkt in einen Platz des GPU-Pools, die Schicht wartet darauf
  (`resolve` blockiert auf dem Kanal). Gerechnet wird immer auf der GPU, die CPU rechnet
  keinen Experten. Der Engpass ist damit der Lesedurchsatz, nicht der Umweg über den Host.
- *Der Cache im Einzelnen:* Schlüssel (Tensorname, Experten-Id), Grenze in Bytes, die auch
  laufende Ladevorgänge mitzählt. Verdrängung in zwei Segmenten (SLRU): ein neuer Eintrag
  steht auf Probe, erst der zweite Zugriff schützt ihn (geschützter Teil rund 75 % des
  Budgets) - ein einmaliger Durchlauf über viele Experten räumt den heißen Kern nicht ab.
  Ab 256 MiB Budget dazu LFU: 16-Bit-Zähler je (Tensor, Experte), alle 65 536 Operationen
  halbiert; verdrängt wird der seltenste aus 16 Kandidaten vom Kopf der Liste. Die Zähler
  liegen in einer Tabelle je Tensor und überleben die Verdrängung (vermutlich das
  „Ghost-LFU“ des README). Verkettung über u32-Indizes
  in einem kompakten Feld, getrennt von den Nutzdaten.
- *Speicher:* Slabs von 64 bis 256 MiB mit einer Größenklasse je Slab, Plätze in Vielfachen
  von 256 Bytes, freie Plätze je Größe. Ein verdrängter Platz gleicher Größe geht direkt an
  den neuen Experten (keine Allokation im laufenden Betrieb). Die Experten der Schicht, die
  gerade rechnet, sind gegen Verdrängung gesperrt (`pinned_prefix`). Je Tensor eine feste
  Tabelle mit 512 Einträgen (GPU-Adresse, Länge) für den Kernel - das entspricht unserer
  geplanten Belegungstabelle, begrenzt aber auf 512 Experten je Schicht.
- *Überlappung:* Der Router läuft zuerst; die Treffer rechnet die GPU sofort, die Fehlgriffe
  liest der Pool währenddessen (`prefetch_experts_3`, im README „hit/miss GPU-I/O overlap“).
  Nach einer Verdrängung baut der Cache 128 Treffer lang keine indirekten Tabellen
  (`resume_at_hit`), damit er im Umbruch nicht zusätzlich Arbeit erzeugt.
- *Datei und Betriebssystem:* sequenzielles Vorauslesen auf den Lese-Handles abgeschaltet
  (`F_RDAHEAD` 0), `F_NOCACHE` nur auf Wunsch - der Seiten-Cache des Systems dient als
  zweite Stufe hinter dem Pool. Nach dem Packen in GPU-Puffer gibt `release_file_cache` die
  Seiten des mmap frei (`msync` mit `MS_INVALIDATE`).

**Folgen für diesen Eintrag**

- *Stufe 1, zusätzliche Strategie und Kennzahl:* neben festem Profil, LFU mit Abklingen und
  Orakel eine vierte Strategie „SLRU + LFU-Stichprobe“ nach inferrax (Parameter wie oben).
  Zu Kennzahl 3 kommen die Bytes, die je Token **nachzuladen** wären, getrennt nach „liegt
  im RAM“ und „muss von der SSD“ (Median, 90. und 99. Perzentil). Das Band aus `RouteTape`
  reicht dafür, es braucht kein neues Programm.
- *Stufe 1, zweites Zeitmodell:* Zeit je Token = GPU-Zeit + verfehlte Bytes / Durchsatz des
  Hochladens (Host -> VRAM) + Anteil von der SSD / Lesedurchsatz. Beide Durchsätze vorher
  auf dem RTX-Rechner messen (ein Puffer in der Größe eines Experten, 1000 Wiederholungen;
  NVMe mit kalten und warmen Seiten). Die Schwelle für Stufe 4 gilt dann für das bessere
  der beiden Modelle.
- *Stufe 4, Variante b (neu):* Fehlgriffe nicht auf der CPU rechnen, sondern in einen Platz
  auf der Karte laden und dort rechnen. Vorteil: kein Host-Umweg im Graph, keine CPU-Kernel
  für neue Formate, ein Rechenweg statt zwei (Prüfstein bleibt „Logits gleich“). Nachteil:
  Ein Token mit vielen Fehlgriffen wartet auf Hochladen und Lesen; auf einer Karte mit
  eigenem Speicher kommt zum Lesen der Weg über PCIe dazu, den inferrax nicht hat.
  Zwischenform für Rechner mit genug RAM: Experten im RAM wie bei Strata, aber Fehlgriff =
  Hochladen statt CPU-Rechnung. Welche Variante trägt, entscheidet Stufe 1.
- *Korrektur zu „Nur für Karten mit eigenem Speicher“:* Das gilt für Variante a (GPU/CPU
  aufteilen). Variante b hat auch bei geteiltem Speicher einen Zweck: ein Modell, das
  größer ist als der Speicher des Rechners, mit den Experten auf der SSD (inferrax nennt
  95B in rund 23 GiB). Auf dem Mac geht das über Vulkan nur, wenn der Platz im Pool ohne
  Kopie beschrieben werden kann - zu prüfen.
- *Ohne GPU-Bezug übernehmbar (Ideen, kein Code):* Tensor-Verzeichnis mit Byte-Bereichen
  statt geladener Tensoren (`mormot.ai.infer.loader.safetensors` und `.gguf` prüfen, was
  davon schon da ist), Lese-Pool mit Positionslesen (`pread`; Windows: `ReadFile` mit
  Offset), SLRU/LFU, Slab-Verwaltung, Schicht-Sperre.
- *Nicht übertragbar:* GPU-Puffer ohne Kopie über mmap-Bereichen (nur geteilter Speicher);
  die macOS-Aufrufe (`F_RDAHEAD`, `F_NOCACHE`, `F_RDADVISE`) - unter Linux
  `posix_fadvise` (`RANDOM`, `WILLNEED`, `DONTNEED`), unter Windows
  `FILE_FLAG_RANDOM_ACCESS`; die Struktur von `checkpoint.rs` (5230 Zeilen, Lader und
  Sonderfälle je Modell vermischt).
- *Gegenproben für den Cache (zusätzlich zu Stufe 4):* ein Band mit einmaligem Durchlauf
  über alle Experten darf die geschützten Einträge nicht verdrängen; ein Experte der
  gesperrten Schicht darf nie Opfer sein; ein Ladefehler (abgeschnittene Datei) muss als
  Fehler ankommen und das reservierte Budget freigeben. inferrax hat zu allen dreien Tests
  in `experts.rs` - als Liste der Fälle lesen, nicht übernehmen.
- *Lizenz:* inferrax steht unter MIT (Copyright Erfan Zare Chavoshi); das mitgelieferte
  `vendor/surgecore` steht laut seiner `Cargo.toml` unter Apache-2.0 und wurde nicht gelesen. Als Ideengeber in die
  Tabelle „Vorlagen und Lizenzen“ in `native-inference.md` aufnehmen, bevor etwas daraus
  entsteht.
- *Nächster Schritt:* unverändert Stufe 1, erweitert um die vierte Strategie, die
  Nachlade-Bytes und die zwei Durchsatz-Messungen.

### Nachtrag 2027-01-02 — ESPA/LUMI: Messwerte gegen mehrere unserer Annahmen

Kein Auftrag, Ergänzung zu den Stufen 1 und 4. Quelle: arXiv 2612.29160 (Abschnitte 3 und 4 in
Auszügen gelesen, Anhang und Code nicht; ein öffentliches Repository habe ich nicht gefunden, die
Lizenz ist damit offen). LUMI hält die Experten auf der SSD, im RAM und auf der GPU und rechnet
bitgleich. Alle Zahlen sind Angaben der Autoren, meist DeepSeek-V4-Pro (1,6 Bio. Parameter) auf
einem Laptop mit 24 GB VRAM: rund 2 Tokens/s, mehr als die Hälfte der Zeit liest die SSD.

- *Was dort nichts brachte* (Tabelle 6 des Papers). SLRU, LFU und das Rechnen auf der CPU stehen
  auch in unseren Stufen 1 und 4 oder im Nachtrag zu inferrax:

  | Ansatz | Messung der Autoren |
  |---|---|
  | Experten vorhersagen und vorab laden | Decode 20 % langsamer, Trefferquote 2 % |
  | SLRU statt LRU | Tokenzeit −0,6 % (Rauschen) |
  | LFU statt LRU | Tokenzeit +78 % |
  | Fehlgriffe auf der CPU rechnen | fast kein Gewinn, CPU und Kopien teilen sich den Speicher |
  | beim Prompt ganze Schichten laden | 2,9-mal so viele Bytes wie nur die gewählten Experten |

- *Bedeutung für uns:* Laut den Autoren nutzt V4-Pro seine Experten fast gleichmäßig, die
  Trefferquote hängt dann nur an der Größe des Caches (11 % bei 88, 26 % bei 352 Plätzen). Strata
  setzt bei Qwen3.8-Flash-Next auf das Gegenteil. Welches Bild für unsere Modelle gilt, ist genau
  die Frage von Stufe 1; sie wird dadurch wichtiger. Die Werte gelten für Experten, die nicht in
  den RAM passen, und sind auf „alles im RAM“ nicht ohne Messung übertragbar.
- *Übernehmbar als Idee:* LRU mit einem festen Platz je Schicht; GPU-Cache immer Teilmenge des
  RAM-Caches; Prompt in Wellen von der Größe des GPU-Caches.
- *Gespräche:* Der Verlauf wird nur angehängt, Antworten werden bytegleich wieder eingesetzt, und
  gekürzt wird selten und in großen Schritten (auf 60 %), damit der Prompt-Cache gültig bleibt. Das
  beträfe den Aufrufer (Agent-Schleife, Gateway), nicht die Engine, und wäre auch ohne B33 nützlich.
- *Nächster Schritt:* unverändert Stufe 1, zusätzlich die Verteilung der Zugriffe je Experte
  ausgeben (gleichmäßig oder wenige häufige).

### Arbeitsauftrag Stufe 1: Messung für den Experten-Cache

**Stand beim Ablegen (2026-12-31):** Der Text unten ist der Auftrag im Wortlaut, nur die Überschriften
sind eingerückt. Er beschreibt den Stand vor dem Ablegen; überholt sind:

- *Schritt 0:* Der Nachtrag steht schon hier (direkt über diesem Auftrag). Offen ist nur die Zeile
  für inferrax in der Tabelle in `native-inference.md`.
- *D8-Texte:* liegen seit 2026-12-31 in `tests/data/route-stats/prompts-d8.json`, den Nutzer nicht mehr
  danach fragen. Es fehlen die Code-Agent-Verläufe und die langen Dokumente.

Stand 2026-12-31, geschrieben gegen `d84051f` (mormot2-ai). Auftrag für einen Agenten im Repo,
ohne Vorwissen aus der Session, in der er entstand.

#### Ziel

Eine Zahl, mit der der Nutzer über B33 Stufe 4 entscheiden kann: Wie viel Tempo bleibt, wenn
nur ein Teil der Experten eines MoE-Modells auf der Karte liegt - einmal mit den Fehlgriffen
auf der CPU (Variante a, Strata), einmal mit Nachladen auf die Karte (Variante b, inferrax)?

**Nicht Teil des Auftrags:** kein neuer Kernel, keine Änderung an CUDA-, Vulkan- oder
CPU-Rechenwegen, kein Experten-Cache in der Engine, keine Stufe 2 bis 5. Der Auftrag endet mit
einem Bericht; über Stufe 4 entscheidet der Nutzer.

#### Zuerst lesen

1. `docs/backlog.md`: der Kopf (Regeln für jeden Eintrag) und B33 ganz, vor allem Stufe 1.
2. Den Nachtrag `B33-Nachtrag-inferrax.md` (liegt diesem Auftrag bei).
3. `src/infer/mormot.ai.infer.decoder.pas`: `TDecoderRouteTape`, `TDecoderRouteMode`,
   `TDecoderModel.Route`, die Felder `Experts` und `ExpertsUsed` der Konfiguration.
4. `demos/infer/llm-bench.lpr` (Aufbau eines Demo-Programms, Schalter `LAI_ROUTE_HOST`).
5. `tests/test.infer.qwen3.pas` und `tests/test.infer.cuda.pas`: wie die Tests das Band nutzen.

#### Schritt 0 — Nachtrag einpflegen

Den Text aus `B33-Nachtrag-inferrax.md` unverändert ans Ende von B33 in `docs/backlog.md`
setzen (nach dem letzten Punkt „Nächster Schritt“, vor `## B22`). inferrax als Ideengeber in
die Tabelle „Vorlagen und Lizenzen“ in `docs/native-inference.md` aufnehmen (MIT, gelesen bei
`cf96bb0`, nur Ideen). Eigener Commit.

#### Schritt 1 — Aufzeichnen: `demos/infer/route-stats`

- **Lücke im Band:** `TDecoderRouteTape` hält `fChosen` und `fWeights` nur `protected`. Einen
  lesenden Zugang ergänzen (Zahl der aufgezeichneten Tokens, Zeiger auf Ids und Gewichte),
  ohne das Verhalten von `drmRecord`/`drmReplay` zu ändern. Vorschlag, im Stil der Klasse.
- **Programm:** lädt ein Modell, hängt ein Band im Modus `drmRecord` an, lässt Prompts aus
  einem Ordner laufen (Chat-Template des Modells, Greedy) und schreibt je Lauf eine JSONL-Datei.
- **Zuordnung:** Das Band kennt weder Schicht noch Token, nur die Reihenfolge (Schicht für
  Schicht, die Zeilen eines Chunks der Reihe nach). Das Programm schreibt deshalb je
  `Forward` die Zahl der Zeilen mit und rechnet daraus Schicht und Token zurück. Bei Gemma 4
  (`dfDenseMoe`) und gemischten Modellen nur die Schichten mit Experten zählen.
- **Kopfzeile je Datei:** Modell, Datei-Hash, Format der Experten, `Experts`, `ExpertsUsed`,
  Zahl der Schichten mit Experten, Bytes eines Experten (Gate + Up + Down samt Biases, so wie
  geladen), Bytes des dichten Teils, Bytes des KV-Cache je Token.
- **Zeilen:** Prompt-Id, Phase (Prefill/Decode), Schicht, Token, Ids, Gewichte.
- **Backend:** zuerst klären und im Bericht festhalten, ob das Band auch auf CUDA mit Wahl auf
  dem Host aufzeichnet (`RouteOnDevice` aus). Wenn ja, damit aufnehmen (39 statt 16 Tokens/s
  bei Qwen3-30B-A3B), sonst CPU.
- **Modelle:** Qwen3-30B-A3B Q4_K_M und gpt-oss-20b.
- **Prompts:** die acht deutschen Aufgaben aus D8 (Liste in B4, „Vergleich D8“), je zwei
  Code-Agent-Verläufe mit Tool-Aufrufen, zwei lange Dokumente (32K). Mindestens 20
  Gespräche, 256 bis 1024 erzeugte Tokens je Antwort. **Offen:** Die Texte von D8 liegen nicht
  im Repo. Zuerst den Nutzer danach fragen; ohne Antwort neu schreiben. Ablage unter
  `tests/data/route-stats/` (keine Kundendaten, keine fremden Texte mit unklarer Lizenz).
- **Teilung:** Gespräche fest in zwei Hälften teilen (Liste im Repo), Hälfte A für Profile,
  Hälfte B für die Messung.

#### Schritt 2 — Auswerten

Ein zweites Programm (oder ein Modus desselben), das nur die JSONL-Dateien liest, kein Modell.
In Pascal, die Logik in einer eigenen Unit mit Tests in der Infer-Suite.

- **Einheit des Cache:** ein Experte einer Schicht (alle seine Matrizen zusammen). Ein Budget
  über alle Schichten gemeinsam. Plätze = (VRAM-Budget − dichter Teil − KV-Cache für den
  längsten Kontext − 1 GB Reserve) / Bytes eines Experten. Budgets: 8, 12, 16 und 24 GB.
- **Strategien:**
  1. festes Profil aus Hälfte A (die häufigsten Experten, kein Austausch);
  2. LFU mit Abklingen (Halbierung alle 65 536 Zugriffe);
  3. SLRU + LFU-Stichprobe nach inferrax: Probe- und Schutzsegment, Schutz ab dem zweiten
     Zugriff, Schutzsegment höchstens 75 % der Plätze, Opfer = der seltenste aus 16 Kandidaten
     vom Kopf der Liste, Zähler überleben die Verdrängung;
  4. Orakel (Belady) als Obergrenze.
  Für 2 bis 4 jeweils mit leerem Start und mit Start aus dem Profil. Die Experten der Schicht,
  die gerade rechnet, werden nie verdrängt. Ausgetauscht wird nur zwischen Tokens.
- **Kennzahlen**, getrennt nach Prefill und Decode, je Modell, Budget und Strategie:
  1. je Schicht der Anteil der Aufrufe, den die N häufigsten Experten decken;
  2. Trefferquote;
  3. je Token die Zahl verfehlter Experten und ihre Bytes (Median, 90. und 99. Perzentil);
  4. Anteil der (Token, Schicht)-Paare ohne Fehlgriff;
  5. Zahl der Schichten mit mindestens einem Fehlgriff je Token (Median, 90., 99. Perzentil).
- **Zwei Zeitmodelle:**
  - *a (CPU rechnet):* GPU-Zeit + Schichten mit Fehlgriff × Kosten eines Host-Umwegs +
    verfehlte Bytes / Durchsatz der CPU-Kernel. Anhaltswerte und ihre Herkunft: B33 Stufe 1.
  - *b (Nachladen):* GPU-Zeit + verfehlte Bytes / Durchsatz Host → VRAM; dazu eine zweite
    Spalte, in der die verfehlten Bytes zusätzlich von der SSD kommen. Durchsätze aus Schritt 3.
  Ausgabe je Zeile: Tokens/s im Median und im 99. Perzentil, daneben das Tempo mit vollem VRAM
  und das reine CPU-Tempo.
- **Gegenproben (Pflicht, als Tests):**
  - gleichverteilt zufällige Wahl → Trefferquote ≈ Plätze / Experten;
  - immer dieselben k Experten → 100 %, sobald k Plätze da sind;
  - ein einmaliger Durchlauf über alle Experten verdrängt in Strategie 3 keinen geschützten;
  - das Orakel ist auf jedem Band mindestens so gut wie jede andere Strategie;
  - absichtlich vertauschte Schicht-Zuordnung (Chunk-Länge um 1 falsch) muss auffallen:
    Summe der Zeilen ≠ Bandlänge.

#### Schritt 3 — Zwei Durchsätze messen (RTX-Rechner)

Kleines Messprogramm oder Modus von `route-stats`, nur vorhandene Schnittstellen der Backends:

- **Host → VRAM:** ein Puffer in der Größe eines Experten, 1000 Wiederholungen, auf CUDA und
  Vulkan; im Bericht angeben, ob der Host-Puffer gepinnt war. MB/s und Zeit je Experte.
- **SSD → RAM:** Positionslesen von Blöcken in Experten-Größe an zufälligen Stellen der
  Modelldatei, mit 1, 4 und 8 Threads, einmal mit warmem Seiten-Cache, einmal ohne
  (unter Windows ohne Puffer geöffnet; im Bericht angeben, wie „kalt“ hergestellt wurde).

#### Abnahme

- `scripts/run-fpc-infer-tests.sh` grün; Delphi 13 und Delphi 7 nach den Regeln im Kopf des
  Backlogs (Delphi 7 erst im letzten Lauf).
- Alle Gegenproben schlagen mit eingebautem Fehler fehl und sind ohne ihn grün.
- Die JSONL-Dateien der Läufe liegen nicht im Repo (zu groß), aber Befehl, Modell-Hash und
  Prompt-Liste, mit denen sie neu entstehen.
- Review nach der Regel des Backlogs (Claude-Finder + Codex), Befunde eingearbeitet.

#### Bericht (das Ergebnis des Auftrags)

Abschnitt in `docs/native-inference.md`, Verweis aus B33:

- Tabellen der Kennzahlen und beider Zeitmodelle für Hälfte B;
- die gemessenen Durchsätze aus Schritt 3;
- die Schwelle aus B33 („bei 12 GB mindestens die Hälfte des Tempos mit vollem VRAM und
  mindestens das Doppelte des reinen CPU-Tempos“) für Variante a und b ausgewertet;
- was die Messung **nicht** zeigt: Qwen4-35B-A3B fehlt (lädt noch nicht), die Zeitmodelle sind
  Rechnung und keine Messung, Variante b auf geteiltem Speicher (Mac) ist nicht erfasst;
- eine Empfehlung mit Begründung. Dann anhalten und auf die Entscheidung des Nutzers warten.

#### Bei Unklarheit

Widerspricht dieser Auftrag dem Code oder dem Backlog, gilt der Code; die Abweichung im
Bericht nennen. Fragen, die den Umfang ändern (anderes Modell, andere Budgets, neue Kernel),
an den Nutzer, nicht selbst entscheiden.

## B22 — Attention bei langem Kontext (aufgenommen 2026-11-19, Abschluss Inferenz Punkt 2)

Erledigt: 2a bis 2f - Attention in Kacheln auf der CPU (Decode und Prefill), vektorisiertes
Exp mit B21, Kernel für vier Queries, KV-Cache in Halbfloats, GPU-Decode-Attention
(`changelog/0.1.0.md`, Berichte „Long context 2a“ bis „2f“ in `native-inference.md` mit allen
Messungen). `KvF16` bleibt vorerst aus - die Vorgabe umzustellen ist eine Entscheidung des
Nutzers (Decode bei 8.000 / 32.000 Tokens Kontext auf dem i9: 35,0 / 13,1 Tokens/s mit
`KvF16`, 25,0 / 7,9 mit F32). Offen nur noch nach Messung:

- *GPU-Decode großer GQA-Gruppen (aus 2e):* gpt-oss und Qwen3-30B-A3B (Gruppe 8) behalten
  `attention`, ein `attndec` mit 8 Queries je Warp verlor 4-10 %; denkbar wären Warps je
  Kopfpaar über dieselben Zeilen. Decode-Attention für 2-8 Zeilen erst mit B24 (spekulatives
  Decoding).
- *Nur nach Messung:* die x4-Kernel auch im Decode (2a-Items: bis zu 4 Zeilen mal die Köpfe
  eines KV-Kopfs), die Wertekachel transponiert umpacken (Fable-Vorschlag zu 2f), Split-K auf der CPU (feste Grenzen, nicht nach Threadzahl), TLB-Last
  ab 8.000 Schlüsseln auf dem i9 (Leserate fällt auf rund 40 GB/s; große Seiten oder ein
  Cache-Layout je KV-Kopf), `fBusy`: ein zweiter gleichzeitiger Kontext rechnet die Attention
  seriell (für das Gateway relevant).

## B4 — Weitere Modelle: Phase D (Plan 2026-10-17)

Ziel: weitere Decoder-Familien so anbinden, dass jeder neue Baustein mehrere Modelle
freischaltet. Modelldaten aus den Modellkarten und `config.json` der Hersteller, vor jedem
Slice gegen die gepinnte Revision prüfen. Die Architektur bauen wir nach der Implementierung
in `transformers` (Apache 2.0) nach, nicht nach Hersteller-Code; das gilt auch für Kolibri,
dessen Lizenz Code und Architektur ausdrücklich ausnimmt.

Erledigt (siehe `changelog/0.1.0.md`): D1, D1b, D2, D3 (a-c, Decode), D4, D4b, D5 (gpt-oss-20b),
D6a-D6e2 (Gemma 4 auf CPU, CUDA und Vulkan, aus safetensors und GGUF), D7 (Gated DeltaNet,
Qwen3.5 und Qwen3.8).

### Kandidaten

| Modell | Lizenz | Aufbau | neue Bausteine | Stand |
|---|---|---|---|---|
| Kolibri-1 (Aleph Alpha) | Apache 2.0, nur Gewichte und Konfiguration | MoE 78B / 3,46B aktiv, 50 Layer, 4 Fenster (513) : 1 voll, NoPE in den vollen Layern, 384 Experten top-6 mit Sigmoid-Router + 1 geteilter | FP8 E4M3 in 128×128-Blöcken, safetensors in Teilen, Router mit Bias-Korrektur; GGUF nur von Dritten (Q4_K_M 47,5 GB) | zurückgestellt (D8, Vergleich 2026-11-16) |

**Reihenfolge (Nutzerentscheidung 2026-10-20):** D8 (Kolibri) erst nach einem Vergleich der
deutschen Antworten mit Gemma 4 und Qwen3.5 - fällt weg, wenn es dort nichts voraus hat.

**Vergleich D8 (2026-11-16, Nutzerentscheidung: zurückgestellt):** llama.cpp b12441 auf der
RTX 5090 (`--fit on`), acht deutsche Handwerks- und Büroaufgaben (Angebotstext,
Mängelverjährung BGB/VOB/B, Fliesenmenge, JSON aus einer Kunden-Mail, Tool-Aufruf,
Protokoll-Zusammenfassung, Beschwerde-Antwort, GAEB-Datenarten). Kolibri-1 Q4_K_M
(bartowski @ ffd6001f) etwa gleichauf mit Gemma 4 31B Q8_0, etwas vor Qwen3.8-27B Q4_K_M
(dort Verjährung falsch); GAEB kannte keins (Kolibri dachte bis zur Token-Grenze im Kreis,
die anderen erfanden Antworten). Tempo 77 Tokens/s (Experten teils im RAM), Qwen3.8-27B 69,5.
Kein Vorsprung, der FP8, 384 Experten und ein Modell über dem VRAM rechtfertigt; wieder
aufnehmen nur nach einem größeren Test mit echten Aufgaben.

**Testrechner:** RTX-Rechner (RTX 5090 mit 32 GB, 96 GB RAM; echte große Modelle), Mac M5 Pro
(48 GB RAM; seit 2026-11-17, vorher M2 Pro), Snapdragon X mit Adreno (nur Tiny- und kleine
Modelle).

Jeder Slice wie bisher: FPC zuerst, Gegenproben, Review (Claude-Finder + Codex), Upstream-
Revision gepinnt, Tiny-Modell aus `transformers` als Referenz, echtes Modell hinter
`LAI_REQUIRE_MODEL`.

**D8 — Kolibri-1** (Aufbau siehe Tabelle). FP8 E4M3 mit 128×128-Skalen (oder eine geprüfte
Umwandlung nach Q4_K/Q8_0 beim Laden; ein GGUF von Dritten, Q4_K_M 47,5 GB, nur nach Prüfung
gegen die Referenz), Sigmoid-Router mit Bias-Korrektur nur für die Auswahl, geteilter Experte,
safetensors in Teilen. Auf dem RTX-Rechner: Experten im RAM (CPU), Attention und dichte Teile
auf der GPU. Gate: Tiny-Kolibri mit Router-Bias und 513er-Fenster gegen `transformers`;
echtes Modell auf dem RTX-Rechner mit gemessenem Speicherbedarf.

**Gemma 4 E2B/E4B** (8a-8c erledigt, `changelog/0.1.0.md`), offen:

- *Vulkan, globale PLE-Projektion in Teilen:* sie muss heute in eine Bindung passen (als
  F32 aus BF16: E2B 52,5 MiB, E4B 105 MiB) - ein Gerät mit kleinerem `maxStorageBufferRange`
  lehnt ab. Aufteilen wie den Kopf erst, wenn ein solches Gerät E2B/E4B rechnen soll.
- `ggml-org/gemma-4-E2B-it-GGUF` liefert auch `mtp-*.gguf` (Köpfe für Multi-Token-
  Prediction) - ein Kandidat für B24.

**Gemma 4, kleinere Reste:** `suppress_tokens` des 12B (`generation_config.json`, im GGUF
`tokenizer.ggml.suppress_tokens`: `<image|>`, `<audio|>`) wendet der Client nicht an -
transformers verbietet sie bei `generate`.

**Nur bei Bedarf (aus erledigten Slices):**
- *D3c:* der Prefill von MoE ohne Host-Wissen (Gruppen über die Höchstzahl oder indirekter
  Dispatch) - nur wenn ein Prefill-Profil zeigt, dass die Wartepunkte zählen; Qwen3-30B-A3B
  heute 383 (CUDA) / 490 (Vulkan) Tokens/s.
- *D4b/D5d2:* der schmale Cache auf dem Gerät (die Geräte halten heute alle Zeilen; bei
  gpt-oss-20b mit der Hälfte der Layer im Fenster 128 spart er bei langem Kontext rund die
  Hälfte des KV-Speichers).
- *D4b:* SmolLM3 als Chat-Familie (Template mit `/think` und `/no_think`, Parser) und aus
  GGUF (llama.cpp legt die NoPE-Layer fest, das wäre gegen die Referenz zu prüfen).
- *D5b2:* ein fusionierter MXFP4-Kernel (Skalarprodukt ohne den Umweg über Q8_0-Blöcke), nur
  wenn eine Messung das Entpacken noch als Bremse zeigt.
- *D7b:* ein schnelleres `exp` für silu - nur mit Messung und Toleranz gegen die Referenz.

**Außerhalb von D:** Reranker (BGE-Reranker), Qwen3-Embedding, BGE-M3 Sparse-/ColBERT-Ausgabe,
Llama 3, Mistral: je ein eigener Eintrag, sobald gebraucht. Llama/Mistral brauchen vor allem
den llama-bpe- bzw. SentencePiece-Tokenizer. Bild- und Videoeingang (Qwen3.8, Gemma 4, Bolt)
ist nicht Teil von D.

---

## B12 — Telemetrie: Rest (aufgenommen 2026-10-17, Kern erledigt 2026-12-04)

Der Kern ist erledigt (`changelog/0.1.0.md`, 2026-12-04, Bericht in `native-inference.md`, „Point 6“):
`mormot.ai.telemetry` (CPU-Last, Linux-Takt und -Temperatur, NVML), `llm-bench` mit
`LAI_TELEMETRY=1` (Energie und Tokens je Joule je Phase), der Governor drosselt nach der
GPU-Temperatur. Offen:

1. **Governor nach Takt oder Leistung:** sinkender CPU-Takt bei voller Last (thermische
   Drosselung) oder eine GPU-Leistungsschwelle als Signal. Braucht erst einen echten Takt
   (siehe 3); die GPU-Leistung liest die Unit schon.
2. **Verwendung:** `TNativeLlmClient` (Werte je Lauf), verteilte Ausführung
   (`docs/distributed-execution.md`: ein Rechner meldet, ob er frei und kühl genug ist).
3. **CPU-Takt und -Temperatur unter Windows und macOS:** nicht umgesetzt. Windows:
   `CallNtPowerInformation(ProcessorInformation)` meldet als `CurrentMhz` durchgehend den
   Basistakt (3200 auf dem i9-14900K, auch unter Volllast); der Leistungsindikator
   `% Processor Performance` braucht Rechte, APERF/MPERF den Kernel; Temperatur und
   Leistung nicht ohne Sensortreiber.
4. **Linux auf echter Hardware:** cpufreq und hwmon sind nur gegen einen nachgebauten
   `/sys`-Baum getestet; die RTX-WSL hat beides nicht. Gegenmessung mit `sensors` und
   `cpupower` auf einem Linux-Rechner mit Sensoren.
5. **CPU-Last gegen die Windows-Leistungsindikatoren:** über SSH verweigert Windows sie
   (`Get-Counter` c0000bc8, `typeperf` ebenso, auch WMI). Bisher nur gegen eine bekannte
   Last geprüft (Mittel stimmt, Sekundenwerte schwanken um ±30 Punkte). Eine Gegenmessung
   in einer angemeldeten Sitzung steht aus. Rechner mit mehr als einer Prozessorgruppe
   (über 64 logische CPUs) melden keine CPU-Last („not decided“) - Messung und Umsetzung
   erst mit einem solchen Rechner.
6. **Weitere GPUs:** AMD (hwmon von `amdgpu`, Windows offen), Apple (keine öffentliche
   Schnittstelle).
7. **GPU-Leser im Governor, bekannte Grenzen** (Fable-Review 2026-12-04): liest der
   bisherige Leser nur Karte X und ein neuer nur Karte Y, bleibt eine Karte ungelesen
   (die Kühlpause endet dann nicht, die Karte wird aber erst mit einer Erneuerung wieder
   gelesen); eine bekannte Karte, die nicht mehr liest, gilt bis zu einer Aufzählung ohne
   sie als ungelesen und hält eine Kühlpause bis `MaxCoolWaitMs`; hat eine Karte in einem
   Leser nur eine UUID und im anderen nur eine PCI-Adresse, gelten sie als zwei Karten; allgemein setzt die Zuordnung voraus, dass ein Leser alle seine
   Karten gleich kennt (UUID und PCI-Adresse, oder nur die PCI-Adresse) - kennt er einige nur
   an der UUID und andere nur an der Adresse, kann eine Lesung der falschen bekannten Karte
   zugeordnet werden (der Riegel löst zu früh) oder eine bekannte Karte als ungelesen gelten
   (der Riegel hält bis `MaxCoolWaitMs` je Wartezeit); ob NVML das tut, ist nicht entschieden
   (nächster Schritt, falls nötig: je Probe nur eine Kennungsart, gemischte Proben gelten als
   unvollständig). Eine Karte ohne UUID und PCI-Adresse wird nicht verfolgt, ebenso eine,
   die seit dem Start nie eine Temperatur gab (hört sie heiß auf zu lesen, löst die kühle den
   Riegel wie bei einem Sensorverlust) - mit einer Ausnahme zur sicheren Seite: streicht eine
   vollständige Aufzählung einen Eintrag, mit dem der bisherige Leser einen Platz verknüpft
   hatte, und passt die Kennung, die dieser Leser dem Platz gibt, zu einer noch nicht
   verknüpften aufgezählten Karte (ohne UUID: dieselbe Adresse), wird diese Karte sofort ein
   Eintrag, auch wenn sie nie eine Temperatur gab (mit UUIDs ist eine Ersatzkarte eine andere
   Karte und wird es nicht). Wechseln sich Leser mit und ohne UUID ab (die UUID-Abfrage scheitert bei
   einem Leser für alle Karten, beim nächsten nicht), kann ein Leser ohne UUID eine Ersatzkarte
   im selben Platz nicht von der alten unterscheiden: eine heiße Lesung kann der falschen Karte
   gelten und der Riegel zu früh lösen, oder eine kühle Karte bleibt unverknüpft und der Riegel
   hält bis `MaxCoolWaitMs` je Wartezeit (Codex-Review Runde 44); alle Leser laden dieselbe
   Bibliothek, ob die Abfrage so wechselnd scheitert, ist nicht entschieden. Wechselt eine vorhandene Karte im Betrieb die
   PCI-Adresse (Aus- und Einbau im Betrieb) und kennen die Leser davor und danach die Karten
   verschieden (einer mit UUID, einer nur mit Adresse), kann ein Eintrag die Adresse einer
   anderen Karte behalten (Codex-Review Runde 41: neue Einträge übernehmen die UUID eines
   älteren Lesers nicht, eine unvollständige Aufzählung lässt die alte Adresse stehen); nicht
   entschieden, ob NVML eine Adresse im Betrieb wechseln lässt. Wird während einer Aufzählung
   eine Karte aus- und eine andere eingebaut, kann die Aufzählung vollständig wirken und eine
   vorhandene Karte fehlen (Codex-Review Runde 45; nächster Schritt, falls nötig: eine zweite
   Aufzählung bestätigt, bevor eine Karte gestrichen wird). Eine dauerhafte Lücke (keine Bibliothek, eine Karte ohne Handle) kostet alle
   30 s ein Öffnen und Aufzählen unter der Governor-Sperre - nächster Schritt: wachsende
   Wartezeit (30 s bis 10 min). Ob echtes NVML einem zweiten Init andere Handles gibt, ist
   nicht entschieden (kein Orakel); der Entwurf hängt davon nicht ab.
8. **CPU-Last einer Phase und die laufende Probe** (Codex-Review Runde 60, 2026-12-04):
   `llm-bench` nimmt das Ende der Phase vor `EndPhase`; läuft gerade eine periodische Probe
   des Recorders (CPU schon gelesen, eine GPU-Abfrage hängt), wartet `EndPhase` auf sie und
   liest die CPU erst danach - die Wartezeit (meist ruhig) zählt dann ins Mittel der
   CPU-Last der Phase. Energie und Tokens je Joule hängen nicht daran (die Zählerablesungen
   tragen ihre eigenen Zeitfenster). Aufgeschoben, weil das Mittel der CPU-Last nur Auskunft
   gibt und der Fall eine GPU-Abfrage von vielen Millisekunden braucht (gemessen: unter 1 ms
   unter Windows, 3 bis 18 ms unter WSL). Nächster Schritt: die schließende CPU-Ablesung
   außerhalb der Sensorsperre nehmen oder das betroffene Intervall auslassen und die Lücke
   nennen.
9. **Kalibrierung neben langsamen Sensoren** (Codex-Review Runde 62, 2026-12-04):
   `CalibrateEnergy` nimmt bei jedem Durchlauf eine ganze Probe (CPU, sysfs, alle Werte der
   Karten). Bräuchte eine Probe 250 ms, kämen in der Vorgabe von einer Sekunde keine fünf
   Zählerwechsel zusammen, und `llm-bench` nennte keine Tokens je Joule (mit Grund).
   Gemessen kostet eine Probe 1,4 ms (RTX, Windows) und 3 bis 18 ms (RTX-WSL), daher
   aufgeschoben. Nächster Schritt, falls nötig: in der Kalibrierung nur die Energiezähler der
   vorhandenen Handles abfragen.

---

## B16 — Feinschliff an Q5_0, Q4_0 und Q5_1 (Q5_0 erledigt 2026-10-19, Q5_1 2026-11-17)

Nur bei Bedarf:

- **Q5_K** (für Q5_K_M-Dateien, in denen llama.cpp Q5_1 als Ersatz schreibt): Q5_1 kann die
  Engine seit 2026-11-17, Q5_K nicht.
- **Q5_1-Prefill auf der CPU halb so schnell wie Q8_0** (gefunden 2026-11-17 bei 7c, M5 Pro:
  470 gegen 940 Tokens/s bei 512 Tokens): `AddMins` in `LinearTileWork` rechnet den m-Anteil
  je Token-Zeile, Ausgabe und Block skalar in double (Tabelle `INFER_HALF`, Minima im Abstand
  von 24 Bytes) - ein Zweiunddreißigstel der Multiplikationen, aber ohne SIMD. Nächster
  Schritt: im Float-Pfad die Minima je Kachel einmal als float auspacken und den m-Anteil als
  vektorisiertes Skalarprodukt mit `Sx` rechnen; Exact bleibt bei der Referenzreihenfolge.
  Nur bei Bedarf (offizielle Q5_1-Dateien sind selten).

---

## B23 — Merkposten: Inkling 2 Mini als Modellkandidat (aufgenommen 2026-11-23)

Kein Auftrag, nur geprüft und vorgemerkt (Recherche 2026-11-23, Quellen: Model Card
https://thinkingmachines.ai/model-card/inkling-2-mini/, HF `thinkingmachines/Inkling-2-Mini`
mit `config.json`, Transformers `inkling2_loop`).

- *Modell:* Thinking Machines, 2026-11-20, Apache 2.0 plus eine eigene Acceptable Use Policy
  (änderbar; verbietet u. a. automatisierte Entscheidungen über Kredit, Beschäftigung,
  Versicherung). MoE 26,4B gesamt / 3,4B aktiv, 128 Experten Top-8; Block 6-17 läuft dreimal
  (effektiv rund 5,4B je Token). Checkpoint rund 20 GB (NVFP4/MXFP8), Text und Bild. Tool-Use
  stark (MCP Atlas 82,7 %, gleichauf mit Qwen3.8-27B), Deutsch nicht belegt („Output quality
  can be lower outside English“), die Card warnt vor unzuverlässiger Agentik.
- *Neu für die Engine:* gelernter relativer Positions-Bias statt RoPE (in jedem
  Attention-Kernel, CPU/CUDA/Vulkan), Log-Skalierung und L2-Clip von Q/K; drei Durchläufe mit
  eigenem KV- und Conv-Cache je Durchlauf, Message-Gates; Attention über die Tiefe
  (Block-Residuals); dynamische Conv1d; Sinks je Token; Sigmoid-Router mit Bias; Loader für
  NVFP4/MXFP8. GGUF nur über llama.cpp-PRs (#32695), Namen noch beweglich. Grobe Schätzung
  3-6 Wochen nur Text.
- *Nächster Schritt, falls es aufgegriffen wird:* Deutsch und Tool-Calling per API oder mit
  einem llama.cpp-Build aus dem PR prüfen; erst bei gutem Ergebnis über eine Portierung
  entscheiden (Konzept mit Review wie bei Phase D).
- *Nachtrag 2027-01-02, Neutrino-2* (HF `FermionResearch/Neutrino-2`, Revision `d2660590`,
  2026-12-23): ein auf 4,80 GB komprimiertes Inkling 2 Mini, kein eigenes Modell. Nach Angabe des
  Herstellers hält es 98,8 % der Genauigkeit über neun Benchmarks und schafft über 100 Tokens/s
  auf einem MacBook Air M5 mit 16 GB (nicht nachgemessen). Damit wäre ein Modell dieser Klasse auf
  kleinen Kundengeräten denkbar. Dagegen spricht:
  - *Lizenz:* nicht Apache, sondern „Fermion Community License 1.1“. Kommerziell frei nur unter
    1 Mio. US-Dollar Jahresumsatz **und** unter 1 Mio. US-Dollar Finanzierung, mit Registrierung
    und sichtbarem Hinweis „Powered by Neutrino, Fermion Research“; darüber kostenpflichtig, 30
    Tage Erprobung frei. Die Bedingungen gehen auf jeden Empfänger über, auch für umgewandelte
    Dateien.
  - *Technik:* Gewichte im eigenen Format `.weights`, dazu GGUF-Dateien Dritter mit der
    Architektur `inkling2_loop`. Alles unter „Neu für die Engine“ gilt auch hier.

  Kein eigener Punkt. Wird Inkling 2 Mini aufgegriffen, zuerst das Original (Apache 2.0) tragen,
  Neutrino-2 danach nur mit geklärter Lizenz.

## B24 — Spekulatives Decoding (aufgenommen 2026-11-30)

Kein Auftrag für den Inferenz-Abschluss, Idee für danach (Nutzerentscheidung 2026-11-30, Anlass:
Tencents AngelSpec).

- *Prinzip:* Ein billiger Entwurf schlägt k Tokens vor, das Zielmodell prüft sie in einem
  Durchgang von k Zeilen und übernimmt den passenden Anfang. Der Decode wird so vom
  Speicherlesen je Token zum Prefill kleiner Blöcke - auf GPUs mit freier Rechenleistung der
  Hebel für Einzelnutzer-Decode.
- *Stand der Technik:* Tencent AngelSpec (arXiv 2607.25852, github.com/Tencent/AngelSpec):
  Trainings-Framework für Draft-Modelle, MTP-Köpfe und Block-Diffusion-Drafter (DFly, auf
  DFlash aufbauend); gemeldet 1,98-2,40-fach gegenüber autoregressivem Decoding auf Hy3-A21B
  (Server-Durchsatz unter vLLM bei 4-64 parallelen Anfragen, nicht Einzelstrom); Drafter-Gewichte
  u. a. für Qwen3-8B. Ein Name „DFly2" war nicht auffindbar.
- *Was die Engine schon hat:* Forward über mehrere Zeilen mit allen Logits (`aAllLogits`), das
  Kürzen des KV-Caches (`TDecoderContext.Truncate`; Fenster-Schichten nur, solange das Fenster
  die Zeilen noch hält), Greedy-Argmax.
- *Was fehlt:* zwei Modelle nebeneinander (klassisch: ein kleines derselben Familie mit gleichem
  Tokenizer und Vokabular - etwa Qwen3-0.6B als Entwurf für Qwen3-8B, nicht für Qwen3.8-27B, dessen
  Vokabular andere Ids hat (Codex); je Paar prüfen - keine neue Architektur), die
  Annahme-Regel (Greedy: gleiche Argmax; Sampling: Rejection Sampling mit den Verteilungen beider
  Modelle), Rücknahme auch für den rekurrenten Zustand der DeltaNet-Schichten (Qwen3.5/3.8:
  Zustand je angenommener Länge sichern), auf der GPU ein Graph für k Zeilen und eine
  Decode-Attention für 2-8 Zeilen (B22 2e deckt nur eine Zeile ab). Ein eigener Drafter wie DFly
  oder MTP-Köpfe wären neue Bausteine und erst der zweite Schritt. Für Qwen4-35B-A3B gibt es laut
  Unsloth-Notes beides fertig (MTP-Kopf und DFlash2-Drafter), siehe B26.
  Der MTP-Entwurf mit Prüfdurchgang ist als Stufe 2 in B33 eingeplant.
- *Nächster Schritt, falls es aufgegriffen wird:* erst messen, ob sich der klassische Weg lohnt -
  Annahmerate von Qwen3-0.6B gegen Qwen3-8B/27B auf typischen Gateway-Prompts (Deutsch,
  Tool-Calls) und Kosten eines Prüfdurchgangs von 4-8 Zeilen auf CUDA/Vulkan/CPU; dann Konzept
  mit Review. Bezug zum Gateway: spekulatives Decoding und Batching mehrerer Anfragen konkurrieren
  um dieselbe freie Rechenleistung.

## B26 — Merkposten: Qwen 4 und OCRia-nano-1 (aufgenommen 2026-12-04, Nachträge 2026-12-10 und 2026-12-11)

Kein Auftrag, nur vorgemerkt (Nutzerhinweis 2026-12-04). Die Angaben stammen aus einer
Ankündigung und Pressetexten, nicht aus `config.json` oder Lizenzdatei, und sind vor jeder
Entscheidung zu prüfen.

- *Qwen 4 (Alibaba):* angekündigt als MoE mit 35B gesamt / 3,8B aktiv, für lokale Agentik,
  laut Hersteller auf Augenhöhe mit Qwen3.8-Flash-Next (125B) bei Code, Tool-Use und
  Videoverständnis. Eine Websuche fand am 2026-12-04 kein Hugging-Face-Repo mit genau dieser
  Größe. Qwen3.8-Flash-Next galt als Vorschau der Qwen-4-Architektur und steht unter einer
  eigenen Community-Lizenz, Qwen3.5/3.6-35B-A3B dagegen unter Apache 2.0. Lizenz und Aufbau sind
  also offen. Ist es eine Weiterentwicklung von Qwen3.5/3.8 (Gated DeltaNet + MoE, D3/D7),
  reicht vielleicht wenig neuer Code.
- *Nachtrag 2026-12-10, Qwen4-35B-A3B (Nutzerhinweis, Text aus einem Social-Media-Beitrag,
  nichts davon geprüft):* Das erste offene Modell der Qwen-4-Familie soll am 2026-12-10
  erschienen sein. Angaben des Beitrags:
  - 35B Parameter gesamt, je Token rund 3B aktiv (die Ankündigung oben nannte 3,8B).
  - Davon rund 20B in einer Nachschlagetabelle („Engram-Tabelle“): rund 10 Millionen gelernte
    Wortpaare und -tripel, je Token werden nur wenige Zeilen gelesen, ohne Matrixrechnung. Die
    Tabelle muss deshalb nicht auf die GPU und kann von der SSD gelesen werden.
  - 4-Bit-Fassung von Unsloth: zusammen rund 22 GB, die Tabelle als eigene Datei mit rund
    11,5 GB; eine GPU oder ein Mac mit 24 GB soll reichen. 4 Bit 95,0 % gegen 95,3 % bei voller
    Genauigkeit (welche Messung, sagt der Beitrag nicht).
  - Tempo: RTX 5090 rund 175 tok/s, mit MTP (Multi-Token-Prediction) rund 224; M5 Max rund 91,
    mit MTP rund 118.
  - Qualität: auf dem Niveau von Qwen3.8-Flash-Next, besser als Qwen3.8-27B; Terminal Bench
    21,2 gegen 5,6 bei Qwen3.8-27B. Schwächer als größere Modelle bei FrontierCode und GPQA.
  - *Neu für die Engine, falls die Angaben stimmen:* die Tabelle als eigener Baustein (zweite
    Datei laden oder per mmap einblenden, N-Gramm-Schlüssel bilden, Zeilen nachschlagen und in
    den Forward einspeisen; auf CUDA/Vulkan bleibt sie auf dem Host) und MTP-Köpfe (Bezug: B24,
    dort als zweiter Schritt genannt). Unsere Zielrechner passen dazu: RTX 5090 und M5 Pro
    mit 48 GB.
- *Nachtrag 2026-12-11, Unsloth-Release-Notes v0.1.932-beta (6c8dd01) und v0.1.933-beta
  (339a5c8) (Nutzerhinweis, eingefügter Text, nicht gegen die Quelle geprüft):* Die Notes
  führen Qwen4-35B-A3B als lauffähiges Modell und nennen, was andere Engines dafür tun. Für
  uns als Vergleich und Ideenliste brauchbar:
  - *Dateien:* `UD-Q4_K_XL` ist ein geteiltes GGUF (mehrere Dateien); daneben gibt es
    EXL3-Quants für ExLlamaV3. Beim 4-Bit-Laden werden, wenn Platz ist, nur die gerouteten
    Experten quantisiert (Verlustabstand zu BF16 0,0065 statt 0,026).
  - *Zwei Drafter:* ein MTP-Kopf im Modell und ein eigener DFlash2-Drafter für
    Qwen4-35B-A3B (Block-Diffusion, vgl. DFlash/DFly in B24). MTP: 2 Tokens Entwurf als
    Vorgabe, 3 nur bis 8K Kontext (auf AMD-APUs 3); der Drafter überspringt seltene Tokens
    (rund 5 % schneller, genannt für Englisch und Code). DFlash2: braucht genau die Eingaben
    aus dem Training (danach 12-35 % schneller), auf dem Mac 5 statt 2 Tokens Entwurf, unter
    MLX werden Entwurfsbäume geprüft. Die Wahl MTP oder DFlash2 hängt dort davon ab, wie
    viel des Modells in den Hauptspeicher ausweicht; passt der Drafter knapp nicht, wird der
    Kontext gekürzt statt der Drafter abgeschaltet.
  - *Gemeldetes Tempo:* RTX 5090 und Karten ab 32 GB 400-450 tok/s statt 250 (neue
    fusionierte Decode-Kernel plus Entwurf); M3 Max unter MLX 96 tok/s ohne Entwurf, 129 mit
    MTP, 165 mit DFlash2. Das liegt deutlich über den Zahlen des Beitrags vom 2026-12-10.
  - *Sonstiges:* lange Prompts auf MoE-Modellen 1,4-2,7-fach schneller, wenn die GPU freien
    Speicher hat; f16-KV-Cache bleibt, wenn er bei 131K Kontext passt (bei uns: F16-KV in
    Vulkan und CUDA vorhanden).
  - *Folge für die Einschätzung:* Der Nutzen von Qwen 4 hängt stark am Entwurfs-Decoding.
    Ohne B24 (Prüfdurchgang über k Zeilen, Rücknahme des Zustands) bliebe die Engine beim
    Tempo ohne Entwurf; B24 und Qwen 4 gehören deshalb zusammen bewertet.
- *Geprüft gegen Hugging Face am 2026-12-11* (Model Card, `config.json` und Datei-API; die
  beiden Nachträge oben bleiben als Wortlaut der ungeprüften Quellen stehen, maßgeblich ist
  dieser Block):
  - *Repos:* `Qwen/Qwen4-35B-A3B`, Revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`, angelegt
    2026-12-03 (veröffentlicht 2026-12-04, nicht 2026-12-10), zuletzt geändert 2026-12-08; dazu `Qwen/Qwen4-35B-A3B-FP8`.
    Lizenz laut Tag und Card **Apache 2.0** (LICENSE-Datei vorhanden, Inhalt nicht gelesen).
    GGUF: `unsloth/Qwen4-35B-A3B-GGUF`, Revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`,
    GGUF-Architektur `qwen4exp`. Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache 2.0, 0,4B,
    5 kausale GQA-Schichten, für SGLang; gemessene Annahmelänge 4,35 bei T=1, 4,66 greedy).
  - *Parameter (Card):* „35B with 3B activated, plus 20B n-gram embedding and 2B MTP“; in BF16
    rund 56,8B Werte in 33 Dateien. Die 20B Tabelle kommt also **zu** den 35B hinzu, nicht aus
    ihnen. Card: „N-gram Embedding: 10,000,000 (bigrams/trigrams at layer 2)“. Den Namen
    „Engram“ nutzt nur Unsloth, die Card sagt „n-gram embedding“.
  - *Aufbau (`config.json`, `model_type` `qwen4_moe`):* 40 Schichten, hidden 2048, Muster
    10 × (3 × Gated DeltaNet + 1 × „Qwen Sparse Attention“), jeweils mit MoE (256 Experten,
    8 geroutet + 1 geteilt, Zwischengröße 512). Volle Attention: 16 Köpfe, 2 KV-Köpfe,
    head_dim 256, partielles M-RoPE (Faktor 0,25, `mrope_section` [11, 11, 10]), dazu ein
    Indexer (`indexer_budget` 2048, `indexer_compress_ratio` 4, 4 Köpfe zu 128). Linear
    Attention: 16 Key-/32 Value-Köpfe zu 128, Conv-Kernel 4. N-Gramm-Tabelle:
    `ngram_size` 3, `ngram_vocab_size_base` 10000000, `heads_per_ngram` 8,
    `split_ngram_parts` 128, `ple_layer_ids` [2], `ple_embed_dim` 2048,
    `ple_conv_kernel_size` 4. Weitere neue Schlüssel `hc_count` 4 und `hc_lowrank` 256
    (Gated Residual, siehe den Block zu Unsloth und README). MTP: eine Schicht volle Attention
    (`mtp_num_hidden_layers` 1, eigene `rope_theta` 1e7), MTP-Modul am 2026-12-07
    aktualisiert. Kontext 1 048 576, Vokabular 248 320, Bildeingang (Vision-Encoder, 27
    Schichten). Vieles davon ist gegenüber Qwen3.5/3.8 (D3/D7) neu: Sparse Attention mit
    Indexer, die N-Gramm-Tabelle, die `hc_*`-Schicht, M-RoPE und MTP. „Wenig neuer Code“ (oben)
    trifft also nicht zu.
  - *Unsloth-GGUF:* Jede Quantisierung besteht aus zwei Dateien, die zweite hält nur die
    Tabelle (`per_layer_token_embd.weight`, 128 × 160 003 584 = 20,5B Werte). `UD-Q4_K_XL`:
    24,72 GB + 11,52 GB (Tabelle in IQ4_NL) = **rund 36,2 GB, nicht 22 GB**. Tabelle in Q5_1
    15,4 GB, Q8_0 21,8 GB, BF16 41,0 GB. Die Unsloth-Card sagt, die Tabelle könne auf der SSD
    bleiben; in llama.cpp per `--ple` (PRs 33626 und 31185) und `-ot per_layer_token_embd=CPU`
    im RAM statt im VRAM. Ihre Rechnung: 3-Bit-GGUF mit 18 GB RAM. MTP und ein DFlash-Drafter
    liegen als eigene GGUFs unter `MTP/` (MTP Q4_K 1,6 GB, DFlash Q4_K_M 0,24 GB).
  - *Benchmarks:* Die Card zeigt die Zahlen nur als Bild. Im Eval-Block der Seite stehen
    Community-Läufe: Terminal Bench 4.1 **21,2** (bestätigt), GPQA Diamond 86,9. Die
    Vergleichstabelle steht als Text nur im Unsloth-Leitfaden (unten).
- *Geprüft gegen den Unsloth-Leitfaden und das Qwen-README am 2026-12-11*
  (https://unsloth.ai/docs/models/qwen4, Stand 2026-12-08; https://github.com/QwenLM/Qwen4,
  README). Der Qwen-Blog (qwen.ai/blog?id=qwen4-35b-a3b) wird per JavaScript geladen und war
  weder direkt noch über Umwege lesbar; nichts hier stammt aus ihm.
  - *Erscheinungsdatum:* laut README und Unsloth 2026-12-04 (das HF-Repo wurde am 2026-12-03
    angelegt).
  - *Architektur (README, beschrieben bei Qwen3.8-Flash-Next als Vorschau derselben
    Architektur):* Gated DeltaNet + „Qwen Sparse Attention“ (QSA); QSA wählt über einen
    komprimierten, leichten Indexer den wichtigen Kontext in Mikroblöcken aus. „Gated
    Residual“ verbreitert den Residualstrom auf 4 Zweige mit dynamischem Gate; das passt zu
    `hc_count` 4, `hc_lowrank` 256 entspricht laut Card dem „Bottleneck Rank“. Die
    N-Gramm-Tabelle schlägt über den lokalen Kontext nach und kann in den Host-Speicher
    ausgelagert und per asynchronem Prefetch mit der Rechnung überlappt werden. Hashing,
    Schlüsselbildung und Einspeisung im Einzelnen nennt keine gelesene Seite; dafür
    bleiben der technische Bericht (`tech_report.pdf` im Qwen4-Repo, nicht gelesen) und der
    Transformers-Code.
  - *Tempo (Unsloth, `UD-Q4_K_XL`, greedy, ohne Thinking, llama.cpp):* RTX 5090 174,9 tok/s
    (Code) ohne Entwurf, 224,0 mit MTP bei Tiefe 1; M5 Max (128 GB) 91,2, mit MTP 118,5.
    **Die Zahlen des Beitrags vom 2026-12-10 stimmen also.** Unsloth empfiehlt Tiefe 2
    (Annahmerate rund 0,89 bei Tiefe 1, 0,68 bei 2, 0,48-0,51 bei 3; Tiefe 3 und 4 langsamer);
    rund 1,3-fach mit MTP; offizielles MTP-Update vom 2026-12-08 „15-20 % schneller“. MLX
    4 Bit auf M5 Max ohne MTP rund 75 tok/s Decode. Die 400-450 tok/s und die M3-Max-Zahlen
    aus den Release-Notes stehen dort nicht.
  - *Genauigkeit:* „UD-Q4_K_XL scored 95.0% … compared with 95.3% for BF16“ (GSM8K, MATH-500,
    CRUXEval-O, MMLU-Pro; 300 Fragen × 4). **Bestätigt.** Mittlere KLD `UD-Q4_K_XL` 0,0375;
    Tabelle in Q8_0 senkt die KLD um rund 6 %, BF16 bringt darüber nichts mehr. Tool-Calling
    (BFCL v3 AST) 0,863 gegen 0,870 bei Q8; RULER bis 128K 1,000.
  - *Speicher:* Laut Unsloth reichen 21-25 GB (RAM + VRAM) für 4 Bit, die Tabelle bleibt dabei
    auf der SSD (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`), Empfehlung
    `UD-IQ4_XS` für 24-GB-GPU oder 24-GB-Mac; 3 Bit mit 18 GB. Die „rund 22 GB“ des Beitrags
    sind also der Bedarf ohne Tabelle, nicht die Download-Größe (`UD-Q4_K_XL` 36,2 GB).
    Zahlen zum Tempoverlust durch die SSD nennt die Seite nicht.
  - *Vergleich („Official Qwen4 benchmarks“, Qwen4 / Qwen3.8-Flash-Next / Qwen3.8-27B):*
    Terminal Bench 4.1 21,2 / 24,2 / 5,6; DeepSWE 61,8 / 58,7 / 42,2; FrontierCode-AA 16,1 /
    27,1 / 14,9; GPQA 86,9 / 91,7 / 89,2. **Bestätigt** sind damit die 5,6 und die Schwäche bei
    FrontierCode und GPQA. Aber „besser als Qwen3.8-27B“ gilt nicht überall: Bei GPQA liegt
    Qwen3.8-27B vorn. Gegen den Qwen-Blog nicht abgeglichen.
  - *Nicht gefunden:* „load_in_4bit quantisiert nur geroutete Experten“ mit Verlustabstand
    0,0065 gegen 0,026 (aus den Release-Notes, betrifft Training) und Angaben zu Deutsch.
    Unsloth misst die KLD auf Chinesisch, Japanisch, Französisch, Webtext und mehrsprachigem
    Chat.
- *Gelesen am 2026-12-11: technischer Bericht* `tech_report.pdf` aus github.com/QwenLM/Qwen4
  („On the Design of Qwen3.8-Next Architecture“, Qwen Team, datiert 2026-08-26). Er beschreibt
  Qwen3.8-Flash-Next (125B, 6B aktiv, 51B N-Gramm-Tabelle); laut README hat Qwen4 dieselbe
  Architektur. Zu Qwen4-35B-A3B selbst stehen darin keine Zahlen; die QSA-Ablationen liefen
  aber bei 35B-A3B. Für die Engine:
  - *Gated DeltaNet (§2.1.1):* „Following Qwen3-Next“: Short Conv, SiLU, L2-Norm auf q/k,
    Sigmoid-Ausgangsgate, zero-centered RMSNorm (auch in allen anderen RMSNorm-Schichten).
    Das entspricht dem, was D3/D7 schon rechnen; im Einzelnen am Code zu prüfen. Volle
    Attention mit RoPE.
  - *QSA (§2.1.2):* Der Indexer ist MQA mit 4 Query-Köpfen und einem gemeinsamen Key-Kopf zu
    je 128, partielles RoPE auf 64 der 128 Dimensionen. Keys werden in Blöcken zu r = 4
    gemittelt (AvgPool, dann RMSNorm, erst danach RoPE mit der Startposition des Blocks).
    Wertung: ReLU(q·k), über die Köpfe summiert, nur vollständige Blöcke (blockkausal). Je
    Query werden die besten K/r = 512 Blöcke gewählt (K = 2048 Tokens), dazu immer die Tokens
    des letzten, unvollständigen Blocks; die Kern-Attention rechnet nur über diese Tokens. Auch
    das MTP-Modul nutzt QSA und übernimmt die Top-k-Auswahl über die Entwurfsschritte.
    *Folgerung (eigene, nicht aus dem Bericht):* Bis 2048 Tokens Kontext werden alle Blöcke
    gewählt, QSA ist dort also dichte Attention. Eine erste Portierung käme bis zu dieser Länge
    ohne Indexer aus; ab 64K bringt QSA laut Bericht Tempo (bei 1M Prefill 7,6×, Decode 4,9×
    auf Kernel-Ebene).
  - *Gated Residual (§2.2):* 4 Residualzweige. Lesen: jeder Zweig bekommt eine eigene
    RMSNorm mit eigenem Gain, aus allen Zweigen zusammen wird über einen Low-Rank-Flaschenhals
    (Rang d/8 = 256, das ist `hc_lowrank`; SiLU dazwischen, Sigmoid-Gate) ein Gate je Zweig
    und Kanal berechnet; der Blockeingang ist der Mittelwert der gegateten Zweige. Schreiben:
    eine datenabhängige Skalargröße je Zweig (Sigmoid, skaliert), Ausgabe in alle Zweige. Je
    Schicht ein eigenes GR für Attention und MLP; GR ersetzt die Pre-Norm. Kein Mischoperator
    zwischen den Zweigen. Beim Decode zählt der Speicherverkehr des vierfachen Residuals; Qwen
    hält ihn in FP8 und fasst Lesen und Schreiben zu je einem Kernel zusammen. Die genauen
    Gleichungen (31)-(34) sind im extrahierten Text unvollständig; vor dem Bau gegen das PDF
    oder den Transformers-Code lesen.
  - *N-Gramm-Tabelle (§2.3):* eine einzige Schicht (Schicht 2, damit das Vorladen aus dem
    Host-Speicher mit Schicht 0/1 überlappt). Kurze N-Gramme, die am aktuellen Token enden,
    dienen als Schlüssel; die gefundenen Vektoren ergänzen die Darstellung des Tokens.
    Adressierung deterministisch, daher Auslagerung und asynchrones Vorladen. Hashing,
    Bedeutung von `heads_per_ngram` und `split_ngram_parts` sowie die Art der Verrechnung
    beschreibt der Bericht **nicht**; dafür bleiben Transformers-Code und llama.cpp-PRs.
  - *MTP:* mittlere angenommene Länge rund 4,07 bei vier Entwurfsschritten (Flash-Next).
  - *Sprachen:* gemessen mit MGSM, MMMLU und INCLUDE; Deutsch wird nicht eigens genannt.
    Benchmark-Tabellen nur für Basismodelle (Flash-Next gegen Qwen3.8-27B und 3.7-Plus);
    Terminal Bench und FrontierCode kommen nicht vor.
- *Offen nach der Prüfung vom 2026-12-11* (nicht geklärt, vor einer Entscheidung nachholen):
  1. *Qwen-Blog* (qwen.ai/blog?id=qwen4-35b-a3b) nicht gelesen: Die Seite lädt ihren Text per
     JavaScript, direkt und über r.jina.ai kam nur die Hülle. Mit einem echten Browser lesen.
     Ebenso nicht gelesen: der Blog zu Qwen3.8-Flash-Next (qwen.ai/blog?id=qwen3.8-flash-next)
     und die verlinkten Unsloth-Seiten (unsloth.ai/docs/models/mtp, Engram-Leitfaden).
  2. *Lizenzen:* Den Inhalt der LICENSE-Datei im Qwen-Repo (Revision oben) nicht gelesen, nur
     Tag und Card („Apache 2.0“). Ebenso nicht gelesen: die Lizenz von
     `RadixArk/Qwen4-35B-A3B-Dflash2` (nur Tag) sowie `MTP/DFLASH_LICENSE` und
     `MTP/DFLASH_NOTICE` im Unsloth-Repo.
  3. *N-Gramm-Tabelle:* Hashing und Schlüsselbildung aus Bi- und Trigrammen; Bedeutung von
     `heads_per_ngram` (8), `split_ngram_parts` (128),
     `make_ngram_vocab_size_divisible_by` (512), `ple_embed_dim` (2048) und
     `ple_conv_kernel_size` (4); wie die gefundenen Vektoren verrechnet werden (Summe,
     Projektion, Faltung) und wo genau sie in Schicht 2 eingehen. Die Tabellenform im GGUF
     (128 × 160 003 584) passt noch nicht erkennbar zu 10 Mio. Einträgen.
  4. *Gated Residual:* Die Gleichungen (31)-(34) des Berichts sind im extrahierten Text
     unvollständig (Aktivierungen, Faktor 2 und 1/n_r beim Schreiben). Aus dem PDF selbst oder
     dem Transformers-Code lesen.
  5. *MTP von Qwen4:* Aufbau des 2B-Moduls (`mtp.hybrid` true, eine Schicht volle Attention,
     `mtp_use_dedicated_embeddings` false), was „trained with multi-steps“ genau heißt und was
     das Update vom 2026-12-07 geändert hat.
  6. *Bildeingang:* Vision-Encoder (27 Schichten) und M-RoPE (`mrope_section` [11, 11, 10],
     interleaved) nicht untersucht; für reinen Text vielleicht verzichtbar, auch das
     ungeklärt.
  7. *Tabelle auf der SSD:* Wie viel Tempo das Lesen von der SSD kostet, nennt keine Quelle.
     Widerspruch offen: Laut Engram-README hält `-ot per_layer_token_embd=CPU` die Tabelle im
     RAM, laut Unsloth-Leitfaden liest sie zusammen mit `--load-mode mmap --lazy-mode on` bei
     Bedarf von der SSD.
  8. *Angaben ohne Beleg:* aus den Unsloth-Release-Notes 400-450 tok/s auf RTX 5090,
     M3 Max 96/129/165 tok/s sowie „load_in_4bit quantisiert nur geroutete Experten“ mit
     Verlustabstand 0,0065 gegen 0,026. Stehen weder auf Hugging Face noch im Leitfaden.
  9. *Benchmarks:* Die Unsloth-Tabelle heißt „Official Qwen4 benchmarks“, ist aber nicht
     gegen den Qwen-Blog oder das Bild `score.png` der Card abgeglichen.
  10. *Deutsch und Tool-Calling:* Keine Quelle nennt Deutsch. Eigener Test gegen Qwen3.8-27B
      steht aus; Unsloth nennt nur BFCL v3 (0,863 bei `UD-Q4_K_XL`).
  11. *Gated DeltaNet:* Gleichheit mit unserer D3/D7-Schicht ist nur aus dem Bericht
      („Following Qwen3-Next“) geschlossen, nicht am Code geprüft.
- *Plan:* Die N-Gramm-Tabelle ist als Stufe 3, der MTP-Entwurf als Stufe 2 in B33
  eingeplant (2026-12-16).
- *OCRia-nano-1 (LlamaIndex):* kein Sprachmodell, sondern eine Pipeline aus mehreren kleinen
  Modellen (Text, Tabellenstruktur, Layout; zusammen rund 8M Parameter, von OCRia-1 mit 4B
  destilliert) für Dokumente auf der CPU. Gewichte unter einer geänderten Open-RAIL-M-Lizenz,
  laut Pressetexten mit Pflicht zur kommerziellen Lizenz ab einer Umsatzgrenze. Bezug zu
  Landrix: Belege und Scans (E-Rechnung, Lieferscheine). Für die Engine wären das neue
  Bausteine (Bildeingang, Erkenner, Layout), also ein eigenes Thema außerhalb von Phase D.
- *Nächster Schritt, falls es aufgegriffen wird:* für Qwen 4 die LICENSE-Datei der oben
  genannten Revision lesen, die genauen Rechenwege von N-Gramm-Tabelle (Hashing, Verrechnung),
  Gated Residual (Gleichungen 31-34) und MTP aus dem Transformers-Code (`qwen4_moe`) und den
  llama.cpp-PRs klären (QSA ist durch den technischen Bericht beschrieben),
  Deutsch und Tool-Calling gegen Qwen3.8-27B testen (etwa mit llama.cpp und dem Unsloth-GGUF)
  und erst dann den Aufwand schätzen. Für OCRia-nano-1 erst die Lizenzdatei lesen, dann an echten Belegen messen, ob es
  den Bedarf deckt. Danach entscheiden, ob nativ oder als externer Dienst.

## B27 — Gebundene JSON-Antworten, Fassung 2 (aufgenommen 2026-12-05, aus Punkt 10)

Punkt 10 bindet die Antwort des nativen Clients an `json_object` oder ein `json_schema`
(Bericht „Point 10“ in `native-inference.md`, `changelog/0.1.0.md`). Bewusst offen gelassen:

- *Tempo der Maske:* Eine volle Maske lässt jedes Token des Vokabulars durch den Matcher laufen
  (Mark, Bytes, Rollback). Gemessen mit `demos/infer/json-bench` an Qwen3-0.6B (151.936 Ids):
  an Struktur-Stellen rund 20 ms je Maske auf dem Snapdragon X, rund 55 ms auf dem i9 (FPC
  3.2.2, Win64); im freien String greift die Abkürzung für string-sichere Tokens. Greedy maskiert
  nur, wenn die Argmax nicht passt (4 von 41 Schritten bei der Marie-Curie-Frage), Sampling in
  jedem Schritt. Hebel: ein Präfixbaum über die Token-Bytes (gemeinsame Anfänge einmal durch den
  Matcher) oder ein Cache der Maske je Matcher-Zustand an Struktur-Stellen. Erst angehen, wenn
  die Maske im Gateway messbar zählt (auf der GPU +3 bis +36 % je Token).
- *Tools und `ResponseFormat` zusammen:* heute abgelehnt. Bräuchte die Argumente eines
  Tool-Aufrufs nach dem Tool-Schema gebunden und die Rückfallpfade der Tool-Blöcke im strikten
  Modus.
- *Weitere Schlüsselwörter:* `minLength`/`maxLength`, `minimum`/`maximum`,
  `minItems`/`maxItems`, ein Teil von `pattern`, `oneOf` - heute vor dem ersten Token
  abgelehnt, nie übergangen.
- *Schema-Text auf dem HTTP-Weg (Codex-Review Runde 3):* `OpenAIJsonSchemaFormat` und der native
  Client nehmen den Schema-Text, wie er geschrieben ist; `OpenAIChatRequestJson` liest
  `ResponseFormat` und die Tool-Schemas für den Request aber ein und schreibt sie neu, eine Zahl
  wie `1.00000000000000001` ist als double `1`. Ob der neu geschriebene Text in jedem Fall
  dasselbe meint (Zahlen, Text, den der Parser nicht liest), ist nicht geprüft; älterer Code,
  nicht Teil von Punkt 10 (Claude-Finder und Codex, Runde 4). Falls nötig: den mit
  `LlmJsonIsOneValue` geprüften Rohtext in den Request-Body einsetzen statt ihn neu zu
  schreiben, mit Test auf die Schreibweise im Body.
- *Große Zahlen in Annotationen (Codex-Review Runde 4):* Das Schema wird nach der strikten
  Syntaxprüfung als Dokument mit doubles gelesen; eine Zahl außerhalb des double-Bereichs, etwa
  `"default":1e999`, lässt diese Lesung scheitern, und das Schema wird abgelehnt, obwohl der
  Compiler `default` übergehen würde. Abgelehnt, nie falsch gebunden. Hebel: Annotationen als
  Rohtext überspringen, bevor Zahlen gelesen werden.
- *Reihenfolge der Properties:* erzeugt wird in Schema-Reihenfolge; ein Modell, das die Felder
  anders ordnen will, wird umgelenkt (gültig, aber eine Einschränkung der Ausgabe).
- *Nächster Schritt, falls es aufgegriffen wird:* `json-bench` mit einem längeren Schema und
  dem Gateway-Prompt messen; dann Konzept mit Review für den Präfixbaum.

## B28 — NaN und Unendlich auf den Worker-Threads (aufgenommen 2026-12-05, aus Punkt 11)

Beim Plattformlauf von Punkt 11 lieferte `TInferCpuFastBackend.GeluTanhGlu` mit einem NaN- oder
-Inf-Gate auf den Worker-Threads unter Linux aarch64 (FPC 3.2.4) eine `EInvalidOp` und auf dem
Mac eine Zugriffsverletzung statt NaN, unter Windows NaN; eine Probe zeigte dasselbe mit dem Kern
vor Punkt 11 (Claude-Finder Runde 8). Ein NaN in den Aktivierungen heißt ohnehin, dass das Modell
kaputt ist; die Antwort ist dann eine Ausnahme oder NaN, je nach Plattform. Der Test prüft die
NaN-Weitergabe deshalb am Kern selbst mit maskierten FPU-Ausnahmen (`test.infer.fast`,
`GeluGluAndMaskedSoftmax`). Unter Linux x86_64 (FPC 3.2.2) löste derselbe Test auch auf dem
aufrufenden Thread aus, solange er nur die SSE-Maske setzte (`SetFpuFlags`): ein NaN nimmt im
GELU-Kern und im maskierten Softmax der Referenz den Weg über das `Exp` der RTL, und das rechnet
dort auf der x87-Einheit, deren Steuerwort ($1372) ungültige Operationen nicht maskiert (Sonde
auf der RTX-WSL). Der Test maskiert deshalb beide Einheiten (`Math.SetExceptionMask`). Nächster
Schritt, falls einheitliches Verhalten gebraucht wird: die FPU-Maske der Worker und des
aufrufenden Threads festlegen (beide Einheiten) oder vor dem Rechnen auf nicht endliche Werte
prüfen und einen klaren Fehler melden.

## B34 — Zusätzliche Referenzen für Tempo und Güte (aufgenommen 2026-12-22)

Bisher messen wir gegen lembed (Embeddings), `transformers` (Token und Logits, `tools/infer-ref`),
ggml (Quantisierung) und llama.cpp auf der GPU (`llama-bench`, B31). Fast alles davon gehört zur
ggml-Familie: Ist sie an einer Stelle langsam, fällt es nicht auf. lembed fliegt zudem raus
(„Nicht mehr verfolgen“). Dieser Eintrag ergänzt
Referenzen, die davon unabhängig sind. Alle nur als Messlatte: kein Code übernehmen, Lizenz nur
prüfen, falls doch eine Vorlage daraus wird (Tabelle „Vorlagen und Lizenzen“ in
`native-inference.md`).

Schon vorhanden, deshalb nicht Teil dieses Eintrags: llama.cpp auf der GPU (B31), Recall des
1-Bit-Index gegen den exakten Scan (`native-embeddings.md`), GFLOPS und Bandbreite der GPU-Kernel
(`native-inference.md`), das Gütegate von BGE-M3 gegen
`transformers` (FP32) und die Token-IDs gegen SentencePiece. Die
Schwellen unten sind Vorschläge, keine Entscheidung.

### Stufe 1 — CPU: llama.cpp und die Grenze des Rechners (Rest)

Gemessen am 2026-12-31 auf dem i9 (Windows) und dem Snapdragon X: Bericht in
[`native-inference.md`](native-inference.md), „The CPU backend against llama.cpp, memory bandwidth
and sgemm“. Bandbreite und `sgemm` misst `demos/infer/cpu-bench` (eigenes Programm statt eines
Modus von `llm-bench`). Was unter den Schwellen liegt, steht in B35. Offen:

- M5 Pro mit allen drei Modellen (war aus), `cpu-bench` dort gegen Accelerate; i9 unter WSL
  (`ai-agent` hat dort keine Distribution, nach dem Umzug auf die RTX möglich).
- Decode auf dem Snapdragon: Der Laptop taktet unter Last herunter, die Werte streuen von 38 bis
  61 Tokens/s. Mit kurzen Läufen und Pausen dazwischen wiederholen.

### Stufe 2 — BGE-M3 ohne lembed

Ablauf (Nutzerentscheidung 2027-01-02). Schritt 1 ist erledigt: Die Tests vergleichen BGE-M3 nur noch
mit den FP32-Vektoren aus `transformers` und mit SentencePiece (Zahlen in `native-inference.md`,
Phase 1b). Schritt 2 ist auf dem i9 unter Windows erledigt (Bericht „BGE-M3 on the CPU against other
engines“): Der Vorsprung gegen lembed (2,1-2,2x) ist einer gegen lembed, der `llama-server` b13895 ist mit
derselben Datei 7 % schneller als wir, ONNX Runtime mit INT8 2,6-mal so schnell; was daraus folgt,
steht in B35, Punkt 4. Offen:

- *Schritt 2, Rest:* dieselbe Messung auf dem Snapdragon X und dem M5 Pro
  (`tools/infer-ref/bench_embed.py`), zusammen mit B35 Punkt 2.
- *Schritt 3, ausbauen:* `vec0` und `lembed` samt dem lembed-Lauf in `embed-bench`, dann auch
  `tests/data/infer-ref/lembed-tokens/` (liest kein Test mehr) samt Ziel im
  Generator. `tests/data/embed-de/reference/` (Vektoren von lembed) lesen noch
  `vector-bench` und der Test des nativen Stores. Mehrere Generatoren in `tools/infer-ref` laden die
  ggml-Bibliotheken des lembed-Pakets; vor dem Löschen von `vendor/sqlite-ext` brauchen sie ein anderes.
  Der Ausbau ist für Anwender inkompatibel: beide Units (`mormot.ai.vectorstore.sqlitevec`,
  `mormot.ai.embed.lembed`) in einem Release als veraltet kennzeichnen, im folgenden entfernen. Vorher
  im Monorepo nachsehen, ob dort lembed als Rückfall eingestellt ist oder `vec0`-Tabellen in
  Datenbanken liegen.
- *Bei Bedarf, zweite Gegenprobe:* FlagEmbedding (BAAI, FP32) in `tools/infer-ref` auf demselben Korpus;
  beim Umsetzen prüfen, welche Teile es mit dem Weg über `transformers` gemeinsam hat. Soll später auch
  die Referenz für Sparse- und ColBERT-Ausgabe liefern, sofern es beide ausgibt.

### Stufe 3 — Eigene KLD für quantisierte Decoder

- Logits von Q8_0 und Q4_K_M gegen unsere FP32-Logits: mittlere KLD und Anteil gleicher
  Top-1-Token über ein festes Textkorpus (deutsch und englisch).
- Gegenprobe mit der KLD-Messung von llama.cpp auf derselben GGUF-Datei (genauen Aufruf und die
  nötigen Basis-Logits beim Umsetzen per Lauf klären). Weicht unsere KLD deutlich ab, zuerst
  Basis-Logits, Tokenfolge und Messverfahren abgleichen, danach Dequant und Kernel untersuchen.
- Bisher stehen im Backlog nur die Zahlen von Unsloth (B26), keine eigene Messung; die
  Kosinus-Werte der Logits in `native-inference.md` ersetzen sie nicht.

### Stufe 4 — nur bei Bedarf

- MLX auf dem Mac (M5 Pro) mit Qwen3-0.6B und einem großen Modell. Entscheidet den Merkposten
  „Metal-Backend (aus B8)“ unter „Weitere Punkte nur bei Bedarf“ mit einer Zahl statt einer
  Vermutung (dessen Messung stammt noch vom M2 Pro).
- vLLM auf der RTX 5090 als Obergrenze für parallele Anfragen, erst mit der verteilten Ausführung
  (`distributed-execution.md`).

Nicht aufnehmen: Ollama und LM Studio (vermutlich kaum mehr Erkenntnis als llama.cpp direkt),
TensorRT-LLM (Aufwand zu hoch für eine Messlatte), FAISS (Recall läuft schon gegen den exakten
Scan).

## B35 — CPU: Rückstände aus der Messung gegen llama.cpp (aufgenommen 2026-12-31, aus B34 Stufe 1)

Zahlen in `native-inference.md` (Bericht wie in B34 Stufe 1). Ursachen sind nicht gemessen, die
Vermutungen unten vor jeder Änderung prüfen. Reihenfolge nach Abstand und Nutzen:

1. **Q4_K und Q6_K, Rest:** Seit 2027-01-02 haben AVX2 und ARM eigene Kernel für die
   Q8_K-Quantisierung und für mehrere Zeilen zugleich, und der Decode verteilt seine Arbeit in
   größeren Paketen (Zahlen in `native-inference.md`). Verglichen wird ab jetzt mit llama.cpp
   b13895. Auf dem i9 liegt Qwen3-30B-A3B im Prefill bei 1,28 und im Decode bei 1,00, das dichte
   Qwen3-0.6B bei 0,81-0,87 und 0,92-1,12 (1 bis 22 Threads). Auf dem M5 Pro liegt Qwen3-0.6B im Decode bei
   0,99-1,01 (4 und 6 Threads) und 0,84-0,90 (ab 8), im Prefill bei 1,00-1,04 (noch gegen b12977);
   der Snapdragon X ist mit der neuen Aufteilung nicht gemessen. Offen:
   - **Prefill dichter Modelle auf AVX2:** nach Gruppenkerneln, RMSNorm und Attention (2027-01-02)
     bei 1.527 Tokens/s (16 Threads, b13895 1.777). Mit einem Thread kostet `Linear` rund 82 %, die
     Attention noch 14 %; kleinere Kacheln und ausgerichtete Puffer brachten in der Attention
     nichts. Weiter nur mit einer neuen Idee für `Linear`. Ohne AVX-VNNI hat Q6_K nur den älteren
     Kernel `InferKDotX4`.
   - **RMSNorm und Softmax auf ARM:** Die Schleifen, die auf AVX2 jetzt Kernel haben
     (`InferRowSquares4`, `InferScaleRow`, `InferScaleMaxF32`, `InferScaleF32`, `InferAddF32`),
     rechnen dort noch in Pascal; der Anteil am Prefill ist auf ARM nicht gemessen. Erster Schritt:
     auf M5 Pro und Snapdragon X messen, zusammen mit Punkt 2.
   - **Decode mit vielen Threads auf ARM:** ab 8 Threads fehlen auf dem M5 Pro 10-16 %. Ideen aus
     der Befragung von Fable und Codex, nicht gemessen: die Attention feiner aufteilen (bei Tiefe
     512 nur 4-5 Pakete), Zähler des Thread-Pools auf eigene Cachelines. Ein Paket je Thread wäre
     auf dem Mac 3-4 % schneller (18 Threads 21 %), auf dem i9 aber bis zu 18 % langsamer; eine
     Wahl nach Kernarten lohnt erst, wenn jemand mit 18 Threads rechnet.
   - **Dichter Decode auf dem i9 mit 1 und 22 Threads (0,92 und 0,93):** nur bei Bedarf; die Skalierung in
     `double` im Einzeilen-Kernel selbst statt danach in `DotK`.
2. **Q8_0-Prefill auf ARM:** 0,50 auf dem Snapdragon. Unser Kernel nutzt nur SDOT, nicht die
   Matrix-Befehle von ARM (I8MM); M5 Pro und Snapdragon X haben sie beide (`HasArmI8mm`). Auf dem M5
   schafft SMMLA aber nur halb so viele Befehle je Takt wie SDOT, der Gewinn bei Q4_K kam dort aus
   seltenerem Laden und Entpacken. Erster Schritt: Takte je Block des heutigen Kernels auf beiden
   Geräten messen, dann ein 4x4-Versuchskernel. Hilft auch dem Parakeet-Encoder, falls er Q8_0
   bekommt (B30).
3. **Q8_0-Decode auf dem i9 (Qwen3-0.6B):** 0,79-0,85, mit `KvF16` 0,84-0,89. Billigster Schritt ist
   die Vorgabe von `KvF16` (B22, Entscheidung des Nutzers); beim Prefill und den großen Modellen
   kostete sie hier nichts, was über die Streuung hinausgeht.
4. **Q8_0 für mehrere Zeilen auf dem i9 (BGE-M3, 2027-01-02):** mit einem Thread 0,69 gegen den
   `llama-server` b13895 auf derselben Datei, mit allen Threads 0,93; `Linear`
   kostet dabei 81 %. Anders als Q4_K und Q6_K hat Q8_0 auf AVX2 noch keinen Kernel mit AVX-VNNI und
   keine gruppierten Blöcke, nur den Kernel für vier Ausgänge und zwei Zeilen (`InferQ8DotF32x4x2`).
   Nächster Schritt: Takte je Block messen, Fable und Codex fragen, dann der Umbau nach dem Vorbild von Q4_K; er hilft auch dem Q8_0-Prefill der Decoder. Danach die GELU (erf, 7 %).
   *Davon getrennt, Entscheidung des Nutzers:* ONNX Runtime mit INT8 ist 2,6-mal so schnell wie wir (ein
   Thread 5-mal), bei Kosinus 0,968 statt 0,9985 und fast gleichem nDCG@10 (0,8911, FP32 0,8939). Ein
   eigenes, gröberes INT8-Format wäre ein neues Gewichtsformat mit eigenem Gütegate. Vorher
   messen, woher das Tempo kommt.
5. **Float-Kern gegen `sgemm`:** 0,54-0,65 auf dem i9 (kleinste Form 0,99), 0,32-0,37 auf dem
   Snapdragon. `Linear` mit F32 rechnet Zeile für Zeile über `InferDotsF32` (bei durch 16 teilbarer
   Eingangsbreite, sonst die skalare Schleife), ohne Blockung über mehrere Zeilen. Zählt nur, wo F32 läuft (Parakeet- und Qwen3-ASR-Encoder, BGE-M3 F32).

## Weitere Punkte nur bei Bedarf

- **GELU (erf) von BGE-M3 (aus Punkt 11):** Das Fast-Backend rechnet die erf-GELU des
  Encoders weiter skalar; bei 40 Texten auf der RTX-WSL 392 ms von 2,68 s. Vektorisieren nur bei
  Bedarf, mit denselben Toleranztests wie GELU-tanh.
- **Metal-Backend (aus B8):** Unter MoltenVK ist die GPU des M2 Pro bei 200 Tokens im Prefill
  und Decode schneller als die CPU, die Kernel waren der Engpass, nicht MoltenVK. Ein natives
  Metal-Backend nur, wenn MoltenVK selbst bremst (Roadmap „Apple-GPU" in
  `native-inference.md`).
- **Adreno-Tempo (aus B11):** Qwen3-0.6B Q8_0 bei 200 Tokens auf dem Snapdragon X: Adreno
  Prefill 368 und Decode 30 Tokens/s, die CPU (8 Threads, NEON-Dotprod) 639 und 68. Die
  Shader sind nicht auf die Adreno abgestimmt (`matvec8` dort aus); kein Auftrag.
- **gpt-oss als Stapel (aus dem Review von B18, Codex Runde 2):** Der Loader von gpt-oss
  vergleicht die verstandenen Tensoren mit allen Tensoren der Datei, nicht mit denen unter dem
  Präfix wie Qwen3 und Gemma 4. Als Stapel eines größeren Checkpoints (`CreateStack`) lädt
  gpt-oss deshalb nicht, schon mit einem Kopf. Erst angehen, wenn ein Checkpoint gpt-oss als
  Stapel enthält.
- **Decode-Feinschliff aus B20 (abgeschlossen 2026-11-17, Messungen in `native-inference.md`):**
  - *Kleine Ops auf Vulkan:* `addnorm` mit Subgroup-Summe 6,3 statt 7,2 µs je Aufruf, Ende zu
    Ende im Rauschen; der Rest ist Startaufwand je Dispatch. Weniger Dispatches (Fusion von
    `addnorm` in die folgende Matrix) nur, wenn ein Gerät mit teurerem Start es verlangt.
  - *Q4_K eine Feature je Warp:* CUDA +0,7 % (Qwen3.8-27B), Vulkan schlechter - unter der
    Schwelle von 1 %, nicht übernommen.
  - *Q8_0 bei rund 85 % der Bandbreite*, *Reduktionen über 128* (`qkrope`, `gatednorm`,
    `gatherrows`/`scatteradd`): nur, wenn ein Profil sie zeigt.
  - *Andere Vulkan-Geräte* (AMD, Intel, Adreno behalten `linear8`): erst mit einem Gerät zum
    Messen.
  - *CUDA-Zeit je Kernel:* verworfen (Events im Graphen kosten rund 5 µs je Knoten, siehe B20
    Teil 4); für Einzelzeiten Nsight Systems.
- **Q4_0 auf der CPU, fusioniert (aus B2):** ein Q4_0×Q8_0-Kernel wie ggml
  (`ggml_vec_dot_q4_0_q8_0`, MIT; NEON: Nibbles maskieren, −8, SDOT; AVX2: `maddubs` mit
  Vorzeichentrick), ARM-Repacking (block_q4_0 verschränkt) oder ein AVX2-`InferQ4Unpack`
  (höchstens etwa 1 ms je Token) - nur, wenn größere Modelle es verlangen.
- **Status einer Proxy-Ablehnung (aus Gateway-Schnitt 5c, 2026-12-27):** Verweigert der Proxy
  den Tunnel, steht der HTTP-Status nicht im Fehler von mORMot (`OracleRefusals` in
  `tests/test.llm.proxy.pas`); 407 (Anmeldung fehlt) und 502 sehen für den Aufrufer gleich aus.
  Abhilfe wäre ein kleiner Beitrag zu mORMot, der die Statuszeile in die Meldung nimmt. Erst
  angehen, wenn Anwender die beiden Fälle auseinanderhalten müssen. Ebenso offen: Anmeldung am
  Proxy mit dem Windows-Konto (NTLM, Kerberos), heute geht nur Basic.
- **Abbruch im Kopf der CONNECT-Antwort (Review der Proxy-Ergänzung, 2026-12-27):** Endet die
  Verbindung nach der Statuszeile 200, aber vor der Leerzeile (Abbruch oder Proxy weg), hält
  mORMot den Tunnel für offen (`OracleTimeouts` in `tests/test.llm.proxy.pas`) und beginnt nach
  dem Quelltext noch den TLS-Handshake, schickt also das ClientHello auf eine beendete
  Verbindung. `TLlmCall` meldet trotzdem den richtigen Fehler, gesendet ist nichts vom Aufruf.
  Unter Windows schließt der Abbruch das Socket-Handle; das System kann dieselbe Nummer sofort
  einem anderen Socket des Prozesses geben, und der TLS-Handshake über SChannel schriebe dann in
  dessen Verbindung. Das ist nur aus dem Quelltext gelesen, nicht nachgestellt.
  Nächster Schritt: möglicher Beitrag zu mORMot (`DoOpenTunnel` verlangt die Leerzeile).
- **Sperrprüfung des Zertifikats hinter einem Pflicht-Proxy (dito, 2026-12-27):** Offen ist, ob
  und wie lange Windows (SChannel) beim Prüfen auf gesperrte Zertifikate selbst ins Netz will,
  wenn der Rechner keinen Direktzugang hat; ob der Proxy aus `TLlmProviderConfig.Proxy` dafür
  gilt, ist ebenso ungeprüft. Vor dem ersten Kunden mit Pflicht-Proxy in einem solchen Netz messen (Dauer des
  Verbindungsaufbaus, Fehlerbild).
- **LoRA-Adapter laden (Anlass: Ajax-9B, geprüft 2027-01-02):** Die Engine kennt keine
  LoRA-Adapter. Ajax-9B (HF `pewdsiepie/Ajax-9B`, Apache 2.0) ist eine Feinabstimmung von
  Qwen3.5-9B, deren Bauart (`qwen35`) die Engine schon hat; die GGUF-Fassung verlangt aber einen
  Adapter von 0,35 GB neben der Basisdatei. Als Modell nicht aufgenommen: Die eingebauten
  Verweigerungen sind entfernt, und die Model Card rät vom Einsatz außerhalb der zugehörigen
  Anwendung ab. Adapter erst angehen, wenn eine eigene Feinabstimmung ansteht; einfachster
  Weg wäre, sie vorher in die Gewichte einzurechnen, dann braucht die Engine nichts Neues.
- Weitere Ideen ohne Termin: [ideas.md](ideas.md).

---

## Nicht mehr verfolgen

- **D9 — Nemotron 3.5 Bolt** (OpenMDW-1.1, Mamba-2/Transformer-Hybrid, LatentMoE, IQ2_XXS und
  NVFP4): gestrichen (Nutzerentscheidung 2026-10-20) - vier neue Bausteine für ein Modell,
  eigene Lizenz. Nur bei konkretem Bedarf wieder aufnehmen.
- SQLite-Extensions `vec0` / `lembed`: fliegen langfristig raus (nativer Store und native
  Engine ersetzen sie) — kein Ausbau mehr. Ablauf des Ausbaus in B34, Stufe 2.
