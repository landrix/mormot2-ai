# Backlog — native Inferenz und Umfeld

Offene Themen, jedes so beschrieben, dass ein Agent ohne Vorwissen aus dieser Session
loslegen kann. Reihenfolge = grobe Priorität. Stand 2026-12-07.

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
- Compiler: FPC 3.2.2 und 3.2.4 (Referenz: WSL, `scripts/run-fpc-infer-tests.sh`), Delphi 13
  (`scripts/run-delphi-tests.ps1 -Suite infer`) und Delphi 7
  (`scripts/run-delphi7-tests.ps1 -Suite infer -FastMM4 <Ordner mit FastMM4.pas>`).
  FPC zuerst; die volle Suite unter Delphi 7 auf dem RTX-Rechner erst im letzten Lauf einer
  Scheibe (früher nur bauen ist erwünscht); die x64-Delphi-Suite läuft auf dem ARM-Laptop nur unter Emulation und
  braucht dort Stunden — nativ auf dem RTX-Rechner (`ssh ai-rtx5090`, Exe + `tests/data`
  + Modelle nach `D:\Temp\ai-infer`, Daten werden vom Exe-Pfad aufwärts gesucht).
- Jeder Kernel bekommt Gegenproben (absichtlich eingebauter Fehler → Test muss
  fehlschlagen) und ein Review (Claude-Finder + Codex).
- Vorlagen nur mit verträglicher Lizenz (Tabelle „Vorlagen und Lizenzen" in
  `native-inference.md`); PasLLM (AGPL) und neural-api (LGPL) nicht als Vorlage.

---

## B30 — Spracherkennung (ASR): Qwen3-ASR, dann Parakeet (aufgenommen 2026-12-07)

Lokal transkribieren mit der eigenen Engine. Plan, Fakten und Scheiben:
[`native-asr.md`](native-asr.md) (Recherche mit Fable, Plan von Codex geprüft). Arbeit im
Worktree `D:\Projekte\landrixai-asr`, Branch `feat/asr`.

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
- **Nächster Schritt:** A5 (GPU), A6 (1.7B); dabei prüfen, warum Delphi 13 beim Dekodieren
  deutlich langsamer ist als FPC. Orakel auf dem Mac
  (`~/remote-toolchains/asr/venv`, Pakete wie `tools/infer-ref/requirements.txt`;
  `qwen-asr` 0.0.6 getrennt in `~/remote-toolchains/asr/venv-qwenasr`,
  `tools/infer-ref/requirements-qwen-asr.txt`). Pegel bitgleich mit `qwen-asr`
  (`asr-qwen-asr`); dessen Teilung weicht ab (Stücke können länger als das Limit werden).
- **Offen beim Nutzer:** eigene Teilungsregel behalten oder die von `qwen-asr` übernehmen
  (`docs/native-asr.md`, offene Entscheidung 3; Vorschlag: behalten).
- **Entschieden:** die beiden Aufnahmen (`tests/data/asr/`) sind die eigene Stimme des
  Nutzers, CC0 1.0 (2026-12-07, NOTICE).
- **Offen beim Nutzer:** Live-Diktat (Streaming) erst nach A4/B3 entscheiden; Canary 1B v2 nach
  Phase B?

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
  oder MTP-Köpfe wären neue Bausteine und erst der zweite Schritt.
- *Nächster Schritt, falls es aufgegriffen wird:* erst messen, ob sich der klassische Weg lohnt -
  Annahmerate von Qwen3-0.6B gegen Qwen3-8B/27B auf typischen Gateway-Prompts (Deutsch,
  Tool-Calls) und Kosten eines Prüfdurchgangs von 4-8 Zeilen auf CUDA/Vulkan/CPU; dann Konzept
  mit Review. Bezug zum Gateway: spekulatives Decoding und Batching mehrerer Anfragen konkurrieren
  um dieselbe freie Rechenleistung.

## B26 — Merkposten: Qwen 4 und OCRia-nano-1 (aufgenommen 2026-12-04)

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
- *OCRia-nano-1 (LlamaIndex):* kein Sprachmodell, sondern eine Pipeline aus mehreren kleinen
  Modellen (Text, Tabellenstruktur, Layout; zusammen rund 8M Parameter, von OCRia-1 mit 4B
  destilliert) für Dokumente auf der CPU. Gewichte unter einer geänderten Open-RAIL-M-Lizenz,
  laut Pressetexten mit Pflicht zur kommerziellen Lizenz ab einer Umsatzgrenze. Bezug zu
  Landrix: Belege und Scans (E-Rechnung, Lieferscheine). Für die Engine wären das neue
  Bausteine (Bildeingang, Erkenner, Layout), also ein eigenes Thema außerhalb von Phase D.
- *Nächster Schritt, falls es aufgegriffen wird:* für Qwen 4 die gepinnte `config.json` und die
  Lizenz holen, mit dem Stand von D7 vergleichen und Deutsch/Tool-Calling gegen Qwen3.8-27B
  testen. Für OCRia-nano-1 erst die Lizenzdatei lesen, dann an echten Belegen messen, ob es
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

## B29 — Gespiegelte MCP-Header: zwei Randfälle (aufgenommen 2026-12-05, Codex-Review Runde 3 zur Spec-Aktualisierung)

`McpValidateParamHeaders` vergleicht `Mcp-Param-*`-Header mit den Werten im Rumpf. Zwei Funde
blieben offen:
- **Schreibweise der Pfadschritte:** `arguments` selbst wird seit 2026-12-05 exakt gesucht
  (`McpToolCallArguments`), die Schritte darunter bewusst nicht. Der Record-Lader eines
  typisierten Tools nimmt `"A"` für die Schema-Eigenschaft `a` (der Test
  `ToolArgumentsAreTypeChecked` hält das fest); eine exakte Suche brach vier bestehende Tests.
  Folge: Bei `{"Region":"west","region":"east"}` prüft der Header gegen den ersten Treffer,
  während der Lader beide Schlüssel liest. Sauber wäre, doppelte Schlüssel ohne Rücksicht auf
  die Schreibweise schon im Lader abzulehnen und dann im Header-Abgleich dieselbe Regel zu nutzen.
- **Leerer Header gegen fehlenden Header:** `Mcp-Param-Who:` ohne Wert gilt bei fehlendem
  Argument als nicht gesendet und geht durch; bei `"Who":""` wird derselbe Header als fehlend
  abgelehnt. Nächster Schritt: Anwesenheit des Headers getrennt vom Wert erfassen
  (`McpHeaderValue` liefert nur den Wert) und gegen die Spec (`basic/transports/streamable-http.mdx`,
  Abschnitt zu `Mcp-Param`) prüfen, was ein leerer Wert bedeutet.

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
- Weitere Ideen ohne Termin: [ideas.md](ideas.md).

---

## Nicht mehr verfolgen

- **D9 — Nemotron 3.5 Bolt** (OpenMDW-1.1, Mamba-2/Transformer-Hybrid, LatentMoE, IQ2_XXS und
  NVFP4): gestrichen (Nutzerentscheidung 2026-10-20) - vier neue Bausteine für ein Modell,
  eigene Lizenz. Nur bei konkretem Bedarf wieder aufnehmen.
- SQLite-Extensions `vec0` / `lembed`: fliegen langfristig raus (nativer Store und native
  Engine ersetzen sie) — kein Ausbau mehr.
