# Backlog — native Inferenz und Umfeld

Offene Themen, jedes so beschrieben, dass ein Agent ohne Vorwissen aus dieser Session
loslegen kann. Reihenfolge = grobe Priorität. Stand 2026-11-23.

Erledigte Einträge stehen mit ihrer Nummer (B…, D…) in [`CHANGELOG.md`](../CHANGELOG.md); die
ausführlichen Berichte in [`native-inference.md`](native-inference.md). Ein erledigter Eintrag
wird nicht abgehakt, sondern dorthin verschoben. B16 steht in beiden Dateien: Der CHANGELOG
nennt den erledigten Teil, hier steht der offene Rest unter derselben Nummer. Reste
erledigter Einträge ohne Termin stehen unter „Weitere Punkte nur bei Bedarf“ (etwa aus B2).

**Für jeden Eintrag gilt** (Regeln aus `CONCEPT.md` §1 und `docs/native-inference.md`):

- Stil wie mORMot2: nicht-generischer Kern, kein `exit(wert)`, kein `with`, keine
  anonymen Methoden/Inline-Variablen, ASCII-Literale, Parameter `a…`, Felder `f…`.
  Kommentare im Code Englisch, Doku Deutsch.
- Compiler: FPC 3.2.2 und 3.2.4 (Referenz: WSL, `scripts/run-fpc-infer-tests.sh`), Delphi 13
  (`scripts/run-delphi-tests.ps1 -Suite infer`) und Delphi 7
  (`scripts/run-delphi7-tests.ps1 -Suite infer -FastMM4 'D:\Projekte\src\utils'`).
  FPC zuerst; die x64-Delphi-Suite läuft auf dem ARM-Laptop nur unter Emulation und
  braucht dort Stunden — nativ auf dem RTX-Rechner (`ssh ai-rtx5090`, Exe + `tests/data`
  + Modelle nach `D:\Temp\ai-infer`, Daten werden vom Exe-Pfad aufwärts gesucht).
- Jeder Kernel bekommt Gegenproben (absichtlich eingebauter Fehler → Test muss
  fehlschlagen) und ein Review (Claude-Finder + Codex).
- Vorlagen nur mit verträglicher Lizenz (Tabelle „Vorlagen und Lizenzen" in
  `native-inference.md`); PasLLM (AGPL) und neural-api (LGPL) nicht als Vorlage.

---

## B22 — Attention bei langem Kontext (aufgenommen 2026-11-19, Abschluss Inferenz Punkt 2)

Erledigt: 2a, CPU-Decode-Attention in Kacheln, 2d, CPU-Prefill-Attention in Kacheln, 2b,
vektorisiertes Exp mit B21, 2f, Kernel für vier Queries, 2c, KV-Cache in Halbfloats auf der
CPU, und 2e, GPU-Decode-Attention (`CHANGELOG.md`, Berichte „Langer Kontext 2a“, „2d“, „2b“,
„2f“, „2c“ und „2e“ in `native-inference.md` mit allen Messungen). GPU-Decode bei 32.000
Tokens Kontext nach 2e: CUDA 240 Tokens/s (vorher 189), Vulkan 192 (161). Decode bei 8.000 / 32.000 Tokens Kontext mit
`KvF16` auf dem i9 35,0 / 13,1 Tokens/s (F32 25,0 / 7,9); `KvF16` bleibt vorerst aus - die
Vorgabe umzustellen ist eine Entscheidung des Nutzers. Prefill 8.000
Tokens auf der CPU nach 2f: i9 20,0 s, M5 Pro 22,2 s (vor 2d 82 / 86 s); Decode bei 8.000
Tokens Kontext i9 25,1 Tokens/s.
Ausgangsmessung (RTX-Rechner, Qwen3-0.6B Q8_0): CPU-Decode bei 8.000 Tokens Kontext nach 2a
20,9 Tokens/s (Attention rund 76 %), M5 Pro 44;
Prefill 8.000 Tokens auf der CPU 80 s (Attention 89 %); GPUs bei rund 60 % der Bandbreite
(CUDA 188 Tokens/s bei 32.000). Offen nur noch nach Messung:

- *GPU-Decode großer GQA-Gruppen (aus 2e):* gpt-oss und Qwen3-30B-A3B (Gruppe 8) behalten
  `attention`, ein `attndec` mit 8 Queries je Warp verlor 4-10 %; denkbar wären Warps je
  Kopfpaar über dieselben Zeilen. Decode-Attention für 2-8 Zeilen erst mit B24 (spekulatives
  Decoding).
- *Nur nach Messung:* die x4-Kernel auch im Decode (2a-Items: bis zu 4 Zeilen mal die Köpfe
  eines KV-Kopfs), die Wertekachel transponiert umpacken (Fable-Vorschlag zu 2f), Split-K auf der CPU (feste Grenzen, nicht nach Threadzahl), TLB-Last
  ab 8.000 Schlüsseln auf dem i9 (Leserate fällt auf rund 40 GB/s; große Seiten oder ein
  Cache-Layout je KV-Kopf), `fBusy`: ein zweiter gleichzeitiger Kontext rechnet die Attention
  seriell (für das Gateway relevant).

## B21 — Rest: vektorisiertes Exp für GELU und `SoftmaxMasked` (aufgenommen 2026-11-17)

SiLU/SwiGLU und die Attention-Softmax rechnen seit 2026-11-23 mit dem vektorisierten Exp
(`CHANGELOG.md`, Bericht „Langer Kontext 2b“ in `native-inference.md`). Offen:

- GELU-tanh (Gemma) und `SoftmaxMasked` (Encoder-Attention, Logits) rechnen weiter über
  `System.Exp` - nur nach Messung umstellen (dieselben Kernel, Toleranztests wie bei SwiGLU).
- Das Tempo unter Linux x86_64 (dort kostete `System.Exp` im SysV-Lauf rund 32 ns je Element)
  ist noch nicht gemessen: beim nächsten Linux-Lauf `llm-bench` alt gegen neu mitnehmen.

---

## B4 — Weitere Modelle: Phase D (Plan 2026-10-17)

Ziel: weitere Decoder-Familien so anbinden, dass jeder neue Baustein mehrere Modelle
freischaltet. Modelldaten aus den Modellkarten und `config.json` der Hersteller, vor jedem
Slice gegen die gepinnte Revision prüfen. Die Architektur bauen wir nach der Implementierung
in `transformers` (Apache 2.0) nach, nicht nach Hersteller-Code; das gilt auch für Kolibri,
dessen Lizenz Code und Architektur ausdrücklich ausnimmt.

Erledigt (siehe `CHANGELOG.md`): D1, D1b, D2, D3 (a-c, Decode), D4, D4b, D5 (gpt-oss-20b),
D6a-D6e2 (Gemma 4 auf CPU, CUDA und Vulkan, aus safetensors und GGUF), D7 (Gated DeltaNet,
Qwen3.5 und Qwen3.8).

### Kandidaten

| Modell | Lizenz | Aufbau | neue Bausteine | Stand |
|---|---|---|---|---|
| gpt-oss-20b (120b) | Apache 2.0 | 20b: MoE 32 Experten top-4, 24 Layer (120b: 128 Experten, 36 Layer), abwechselnd Fenster 128 und voll | MoE, Sliding Window, Attention-Sinks, YaRN, Bias, begrenzte SwiGLU, MXFP4, o200k-Tokenizer, Harmony-Chatformat | erledigt (D5) |
| Gemma 4 26B-A4B, 31B, 12B (E2B, E4B) | Apache 2.0 | 26B: 30 Layer, 5 lokal (Fenster 1024) : 1 global, 128 Experten top-8 + dichter Parallelzweig; global 2 KV-Köpfe mit Dimension 512; 31B dicht | Kopfdimension 512 auf der GPU, GELU-tanh, Logit-Softcap, teilweise RoPE, K=V, eigener Tokenizer; nur E2B/E4B zusätzlich Per-Layer Embeddings und geteilter KV | erledigt (D6), E2B/E4B auf der CPU (8a), offen GPU (8b) und echte Modelle (8c) |
| Qwen3.8-27B (`model_type` `qwen3_5`, wie Qwen3.5) | Apache 2.0 | 64 Layer = 16 × (3 Gated DeltaNet + 1 volle Attention mit Ausgangsgate) | Gated DeltaNet mit rekurrentem Zustand und Convolution-Puffer; Bildteil zunächst nicht | erledigt (D7) |
| Kolibri-1 (Aleph Alpha) | Apache 2.0, nur Gewichte und Konfiguration | MoE 78B / 3,46B aktiv, 50 Layer, 4 Fenster (513) : 1 voll, NoPE in den vollen Layern, 384 Experten top-6 mit Sigmoid-Router + 1 geteilter | FP8 E4M3 in 128×128-Blöcken, safetensors in Teilen, Router mit Bias-Korrektur; GGUF nur von Dritten (Q4_K_M 47,5 GB) | zurückgestellt (D8, Vergleich 2026-11-16) |
| Nemotron 3.5 Bolt | OpenMDW-1.1 | 74B-A9B, Mamba-2/Transformer-Hybrid, LatentMoE | Mamba-2, LatentMoE, IQ2_XXS (Experten) und NVFP4 (Mamba-Projektionen) | gestrichen (D9) |

**Reihenfolge (Nutzerentscheidung 2026-10-20):** D8 (Kolibri) erst nach einem Vergleich der
deutschen Antworten mit Gemma 4 und Qwen3.5 - fällt weg, wenn es dort nichts voraus hat. D9
(Nemotron 3.5 Bolt) gestrichen: vier neue Bausteine für ein Modell, eigene Lizenz.

**Vergleich D8 (2026-11-16, Nutzerentscheidung: zurückgestellt):** llama.cpp b12441 auf der
RTX 5090 (`--fit on`), acht deutsche Handwerks- und Büroaufgaben (Angebotstext,
Mängelverjährung BGB/VOB/B, Fliesenmenge, JSON aus einer Kunden-Mail, Tool-Aufruf,
Protokoll-Zusammenfassung, Beschwerde-Antwort, GAEB-Datenarten). Kolibri-1 Q4_K_M
(bartowski @ ffd6001f) etwa gleichauf mit Gemma 4 31B Q8_0, etwas vor Qwen3.8-27B Q4_K_M
(dort Verjährung falsch); GAEB kannte keins (Kolibri dachte bis zur Token-Grenze im Kreis,
die anderen erfanden Antworten). Tempo 77 Tokens/s (Experten teils im RAM), Qwen3.8-27B 69,5.
Kein Vorsprung, der FP8, 384 Experten und ein Modell über dem VRAM rechtfertigt; wieder
aufnehmen nur nach einem größeren Test mit echten Aufgaben.

**Testrechner:** RTX-Rechner (RTX 5090 mit 32 GB, 96 GB RAM; echte große Modelle), Mac M2 Pro
(16 GB RAM; Tiny-Modelle und kleine echte Modelle), Snapdragon X mit Adreno (nur Tiny- und
kleine Modelle).

Jeder Slice wie bisher: FPC zuerst, Gegenproben, Review (Claude-Finder + Codex), Upstream-
Revision gepinnt, Tiny-Modell aus `transformers` als Referenz, echtes Modell hinter
`LAI_REQUIRE_MODEL`.

**D8 — Kolibri-1** (Aufbau siehe Tabelle). FP8 E4M3 mit 128×128-Skalen (oder eine geprüfte
Umwandlung nach Q4_K/Q8_0 beim Laden; ein GGUF von Dritten, Q4_K_M 47,5 GB, nur nach Prüfung
gegen die Referenz), Sigmoid-Router mit Bias-Korrektur nur für die Auswahl, geteilter Experte,
safetensors in Teilen. Auf dem RTX-Rechner: Experten im RAM (CPU), Attention und dichte Teile
auf der GPU. Gate: Tiny-Kolibri mit Router-Bias und 513er-Fenster gegen `transformers`;
echtes Modell auf dem RTX-Rechner mit gemessenem Speicherbedarf.

**Gemma 4 E2B/E4B:** auf der CPU erledigt (8a, 2026-12-02: Per-Layer Embeddings, geteilter
KV, doppelt breites MLP, kleines Chat-Template; `CHANGELOG.md`, Bericht „Gemma 4 E2B/E4B,
Scheibe 8a“ in `native-inference.md`). Offen:

- *8b - CUDA und Vulkan:* die Tabelle bleibt auf dem Host (eine Zeile je Token hochladen wie
  `Embed`), die Projektion je Layer als Teilmatrix; geteilte Layer ohne K/V-Upload, ein
  Q-only-Lauf von `qkrope` (nur die `Heads`-Gruppen), Attention auf den Puffern der Quelle,
  Caches nur für die Quellen; Vulkan braucht gültige Deskriptoren und eine Barriere nach Q;
  Puffer nach `fMaxFfn` und `Layer * P`, im CUDA-Graphen die PLE-Zeile vor dem Capture.
- *8c - echte Modelle:* E2B/E4B gegen transformers (Ordner BF16, GGUF Q8_0/Q4_0, CPU und GPU,
  RTX und M5 Pro), der E2B-Tokenizer (andere Merges als 26B: eigene Fälle wie beim 12B),
  Tempo, die Beschneidung des Prefills (geteilte Layer schreiben keinen Cache: nur die
  Ausgabezeile rechnen, ohne bei `aAllLogits`/`aOnState`).
- `ggml-org/gemma-4-E2B-it-GGUF` liefert auch `mtp-*.gguf` (Köpfe für Multi-Token-
  Prediction) - ein Kandidat für B24.

**Gemma 4, kleinere Reste:** `suppress_tokens` des 12B (`generation_config.json`, im GGUF
`tokenizer.ggml.suppress_tokens`: `<image|>`, `<audio|>`) wendet der Client nicht an -
transformers verbietet sie bei `generate`. Q4_0 auf den GPUs: erledigt mit B2 (2026-11-17).

**Offen aus den Reviews von D6e1 und D6e2 (Codex Runde 2, 2026-11-13):** gezielte Tests für
Randfälle, die kein heutiges Modell erzeugt - eine Scheibe von Gate/Up, die keine ganzen
Wörter ist (Rückfall auf einen Puffer je Experte), ein Modell nur aus DeltaNet-Layern
(Attention-Puffer von einem Wort je Zeile), `dfDenseMoe` ohne Sandwich-Norms, ein
NoRope-Layer mit eigener Kopfbreite (`rot` 0) und ein reiner Experten-Block mit
Sandwich-Norms (keine `FfnNorm`, wie `MoeBlock`), auf CUDA und Vulkan. Nächster Schritt:
Tiny-Konfigurationen dafür in `make_reference_d6*.py`, wenn eine solche Familie kommt.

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

**D9 — Mamba-2, LatentMoE, IQ2_XXS, NVFP4 (Nemotron 3.5 Bolt, OpenMDW-1.1):** gestrichen
(siehe oben). Nur bei konkretem Bedarf; NVIDIA nennt rund 22 GB Gewichte, 23,8 GB mit
Laufzeitzustand und Drafter, ohne Bildteil.

**Außerhalb von D:** Reranker (BGE-Reranker), Qwen3-Embedding, BGE-M3 Sparse-/ColBERT-Ausgabe,
Llama 3, Mistral: je ein eigener Eintrag, sobald gebraucht. Llama/Mistral brauchen vor allem
den llama-bpe- bzw. SentencePiece-Tokenizer. Bild- und Videoeingang (Qwen3.8, Gemma 4, Bolt)
ist nicht Teil von D.

---

## B12 — Telemetrie: Auslastung, Takt, Temperatur, Leistung (aufgenommen 2026-10-17)

Einordnung: nach D3 (MoE auf der GPU), dann sind die GPU-Werte der großen Modelle
aussagekräftig. Anlass: die Frage, was ein Lauf von Qwen3-30B-A3B auf der CPU an Last und
Wärme erzeugt - die Engine kann es heute nicht sagen, nur ein Skript von außen
(Windows-Leistungsindikatoren und `nvidia-smi`).

**Ziel:** eine Unit `mormot.ai.infer.telemetry`, die einen Messwert-Satz liefert, so weit die
Plattform ihn hergibt, und sagt, was fehlt (kein stilles 0):

| Wert | Windows | Linux | macOS |
|---|---|---|---|
| CPU-Auslastung | `GetSystemTimes` | `/proc/stat` | `host_processor_info` |
| effektiver CPU-Takt | `CallNtPowerInformation` (`ProcessorInformation`: aktuelle und maximale MHz je Kern) | `/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq` | offen (vermutlich nicht ohne private Schnittstellen) |
| CPU-Temperatur | nicht ohne Sensortreiber (ACPI-Zonen meist leer) | hwmon (`coretemp`, `k10temp`; schon in `mormot.ai.governor`) | nein |
| GPU NVIDIA: Leistung, Temperatur, Auslastung, Takt | NVML (`nvml.dll` kommt mit dem Treiber; zur Laufzeit laden wie `libcuda`, nichts mitliefern) | NVML (`libnvidia-ml.so.1`) | - |
| GPU AMD | offen | hwmon von `amdgpu` | - |
| GPU Apple | - | - | keine öffentliche Schnittstelle |

**Verwendung:**

1. `mormot.ai.governor`: drosseln nach echten Signalen - sinkender Takt bei voller Last
   (thermische Drosselung), GPU-Temperatur oder -Leistung über einer Schwelle - statt nur
   nach der Durchsatz-Heuristik.
2. `llm-bench` und `TNativeLlmClient`: je Lauf Mittel und Spitze von Auslastung, Takt,
   Leistung und Temperatur; daraus Tokens je Joule für den Dauerbetrieb.
3. Verteilte Ausführung (`docs/distributed-execution.md`): ein Rechner meldet, ob er frei und
   kühl genug für weitere Jobs ist.

**Regeln:** keine DLL mitliefern, Bibliotheken des Treibers nur zur Laufzeit laden und ihr
Fehlen melden; Abfragen billig genug für einmal je Sekunde neben einem Lauf; Delphi 7 bis 13
und FPC wie überall.

**Fertig, wenn:** die Werte auf dem RTX-Rechner (Windows, NVIDIA), unter WSL bzw. Linux und
auf dem M2 Pro gegen eine Gegenmessung stimmen (Windows-Leistungsindikatoren, `nvidia-smi`,
`sensors`), der Governor mit einem Takt- oder Temperatursignal drosselt (Test mit
eingespeisten Werten) und `llm-bench` die Werte ausgibt.

**Ausgangswert (2026-10-17, RTX-Rechner, i9-14900K + RTX 5090, über SSH gemessen;
Auslastung per `GetSystemTimes`, GPU per `nvidia-smi`, je Sekunde):**

| Lauf | CPU | GPU-Leistung | GPU-Temperatur | GPU-Last, Takt |
|---|---|---|---|---|
| Leerlauf | 4 % | 20 W | 41 °C | - |
| Qwen3-30B-A3B Q4_K_M, CPU, 22 Threads: Prefill 2000 Tokens (67 Tokens/s), 256 Tokens Decode (11 Tokens/s), 52 s | 69 % (22 von 32 Threads voll) | 19 W | 40 °C | 0 % |
| Qwen3-0.6B Q8_0, Vulkan: Prefill 8000 (6786/s), 2048 Decode (254/s), 10 s | 6 % | Mittel 318 W, Spitze 477 W | 51 bis 56 °C | 85 %, 2,76 GHz |
| dasselbe, CUDA: Prefill 7500/s, Decode 304/s | 7 % | Mittel 341 W, Spitze 495 W | 50 bis 53 °C | 90 %, 2,75 GHz |

Die GPU-Läufe sind zu kurz für einen Wärme-Gleichgewichtszustand. Selbst das kleine Modell
treibt die 5090 an ihre Leistungsgrenze (rund 0,8 Decode-Tokens je Joule bei Vulkan).

**Befunde für den Bau:**

- In einer SSH-Sitzung (Dienstanmeldung) verweigert Windows Leistungsindikatoren
  (`Get-Counter`: c0000bc8) und WMI (`Win32_PerfFormattedData_*`, `MSAcpi_ThermalZone`:
  Zugriff verweigert). Die Telemetrie muss die Win32-API direkt nehmen; `GetSystemTimes`
  geht.
- `CallNtPowerInformation(ProcessorInformation)` meldet als `CurrentMhz` durchgehend 3200,
  den Basistakt, auch unter Volllast - für den effektiven Takt unbrauchbar. Offen bleibt,
  was ohne Treiber den echten Takt liefert (Leistungsindikator `% Processor Performance`
  nur mit Rechten; APERF/MPERF nur im Kernel). Eine Drosselung wäre dann nur über den
  Durchsatz zu erkennen, wie heute im Governor.
- CPU-Temperatur und -Leistung: unter Windows ohne Sensortreiber nicht zu bekommen,
  bestätigt.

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

## B25 — Adreno: zwei Vulkan-Vergleiche über der Toleranz (aufgenommen 2026-11-30)

Befund beim 2e-Lauf auf dem Snapdragon X (Adreno X1-85), mit HEAD vor 2e identisch, also
vorbestehend: `TTestInferVulkan.Qwen25GgufMatchesCpu` - Qwen2.5 Q4_K_M, Argmax stimmt in 12 von 16
Schritten (verlangt 14) - und `Gemma4MatchesCpu` - Gemma 4 F32 mit F16-KV-Cache, relativer
Fehler der Prompt-Logits 0,024. NVIDIA (RTX 5090) und Apple (M5 Pro) sind grün. Seit wann es
so ist, ist offen (die Adreno-Vulkan-Suite lief zuletzt nicht in jeder Scheibe mit).

- *Nächster Schritt:* den letzten grünen Adreno-Stand eingrenzen (ältere Commits bauen), dann
  klären, ob Adreno-Arithmetik (F16-Rundung, `exp`) oder ein Kernel-Fehler dahintersteckt;
  erst dann Toleranz oder Code ändern.

## Weitere Punkte nur bei Bedarf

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

- SQLite-Extensions `vec0` / `lembed`: fliegen langfristig raus (nativer Store und native
  Engine ersetzen sie) — kein Ausbau mehr.
