# QUICKSTART — porepair

Poriën-analyse van een **OCT**- en een **immunolabel**-vingerafdruk: registreren, poriën tellen,
matchen en de interporie-afstand meten. Zie ook `porepair/README.md` en `wiki/`.

## 0. Eenmalige setup
Vereist: **Git**, **Python 3.10+** (tkinter zit standaard bij Python op Windows).
```bash
git clone https://github.com/hansvt/miek.git
cd miek
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # PowerShell; daarna volstaat `python ...`
pip install -r requirements.txt
```
Zet je eigen beelden in een map `images\` (de vingerafdrukbeelden zitten **niet** in de repo).

---

## 1. Aanbevolen: de desktop-app
```bash
python -m porepair.app
```
De app is een wizard van **3 stappen** — poriën worden pas berekend nadat je weet welk gebied
in beide beelden overeenkomt.

### Stap 1 — Beelden selecteren (geen detectie)
- **Open OCT…** en **Open immunolabel…** — beelden worden alleen getoond, er wordt nog niets
  gedetecteerd.
- **Volgende: overlay maken →** zodra beide beelden geladen zijn.

### Stap 2 — Overlay maken (ankerpunten → het overeenkomende gebied)
- Klik een herkenbaar punt in **OCT** (links), dan hetzelfde punt in **immunolabel** (rechts).
  Herhaal **4–8 paren**, goed verspreid. Per beeld: slepen = pannen · wiel = zoomen ·
  ⟲/⟳ + schuif = roteren · "passend" = terug.
- Stel **OCT-grootte** (mm) en **transform** in (default **auto**: het type met de laagste
  *leave-one-out*-fout; de statusregel toont die fout per type).
- **Bereken overlay →** fit de transform en toont de overlay: OCT (magenta) op immuno (groen),
  met het **overeenkomende gebied (AOI)** in oranje omlijnd — dit is precies het gebied waarin
  in stap 3 wordt geënhanced en gedetecteerd. **Blauw** = het **eerlijke gebied**: het deel van de
  AOI waar het immuno-beeld afdruk-signaal heeft (alleen daar kunnen beide methodes een porie zien).
  Volgt blauw de afdruk niet goed, pas dan **signaal-drempel** aan (standaard 0.25; lager = ruimer).
- Niet goed? **← Punten aanpassen** om terug te gaan en te herzien.
- **Volgende: poriën detecteren →** als de overlay klopt.

### Stap 3 — Enhancen + poriën berekenen (in het overeenkomende gebied)
- OCT- en immuno-poriën worden nu gedetecteerd, **beperkt tot het gebied uit stap 2**. Immuno
  wordt eerst geënhanced met de MATLAB wit/zwart-balans (`imadjust`/`stretchlim`), binnen dat gebied.
- **Immuno-detectie tunen** — pas **circ / min-frac / max-frac** aan, kies **merged = split/reject**,
  klik **↻ her-detecteer**. Herhaal tot de poriën goed gemarkeerd staan (verschilt per beeld).
- **(optioneel) extra beperking** — teken een **▭ rechthoek** of **⬠ polygoon** bovenop het
  overeenkomende gebied als je nog specifieker wilt selecteren; **✕ wissen** reset.
- **OCT-detectie**: top-hat, min-afstand en drempel staan op `auto` (afgeleid van de gemeten
  ridge-periode, die naast de knop wordt getoond); vul een getal in en klik **↻ her-detecteer OCT** om te overschrijven.
- Stel **match-straal** (standaard **auto**: de straal met de meeste gedeelde poriën *boven toeval*;
  `vast` = oude formule met **halo k**; of een getal in px), **poriën-verfijning** en
  **match-methode** (mutual-nn/matlab) in.
- **Analyse + opslaan** — kies een map; het rapport opent automatisch.

### Handmatig bijwerken (vangnet)
Is de auto-detectie niet perfect? Open **`imm_curator.html`** uit de outputmap → klik poriën
weg / voeg toe (de knop wisselt de modus) → **exporteer** → `curated_points.json`. Draai dan:
```bash
python -m porepair analyze --out OUT --points OUT\points.json --imm-points OUT\curated_points.json --oct-mm 10x10
```

### Hoe goed is de immuno-detectie? (grondwaarheid)
Open **`imm_annotate.html`** uit de outputmap → **▭ nieuwe patch** (twee hoeken klikken) → klik
**elke** porie in de patch (klik op een markering = weghalen). De auto-detecties zijn standaard
verborgen, zodat je annotatie niet door de detector wordt gestuurd. Doe 1–2 patches van ~50–100
poriën (één in een helder deel, één in een dimmer deel) → **exporteer** → `gt_points.json`. Dan:
```bash
python -m porepair score --out OUT --gt OUT\gt_points.json   # precisie / recall / F1 per patch
python -m porepair sweep --out OUT --gt OUT\gt_points.json   # telling + F1 per drempel × poriediameter (~1 min)
```
Beide voegen een sectie **Detectiegevoeligheid** aan `report.html` toe.

---

## 2. Alternatief: de command-line (zonder GUI)
```bash
python -m porepair detect  --oct images\oct.jpg --imm images\immuno.jpg --out out [--imm-region masker.png]
# open out\point_picker.html, klik de paren, exporteer points.json
python -m porepair analyze --out out --points points.json --oct-mm 10x10
```
Handige extra commando's: `python -m porepair view --out out` (overlay-viewer herbouwen),
`python -m porepair curate --out out` (curator herbouwen), `python -m porepair annotate --out out`
(annotatiepagina herbouwen), `score` / `sweep` (zie hierboven).

Belangrijkste opties — `detect`: `--imm-detect region|tophat`, `--imm-region`, `--merged-blobs split|reject`,
`--imm-circularity/--imm-min-area-frac/--imm-max-area-frac`. `analyze`: `--transform auto|similarity|affine|tps` (default auto),
`--match-radius auto|fixed|<px>` (default auto), `--match-margin-k`, `--refine-pores`, `--imm-points`.

---

## 3. Wat je krijgt (in de outputmap)
- **`report.html`** — het nette rapport (open/print naar PDF): telling, matching, interporie-afstand,
  registratie, immuno-annotatie.
- **`overlay_viewer.html`** — interactieve overlay (zoom/roteren, cross-fade OCT↔immuno).
- **`imm_curator.html`** — handmatige poriën-curatie.
- **`imm_annotate.html`** — grondwaarheid annoteren in patches (voor `score` / `sweep`).
- **`fair_region_mask.png`** — het eerlijke gebied (immuno-frame); `detection_score.json`,
  `detection_sweep.json/.csv`, `fig_sweep.png` na `score` / `sweep`.
- **`results.xlsx`** — alle cijfers per blad · **`protocol.docx`** — methodenbeschrijving.
- Controlebeelden: `imm_optimized.png`, `imm_rejected.png` (behouden vs. verworpen),
  `analysis.png`, `overlay.png` / `overlay_aoi.png`, genummerde kaarten, NN-tabellen (`*_nn.csv`).

## Let op
- Fysieke maten komen uit de **OCT-kalibratie** (`--oct-mm`, standaard 10×10 mm) — controleer per dataset.
- Immuno-detectie is een **ondergrens** (dimmer signaal); vergelijk in het **eerlijke gebied** (AOI ∩ immuno-signaal);
  het rapport geeft tellingen, matching en dichtheid voor AOI én eerlijk gebied.
- "316 poriën" uit de referentie is een **indicatie**, geen doel — de visuele controle is leidend.
