# porepair — de herbruikbare tool

CLI-pakket in `porepair/` dat de hele pijplijn ([[pipeline-overview]]) uitvoert voor
willekeurige OCT+immuno-beeldparen. Volledige handleiding: `porepair/README.md`.

## Desktop-app (aanbevolen) — 3-staps wizard
`python -m porepair.app` (of `python -m porepair gui`). Code: `porepair/app.py` (Tkinter, geen
extra installatie). Drie stappen, met een stepper bovenin:
1. **Beelden** — alleen selecteren, geen detectie.
2. **Overlay** — ankerpunten klikken → transform fitten → preview van het **overeenkomende
   gebied (AOI)** en het **eerlijke gebied** (AOI ∩ immuno-signaal, blauw) vóórdat er iets
   gedetecteerd wordt (`analyze.compute_regions()`, gedeeld met de analysestap zodat preview =
   werkelijkheid).
3. **Poriën** — detectie (incl. immuno-enhancement, [[pore-detection]]) draait **binnen die AOI**;
   tunen + optionele extra rechthoek/polygoon-beperking; dan "Analyse + opslaan".

Waarom deze volgorde: detectie tunen op het hele beeld is zinloos buiten het gebied dat toch met
de andere modaliteit overeenkomt. Zie `decisions.md` (2026-07-24).

## Drie stappen (CLI)
```bash
python -m porepair detect  --oct OCT.jpg --imm IMMUNO.jpg --out out
# open out/point_picker.html, klik 4-8 paren, exporteer points.json
python -m porepair analyze --out out --points points.json --oct-mm 10x10
```
- **detect** — poriëndetectie ([[pore-detection]]) in beide beelden; schrijft punten, maskers,
  controlebeelden én `point_picker.html` ([[landmark-picker]]). Drempel adaptief (knik van de
  count-curve), overschrijfbaar met `--oct-thr/--imm-thr`.
- **pick** — (her)genereert alleen de picker (handig na parametertweaks).
- **analyze** — fit transform ([[registration]], `--transform auto|similarity|affine|tps`, default auto) en draait
  de analyse ([[analysis-metrics]]); schrijft `RESULTS.md`, `results.json`, `analysis.png`,
  `overlay.png`, `matched_pairs.csv`.
- **annotate / score / sweep** — kwaliteit van de immuno-detectie: `imm_annotate.html` voor een
  blinde handmatige annotatie in patches (`gt_points.json`), `score` = precisie/recall/F1 per patch
  (Hungarian één-op-één, tolerantie ½ poriediameter; detecties net buiten de patch mogen matchen,
  vals-positief telt alleen binnen de patch), `sweep` = detectie opnieuw over drempel × poriediameter
  (op de bounding box van het detectiegebied, identiek aan de volle run maar ~4× sneller).

## Modules
- `detect.py` — top-hat + lokale maxima + adaptieve drempel; OCT- vs afdruk-mask. OCT top-hat en
  minimale porie-afstand schalen mee met de gemeten ridge-periode (`estimate_ridge_period`,
  `oct_settings`: 0,15 / 0,24 × periode, gekalibreerd op 2lindex waar dat 9 / 14 px geeft).
- `orient.py` — oriëntatieveld ([[ridge-orientation-and-singular-points]]).
- `transform.py` — `Transform`-klasse (affine/similarity/tps), forward + inverse;
  `loo_errors` / `select_transform` (leave-one-out-fout, auto-keuze).
- `analyze.py` — telling, mutual-NN matching, interporie-afstand in µm, visualisatie, rapport.
- `picker.py` — bouwt de zelfstandige HTML-picker (beelden ingebed).
- `imm_curator.py` — HTML-curator en annotatiepagina (gedeelde viewer-code).
- `detscore.py` — `score` en `sweep` (detectiekwaliteit, Stage 5).
- `cli.py` / `__main__.py` — de CLI.

## Getest
Reproduceert de eerste run ([[run-2lindex-L2]]): affien residu 4,8 px, schaal 0,58,
rotatie 117°, interporie-afstand ~300 µm. similarity/affine/tps alle drie werkend
(tps = exacte fit op de ankerpunten).

## Verschil met `work/`
`work/` bevat de verkennende scripts (incl. de verworpen automatische registraties);
`porepair/` is de opgeschoonde, geparametriseerde, canonieke tool.
