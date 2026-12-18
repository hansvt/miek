# Analysis metrics

Na registratie ([[registration]]) worden poriën ([[pore-detection]]) gemeten in de ROI.

De analyse volgt de drie projectdoelstellingen en wordt samengevat in een net,
zelfstandig **`report.html`** (figuren + tabellen ingebed; printbaar naar PDF).
Gegenereerd door `porepair/report.py`.

## ROI (area of interest)
- **Volledige ROI** = geldige OCT-area (hier 95,2 mm²); via de transform wordt **dezelfde area**
  in het immuno-beeld aangehouden (doelstelling 1).
- **Eerlijk gebied** = ROI ∩ immuno-signaal (hier 80% van de ROI). Nodig omdat een deel van de
  ROI buiten de gelabelde afdruk valt (immuno heeft daar geen signaal → schijnbaar "alleen-OCT").
  Sinds 2026-12-18 (`detect.immuno_signal_mask`): rood kanaal geblurd (σ 15 px), drempel =
  achtergrond + 0,25 × (afdruk − achtergrond), bepaald **binnen** de AOI. Tussen de wizard-ombouw
  (2026-07-24) en toen viel het eerlijke gebied ongemerkt samen met de AOI (dekking 100 %); op
  out5 gaf herstel OCT 545 → 439 in het eerlijke gebied en alleen-OCT 331 → 226.

## 1 · Telling
Aantal gedetecteerde poriën per beeld binnen de ROI. OCT-poriën worden via de transform naar
het immuno-frame gemapt zodat alles in één stelsel ligt.

## 2 · Matching — mutual nearest-neighbour
Twee poriën matchen alleen als ze **elkaars** dichtstbijzijnde zijn binnen een straal
(standaard ~0,45× de mediane poriën-afstand). Klassen: **gedeeld**, **alleen-OCT**,
**alleen-immuno**. Rapporteer de match-straal-**gevoeligheid** (aantallen bij bv. 9/12/15 px),
want het aantal gedeelde hangt ervan af.

**Toevalsbaseline (sinds 2026-12-18).** Poriën liggen in een bijna-regelmatig patroon, dus een
verkeerde maar nabije porie valt makkelijk binnen de straal. De OCT-poriën worden 3× de
poriënafstand verschoven in 8 richtingen en opnieuw gematcht; het deel dat dan nog matcht is het
toevalsniveau. De gevoeligheidstabel (0,75× / 1× / 1,25× de gebruikte straal) toont per straal
"verwacht door toeval" en "boven toeval". **out5:** bij de standaardstraal 15,2 px matcht 41 %
door toeval tegen 48 % echt → ≈178 van de 213 gedeelde poriën zijn toeval, ≈35 erboven. Een
verkenning over stralen 3–19 px gaf het grootste aantal boven toeval (≈87–89) bij 7,6–9,1 px,
vlak boven de registratiefout (LOO 6,4 px gem.). De huidige straal is dus te ruim om gedeelde
poriën te tellen. **Besluit 2026-12-18:** standaard `--match-radius auto` = de straal (0,10–1,00×
de poriënafstand, stappen 0,05) met de meeste gedeelde poriën boven toeval; rapport toont de curve
(`fig_radius.png`) en "boven toeval" naast het ruwe aantal. out5: 8,5 px → 164 gedeeld, ≈75 toeval,
≈89 erboven (was 15,2 px → 213 / 178 / 35).
De MATLAB-methode heeft nu een **positie-poort** (paren verder dan de match-straal nooit
gematcht); zonder poort liet drempel 0,1 paren van 4–7 poriënafstanden toe.

## 3 · Interporie-afstand (µm)
Nearest-neighbour afstand tussen poriën, in µm via de **OCT-kalibratie**.
- **Kopgetal (sinds 2026-12-18):** alle poriën **in het eerlijke gebied**, per methode; OCT = beste
  schatting (detecteert de meeste poriën; immuno mist er, dus hogere afstand).
- **Rand-correctie:** poriën dichter bij de gebiedsrand dan bij hun buur worden weggelaten, en de
  rest wordt **Hanisch-gewogen** (1 / oppervlak van het gebied geërodeerd met die afstand). Alleen
  weglaten trekt de afstand omlaag (lange-NN-poriën vallen vaker weg: −3,7 % in simulatie), geen
  correctie trekt hem omhoog (+1,2 %); Hanisch ≈ zuiver (−0,3 %).
- **Gematchte subset** = naar boven vertekend (ijlere set); alleen als context.
- out5: OCT 287 µm (42 van 439 weggelaten), immuno 369 µm (23 van 233); gematcht OCT 381 µm.
- Aparte maat: **positie-overeenkomst van gematchte paren** (registratie+localisatie-nauwkeurigheid).

## Resultaat run 2lindex+L2 (samenvatting)
Telling ROI: OCT 524 / immuno 243 (eerlijk gebied OCT 428). Gedeeld 159, alleen-OCT 269,
alleen-immuno 84. Interporie-afstand ~312 µm (OCT, alle poriën). Paar-overeenkomst mediaan 112 µm.
Volledige cijfers: [[run-2lindex-L2]] en `out/RESULTS.md`.

## Genummerde kaarten & NN-tabel (WI-5)
Per porie een nearest-neighbour tabel (`oct_nn.csv`, `imm_nn.csv`, `matched_nn.csv`) met
kolommen **Porie_ID, Coordinates, Nearest_neighbour_ID, Distance_neighbour** (µm),
**Angle_neighbour** (°). Hoek-conventie: `atan2(dy,dx)`, x-rechts/y-omlaag, 0°=rechts, positief =
met de klok mee. Bijbehorende genummerde kaarten: `oct_pores_numbered.png`,
`imm_pores_numbered.png`, `matched_numbered.png` (ID + centroïd + lijn naar dichtstbijzijnde buur).

## Kanttekeningen
- OCT ~1,8× meer poriën: deels biologie, deels **detectiegevoeligheid** (immuno dimmer) →
  immuno-telling is een ondergrens.
- "Alleen-immuno" = kralen zonder OCT-tegenhanger: echte poriën óf labelruis (validatie nodig).
