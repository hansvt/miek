"""Build a clean, self-contained HTML report structured by the three objectives:
 1) pore counts in the AOI (whole OCT area, same area in immuno),
 2) pore matching (shared / OCT-only / immuno-only),
 3) inter-pore distance of the matched pores.
Figures are generated with matplotlib and embedded (base64) so the report is one file.
"""
import os
import re
import html as _html
import json
import base64
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .detscore import detection_fingerprint

OCT_C, IMM_C, SH_C = "#e0218a", "#f0b400", "#1f9d55"   # magenta / amber / green


def _b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _b64_scaled(path, maxdim=1200, quality=82):
    """Downscale (long side <= maxdim) + JPEG-encode before embedding, to keep report.html
    small. Falls back to raw bytes if the image can't be read."""
    import cv2 as _cv2
    im = _cv2.imread(path)
    if im is None:
        return "data:image/png;base64," + _b64(path)
    h, w = im.shape[:2]
    s = maxdim / max(h, w)
    if s < 1.0:
        im = _cv2.resize(im, (int(w * s), int(h * s)), interpolation=_cv2.INTER_AREA)
    ok, buf = _cv2.imencode(".jpg", im, [_cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _fig(path, w=6, h=3.4):
    fig = plt.figure(figsize=(w, h), dpi=130)
    return fig, path


def _finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _fig_counts(out_dir, r):
    fig, path = _fig(os.path.join(out_dir, "fig_counts.png"), 5.2, 3.2)
    ax = fig.add_subplot(111)
    fair = r["counts_fair_region"]
    full = r["counts_full_roi"]
    x = np.arange(2)
    ax.bar(x - 0.2, [full["oct"], fair["oct"]], 0.38, label="OCT", color=OCT_C)
    ax.bar(x + 0.2, [full["imm"], fair["imm"]], 0.38, label="immunolabel", color=IMM_C)
    ax.set_xticks(x); ax.set_xticklabels(["AOI", "eerlijk gebied\n(AOI ∩ immuno-signaal)"])
    ax.set_ylabel("aantal poriën"); ax.legend(frameon=False)
    for i, v in enumerate([full["oct"], fair["oct"]]):
        ax.text(i - 0.2, v + 3, str(v), ha="center", fontsize=9)
    for i, v in enumerate([full["imm"], fair["imm"]]):
        ax.text(i + 0.2, v + 3, str(v), ha="center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig, path); return path


def _fig_match(out_dir, r):
    fig, path = _fig(os.path.join(out_dir, "fig_match.png"), 5.2, 3.2)
    ax = fig.add_subplot(111)
    m = r["matching_fair_region"]
    vals = [m["shared"], m["oct_only"], m["imm_only"]]
    labels = ["gedeeld", "alleen OCT", "alleen immuno"]
    ax.bar(labels, vals, color=[SH_C, OCT_C, IMM_C])
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, str(v), ha="center", fontsize=10)
    ax.set_ylabel("aantal poriën"); ax.spines[["top", "right"]].set_visible(False)
    _finish(fig, path); return path


def _fig_ipd(out_dir, r, csv_path):
    """Inter-pore distance summary bars (median ± sd): fair-region sets + matched context."""
    fig, path = _fig(os.path.join(out_dir, "fig_ipd.png"), 6.2, 3.2)
    ax = fig.add_subplot(111)
    ipd = r["interpore_distance_um"]
    fip = r.get("interpore_distance_fair_um") or {}
    # summary bars (median +/- sd): headline sets first, matched subset as (biased) context
    sets = [("OCT, eerlijk gebied", fip.get("oct"), OCT_C),
            ("immuno, eerlijk gebied", fip.get("imm"), IMM_C),
            ("gematcht OCT (context)", ipd.get("matched_oct"), "#bbbbbb")]
    names = [s[0] for s in sets if s[1]]
    meds = [s[1]["median"] for s in sets if s[1]]
    sds = [s[1]["sd"] for s in sets if s[1]]
    cols = [s[2] for s in sets if s[1]]
    y = np.arange(len(names))
    ax.barh(y, meds, xerr=sds, color=cols, capsize=4, height=0.6)
    ax.invert_yaxis()
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel("interporie-afstand (µm, mediaan ± sd)")
    for i, (v, sd) in enumerate(zip(meds, sds)):
        ax.text(v + sd + 8, i, f"{v:.0f}", va="center", fontsize=9)
    ax.set_xlim(0, max(m + sd for m, sd in zip(meds, sds)) * 1.15 if meds else 1)
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig, path); return path


_CSS = """
 body{font-family:'Segoe UI',system-ui,Arial,sans-serif;color:#1a1a1a;max-width:900px;
      margin:24px auto;padding:0 20px;line-height:1.5}
 h1{font-size:24px;margin:0 0 2px} h2{font-size:18px;margin:26px 0 8px;
    border-bottom:2px solid #eee;padding-bottom:4px}
 .sub{color:#666;font-size:13px;margin-bottom:14px}
 .summary{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
 .kpi{flex:1;min-width:150px;background:#f6f8fa;border:1px solid #e5e7eb;border-radius:10px;padding:10px 12px}
 .kpi .n{font-size:22px;font-weight:700} .kpi .l{font-size:12px;color:#555}
 table{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}
 th,td{border:1px solid #e2e2e2;padding:6px 10px;text-align:center} th{background:#f3f4f6}
 td.l,th.l{text-align:left}
 img{max-width:100%;border:1px solid #ddd;border-radius:6px}
 .fig{margin:10px 0} .cap{font-size:12px;color:#666;margin-top:3px}
 .note{background:#fff7e6;border:1px solid #ffe1a8;border-radius:8px;padding:10px 12px;font-size:13px}
 .warn{background:#fdecea;border:1px solid #f5c2c0;border-radius:8px;padding:10px 12px;font-size:13px;margin:8px 0}
 tr.chosen td{font-weight:700;background:#eef6ff}
 .cols{display:flex;gap:14px;flex-wrap:wrap} .cols>div{flex:1;min-width:280px}
 footer{color:#888;font-size:12px;margin-top:30px;border-top:1px solid #eee;padding-top:8px}
 @media print{body{margin:0} h2{page-break-after:avoid} .fig,table{page-break-inside:avoid}}
"""


_KIND_NL = {"similarity": "similarity (schaal+rotatie)", "affine": "affien", "tps": "thin-plate spline"}


def _px(v, nd=1):
    return "—" if v is None else f"{v:.{nd}f}"


def _registration_parts(r):
    """KPI, table rows, transform comparison, note and warning for the registration section.
    The headline error is the leave-one-out (LOO) error: the error at an anchor that was left
    out of the fit. The fit residual underestimates it (TPS always fits the anchors exactly)."""
    t = r["transform"]
    um = t.get("imm_um_per_px")
    loo, loo_max = t.get("loo_mean_px"), t.get("loo_max_px")
    if loo is not None:
        kpi = (f'<div class="kpi"><div class="n">{loo:.1f} px</div><div class="l">registratiefout '
               f'(leave-one-out, gem.{f" ≈ {loo * um:.0f} µm" if um else ""})</div></div>')
    else:
        kpi = (f'<div class="kpi"><div class="n">{t["residual_mean_px"]:.1f} px</div><div class="l">'
               f'fit-residu (te weinig punten voor leave-one-out)</div></div>')
    sel = "automatisch gekozen (laagste leave-one-out-fout)" if t.get("selection") == "auto" else "handmatig gekozen"
    rows = (f"<tr><td class='l'>Fout op weggelaten ankerpunt (LOO)</td><td>{_px(loo)} px gem. "
            f"(max {_px(loo_max)}){f' ≈ {loo * um:.0f} µm' if (loo is not None and um) else ''}</td></tr>"
            f"<tr><td class='l'>Fit-residu ankerpunten</td><td>{t['residual_mean_px']:.1f} px gem. "
            f"(max {t['residual_max_px']:.1f})</td></tr>")
    comp = t.get("comparison") or []
    comp_html = ""
    if comp:
        body = "".join(
            f"<tr class='{'chosen' if c.get('chosen') else ''}'><td class='l'>{_KIND_NL.get(c['kind'], c['kind'])}"
            f"{' (gekozen)' if c.get('chosen') else ''}</td><td>{_px(c['fit_mean_px'])}</td>"
            f"<td>{_px(c['loo_mean_px'])}</td><td>{_px(c['loo_max_px'])}</td></tr>" for c in comp)
        comp_html = (f"<table><tr><th class='l'>Transform ({sel})</th><th>fit-residu gem. (px)</th>"
                     f"<th>LOO gem. (px)</th><th>LOO max (px)</th></tr>{body}</table>")
    note = ("De registratie steunt op handmatige ankerpunten. De <b>leave-one-out-fout</b> (LOO) is de "
            "kwaliteitsmaat: per ankerpunt wordt de transform zonder dat punt gefit en gemeten hoe ver "
            "het voorspelde punt van het aangeklikte punt ligt. Het fit-residu onderschat de fout, vooral "
            "met weinig punten of een flexibele transform (TPS heeft altijd residu 0).")
    if um:
        note += f" Eén immuno-pixel ≈ {um:.1f} µm."
    rc = r.get("registration_check") or {}
    warn = ""
    if rc.get("warning"):
        warn = (f'<div class="warn"><b>Let op: registratiefout vergelijkbaar met de poriënafstand.</b> '
                f'De grootste leave-one-out-fout ({_px(rc.get("loo_max_px"))} px) is meer dan '
                f'{rc["limit_frac"]:.0%} van de immuno-poriënafstand ({_px(rc.get("imm_pore_spacing_px"))} px). '
                f'Een porie kan dan met zijn buur gematcht worden. Voeg goed verspreide ankerpunten toe.</div>')
    return kpi, rows, comp_html, note, warn


def _chance_text(r):
    """Real vs chance matching: how many shared pores would be expected by coincidence."""
    mc = r.get("match_chance") or {}
    if mc.get("chance_frac") is None:
        return ""
    sh = r["matching_fair_region"]["shared"]
    exp, exc = mc["expected_chance_shared"], mc["excess_shared"]
    reg = ""
    if mc.get("registration_loo_mean_px") is not None:
        reg = (f" Ter vergelijking: de match-straal is {mc['radius_px']} px, de registratiefout "
               f"(leave-one-out) {mc['registration_loo_mean_px']:.1f} px gem., max "
               f"{mc['registration_loo_max_px']:.1f} px.")
    body = (f"<b>Toevalsbaseline.</b> Poriën liggen in een bijna-regelmatig patroon, dus een "
            f"verkeerde maar nabije porie kan binnen de match-straal vallen. Daarom zijn de OCT-poriën "
            f"verschoven over {mc['shift_px']} px (≈{mc.get('shift_x_spacing', 3):g}× de poriënafstand) in "
            f"{mc['n_shifts']} richtingen en opnieuw gematcht. Dan matcht nog "
            f"<b>{100 * mc['chance_frac']:.0f}%</b> van de OCT-poriën, tegen "
            f"<b>{100 * mc['real_frac']:.0f}%</b> bij de echte uitlijning. Van de {sh} gedeelde poriën "
            f"zijn er dus ≈{exp:.0f} door toeval te verwachten; ≈<b>{exc:.0f}</b> liggen erboven.{reg}")
    cls = "warn" if exp > 0.5 * max(sh, 1) else "note"
    return f'<div class="{cls}" style="margin-top:8px">{body}</div>'


def _radius_text(r):
    """How the match radius was set (auto = most shared pores above chance)."""
    rs = r.get("match_radius_selection") or {}
    d = r["match_radius_detail"]
    fixed = (f"{d['base_frac_x_NN']} px [{d['match_frac']}× poriënafstand] + {d['margin_k_x_region']} px "
             f"halo-marge [{d['margin_k']}× regio-straal {d['median_region_radius_px']} px]")
    if rs.get("mode") == "auto":
        return (f"De straal (<b>{r['match_radius_px']} px</b> = {rs.get('chosen_x_spacing')}× de "
                f"immuno-poriënafstand) is <b>automatisch gekozen</b>: de straal met de meeste gedeelde "
                f"poriën <b>boven toeval</b> (zie de curve). De vaste formule ({fixed}) zou "
                f"{rs.get('fixed_formula_px')} px geven.")
    if rs.get("mode") == "manual":
        return f"De straal is handmatig op <b>{r['match_radius_px']} px</b> gezet."
    return f"De straal is <b>{r['match_radius_px']} px</b> = {fixed}."


def _fig_radius(out_dir, r):
    """Shared, expected-by-chance and above-chance pores versus match radius (auto mode)."""
    c = (r.get("match_radius_selection") or {}).get("candidates") or []
    if not c:
        return None
    fig, path = _fig(os.path.join(out_dir, "fig_radius.png"), 6.2, 3.2)
    ax = fig.add_subplot(111)
    x = [k["radius_px"] for k in c]
    ax.plot(x, [k["shared"] for k in c], color=SH_C, label="gedeeld")
    ax.plot(x, [k["expected_chance_shared"] for k in c], color="#888", ls="--", label="verwacht door toeval")
    ax.plot(x, [k["excess_shared"] for k in c], color="#0a3d62", lw=2.2, label="boven toeval")
    ax.axvline(r["match_radius_px"], color="#0a3d62", lw=1, ls=":")
    ax.text(r["match_radius_px"], ax.get_ylim()[1] * 0.97, f" gekozen {r['match_radius_px']} px",
            va="top", fontsize=8, color="#0a3d62")
    loo = (r.get("transform") or {}).get("loo_mean_px")
    if loo is not None:
        ax.axvspan(0, loo, color="#e0218a", alpha=0.08, lw=0)
        ax.text(loo / 2, ax.get_ylim()[1] * 0.97, "registratie-\nfout (LOO)", ha="center", va="top", fontsize=7, color="#a01060")
    ax.set_xlabel("match-straal (immuno px)"); ax.set_ylabel("poriën (eerlijk gebied)")
    ax.set_xlim(0, max(x)); ax.legend(fontsize=8, frameon=False, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig, path); return path


def _match_method_text(r):
    if r.get("match_method") == "matlab":
        return ("Poriën worden gematcht met de <b>MATLAB-methode</b> (OCT_FM): genormaliseerde "
                "<b>positie + oppervlakte</b> gecombineerd, bidirectionele nearest-neighbour met "
                f"gecombineerde-afstand drempel {r.get('match_thresh')}, plus een <b>positie-poort</b>: "
                f"paren verder uit elkaar dan de match-straal worden nooit gematcht. " + _radius_text(r))
    return "Poriën worden gematcht met <b>mutual nearest-neighbour</b>. " + _radius_text(r)


def _imm_detection_section(out_dir, r, img):
    d = r.get("imm_detection") or {}
    if not d.get("params"):
        return ""
    p = d["params"]
    rej = d.get("rejected") or {}
    opt = p.get("optimize", {})
    figs = ""
    for fn, cap in [("imm_optimized.png", "Geoptimaliseerde immuno-image (detectie draait hierop)."),
                    ("imm_rejected.png", "Behouden poriën (groen) vs. verworpen artefacten (rood/oranje).")]:
        fp = os.path.join(out_dir, fn)
        if os.path.exists(fp):
            figs += f'<div>{img(fp, cap)}</div>'
    rej_txt = ", ".join(f"{k}: {v}" for k, v in rej.items()) if rej else "geen"
    return f"""<h2>Immuno-annotatie (artefact-reductie)</h2>
<p>Immuno-poriën gedetecteerd als <b>regio's</b> (centroïde), niet als puntmaxima. Beeld eerst
geoptimaliseerd ({opt.get('method','?')}, bg-sigma {opt.get('bg_sigma','?')}, clip {opt.get('clip_pct','?')})
— detectie draait op dat beeld; CLAHE is alleen voor weergave. Geschatte poriediameter
{p.get('pore_diam_px','?')} px; grootte-band {p.get('min_area','?')}–{p.get('max_area','?')} px²,
circulariteit ≥ {p.get('circularity_thresh','?')}, solidity ≥ {p.get('solidity_thresh','?')},
eccentriciteit ≤ {p.get('max_eccentricity','?')}, samengesmolten blobs → <b>{p.get('merged_blobs','?')}</b>.
Verworpen artefacten: {rej_txt}. Details: <code>imm_rejected.csv</code>.</p>
<div class="cols">{figs}</div>"""


def _load_json(out_dir, name):
    p = os.path.join(out_dir, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _fig_sweep(out_dir, sw):
    """Pore count (and F1 when scored) versus threshold multiplier, one line per pore diameter."""
    rows = sw.get("rows") or []
    if not rows:
        return None
    has_f1 = any(k.get("f1") is not None for k in rows)
    fig, path = _fig(os.path.join(out_dir, "fig_sweep.png"), 9.0 if has_f1 else 5.6, 3.2)
    axes = [fig.add_subplot(1, 2 if has_f1 else 1, i + 1) for i in range(2 if has_f1 else 1)]
    key = "n_fair" if sw.get("has_fair_region") else "n_region"
    shades = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]   # Okabe-Ito
    marks = ["o", "s", "^", "D"]
    for i, f in enumerate(sorted({k["diam_factor"] for k in rows})):
        sub = sorted((k for k in rows if k["diam_factor"] == f), key=lambda k: k["thr_mult"])
        lab = f"poriediameter {sub[0]['pore_diam_px']:.0f} px"
        axes[0].plot([k["thr_mult"] for k in sub], [k[key] for k in sub], marker=marks[i % 4], ls="-", ms=4,
                     color=shades[i % 4], label=lab)
        if has_f1:
            axes[1].plot([k["thr_mult"] for k in sub], [k["f1"] for k in sub], marker=marks[i % 4], ls="-", ms=4,
                         color=shades[i % 4], label=lab)
    used = next((k for k in rows if k.get("used")), None)
    if used:
        axes[0].plot(used["thr_mult"], used[key], "o", ms=9, mfc="none", mec="#e0218a", mew=1.5)
        if has_f1:
            axes[1].plot(used["thr_mult"], used["f1"], "o", ms=9, mfc="none", mec="#e0218a", mew=1.5)
    axes[0].set_ylabel("immuno-poriën" + (" (eerlijk gebied)" if key == "n_fair" else " (detectiegebied)"))
    if has_f1:
        axes[1].set_ylabel("F1 t.o.v. grondwaarheid"); axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("drempel-vermenigvuldiger")
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].legend(fontsize=7, frameon=False)
    _finish(fig, path); return path


def _detection_quality_section(out_dir, img):
    """Stage 5 — detection scored against the hand annotation, and its sensitivity to settings."""
    sc = _load_json(out_dir, "detection_score.json")
    sw = _load_json(out_dir, "detection_sweep.json")
    if not sc and not sw:
        return ""
    now = detection_fingerprint(out_dir)
    stale = [n for n, d in (("score", sc), ("sweep", sw)) if d and d.get("fingerprint") != now]
    sc = None if "score" in stale else sc
    sw = None if "sweep" in stale else sw
    stale_html = (f'<div class="warn">De opgeslagen {" en ".join(stale)} hoort bij een eerdere '
                  f'immuno-detectie (andere instellingen of aantal poriën) en wordt daarom niet getoond. '
                  f'Draai <code>porepair {" / ".join(stale)}</code> opnieuw.</div>') if stale else ""
    pct = lambda v: "—" if v is None else f"{100 * v:.0f}%"
    parts = ["<h2>Detectiegevoeligheid (immuno)</h2>", stale_html]
    if sc:
        P = sc["pooled"]
        def row(label, p, total=False):
            b0, b1 = ("<b>", "</b>") if total else ("", "")
            rates = (pct(p["precision"]), pct(p["recall"]), _px(p["f1"], 3))
            return (f"<tr class='{'chosen' if total else ''}'><td class='l'>{b0}{label}{b1}</td>"
                    + "".join(f"<td>{p[k]}</td>" for k in ("n_gt", "n_det", "tp", "fp", "fn"))
                    + "".join(f"<td>{b0}{v}{b1}</td>" for v in rates) + "</tr>")
        rows = "".join(row(f"patch {i + 1} ({p['rect'][2] - p['rect'][0]:.0f}×{p['rect'][3] - p['rect'][1]:.0f} px)", p)
                       for i, p in enumerate(sc["patches"])) + row("totaal", P, total=True)
        ratio = P.get("count_ratio")
        ratio_txt = (f" De detector telt in de patches <b>{100 * ratio:.0f}%</b> van het handmatig getelde aantal."
                     if ratio is not None else "")
        parts.append(f"""<p>De immuno-detectie (<code>{sc['detections']}</code>, drempel ×{sc.get('thr_mult', '?')},
poriediameter {sc.get('pore_diam_px', '?')} px) is vergeleken met een handmatige annotatie
(<code>{sc['gt']}</code>): in elke patch is elke porie aangeklikt{' zonder de detecties te zien' if sc.get('gt_blind', True) else ' — <b>let op</b>: de detecties waren tijdens het annoteren zichtbaar, wat de annotatie richting de detector kan sturen'}. Een
detectie telt als treffer als ze binnen {sc['tol_px']} px (½ poriediameter) van een geannoteerde porie
ligt, één-op-één. <b>Precisie</b> = deel van de detecties dat een echte porie is; <b>recall</b> = deel van
de echte poriën dat gevonden is.{ratio_txt}</p>
<table><tr><th class="l">Patch</th><th>hand</th><th>detector</th><th>treffers</th><th>vals pos.</th>
<th>gemist</th><th>precisie</th><th>recall</th><th>F1</th></tr>{rows}</table>""")
    if sw:
        f_sw = _fig_sweep(out_dir, sw)
        rows = sw.get("rows") or []
        cnt = [k["n_fair"] if sw.get("has_fair_region") else k["n_region"] for k in rows]
        best = sw.get("best_f1")
        best_txt = (f" Hoogste F1: <b>{best['f1']}</b> bij drempel ×{best['thr_mult']} en poriediameter "
                    f"{best['pore_diam_px']:.0f} px (gebruikt: ×{sw['base']['thr_mult']}, "
                    f"{sw['base']['pore_diam_px']:.0f} px).") if best else ""
        parts.append(f"""<p>Gevoeligheid voor de instellingen: de detectie is opnieuw gedraaid voor
{len({k['thr_mult'] for k in rows})} drempels × {len({k['diam_factor'] for k in rows})} poriediameters
(overige instellingen als gebruikt). Het aantal immuno-poriën{' in het eerlijke gebied' if sw.get('has_fair_region') else ''}
varieert daarbij van <b>{min(cnt)}</b> tot <b>{max(cnt)}</b>.{best_txt} Omcirkeld = de gebruikte instelling.
Details: <code>detection_sweep.csv</code>.</p>
{img(f_sw, 'Aantal immuno-poriën' + (' en F1' if best else '') + ' per drempel en poriediameter.') if f_sw else ''}""")
    return "\n".join(parts)


def _wi5_section(out_dir, r, img):
    nm = r.get("numbered_maps") or {}
    matched = nm.get("matched")
    conv = r.get("nn_angle_convention", "")
    fig = ""
    if matched and os.path.exists(os.path.join(out_dir, matched)):
        fig = img(os.path.join(out_dir, matched),
                  "Gematchte poriën genummerd (immuno-frame); grijze lijn = dichtstbijzijnde buur.")
    return f"""<h2>Genummerde poriën-kaarten &amp; nearest-neighbour tabel</h2>
<p>Per porie is een nearest-neighbour tabel opgeslagen met kolommen
<b>Porie_ID, Coordinates, Nearest_neighbour_ID, Distance_neighbour, Angle_neighbour</b>
(afstand in µm, hoek in graden — {conv}). Bestanden: <code>oct_nn.csv</code>,
<code>imm_nn.csv</code>, <code>matched_nn.csv</code>; genummerde kaarten:
<code>oct_pores_numbered.png</code>, <code>imm_pores_numbered.png</code>, <code>matched_numbered.png</code>.</p>
{fig}"""


def _oct_settings_text(r):
    s = r.get("oct_detection") or {}
    if not s:
        return ""
    src = (f"afgeleid van de gemeten ridge-periode ({s['ridge_period_px']:.0f} px)"
           if s.get("from_ridge_period") else s.get("tophat_source", "?"))
    return (f"OCT top-hat {s.get('tophat')} px, minimale porie-afstand {s.get('min_dist')} px — {src}"
            + (f"; drempel {s['thr']}" if s.get("thr") is not None else "") + ".")


def _ipd_row(label, d, bold=False):
    if not d:
        return f"<tr><td class='l'>{label}</td><td colspan='4'>n.v.t.</td></tr>"
    b0, b1 = ("<b>", "</b>") if bold else ("", "")
    return (f"<tr><td class='l'>{label}</td><td>{b0}{d['median']:.0f}{b1}</td><td>{d['mean']:.0f}</td>"
            f"<td>{d['sd']:.0f}</td><td>{d['n']}</td></tr>")


def _stat(d, unit="µm"):
    if not d:
        return "n.v.t."
    return f"{d['median']:.0f} {unit} (mediaan) · gem {d['mean']:.0f} · sd {d['sd']:.0f} · n={d['n']}"


def build(out_dir, r, date_str=""):
    csv_path = os.path.join(out_dir, "matched_pairs.csv")
    f_counts = _fig_counts(out_dir, r)
    f_match = _fig_match(out_dir, r)
    f_radius = _fig_radius(out_dir, r)
    f_ipd = _fig_ipd(out_dir, r, csv_path)

    oct_name = os.path.basename(r["images"]["oct"])
    imm_name = os.path.basename(r["images"]["imm"])
    t = r["transform"]
    cf, ff = r["counts_full_roi"], r["counts_fair_region"]
    mf = r["matching_fair_region"]
    ipd = r["interpore_distance_um"]
    cal = r["calibration_um_per_px"]
    sens = r["match_radius_sensitivity"]
    fip = r.get("interpore_distance_fair_um") or {}
    reg_kpi, reg_rows, reg_comp, reg_note, reg_warn = _registration_parts(r)
    fr = r.get("fair_region") or {"mm2": float("nan"), "pct_of_aoi": r["roi_covered_by_print_pct"]}
    dfr = r.get("density_fair_per_mm2") or {}

    def img(path, cap):
        alt = _html.escape(re.sub(r"<[^>]+>", "", cap), quote=True)
        return f'<div class="fig"><img src="{_b64_scaled(path)}" alt="{alt}"><div class="cap">{cap}</div></div>'

    sens_rows = "".join(
        f"<tr class='{'chosen' if v.get('used') else ''}'><td>{v.get('radius_px', '—')} px "
        f"({v.get('factor', k)}×{', gebruikt' if v.get('used') else ''})</td><td>{v['shared']}</td>"
        f"<td>{_px(v.get('expected_chance_shared'), 0)}</td><td>{_px(v.get('excess_shared'), 0)}</td>"
        f"<td>{v['oct_only']}</td><td>{v['imm_only']}</td></tr>"
        for k, v in sens.items())
    chance_html = _chance_text(r)
    mc = r.get("match_chance") or {}

    html = f"""<!doctype html><html lang="nl"><head><meta charset="utf-8">
<title>Poriën-analyse rapport</title><style>{_CSS}</style></head><body>
<h1>Poriën-analyse — OCT ↔ immunolabel</h1>
<div class="sub">OCT: <b>{oct_name}</b> &nbsp;·&nbsp; immunolabel: <b>{imm_name}</b> &nbsp;·&nbsp; {date_str}</div>

<div class="summary">
  <div class="kpi"><div class="n">{ff['oct']} / {ff['imm']}</div><div class="l">poriën in het eerlijke gebied (OCT / immuno)</div></div>
  <div class="kpi"><div class="n">{mf['shared']}</div><div class="l">gedeelde (gematchte) poriën{f" — ≈{mc['excess_shared']:.0f} boven toeval (≈{mc['expected_chance_shared']:.0f} toeval)" if mc.get('expected_chance_shared') is not None else ''}</div></div>
  <div class="kpi"><div class="n">{_px((fip.get('oct') or {}).get('median'), 0)} µm</div><div class="l">interporie-afstand (OCT, alle poriën in het eerlijke gebied)</div></div>
  {reg_kpi}
</div>

<h2>Registratie</h2>
{reg_warn}
<div class="cols">
 <div>{img(os.path.join(out_dir,'overlay.png'), 'OCT (magenta) over immunolabel (groen). Gele/cyaan stippen = ankerpunten.')}</div>
 <div>
  <table>
   <tr><th class="l">Transform</th><td>{t['kind']}{' + poriën-verfijning' if t.get('refined_with_pores') else ''}</td></tr>
   {reg_rows}
   {(f"<tr><td class='l'>Residu vóór→na verfijning</td><td>{t['residual_landmarks_only_px']:.1f} → {t['residual_after_refine_px']:.1f} px ({t['n_pore_pairs_used']} poriën-paren)</td></tr>") if t.get('refined_with_pores') else ""}
   <tr><td class="l">Schaal</td><td>{t['scale']:.3f} (OCT→immuno)</td></tr>
   <tr><td class="l">Rotatie</td><td>{t['rotation_deg']:.1f}°</td></tr>
   <tr><td class="l">As-hoek (90°=geen shear)</td><td>{t['axis_angle_deg']:.1f}°</td></tr>
   <tr><td class="l">Aantal ankerpunten</td><td>{t['n_points']}</td></tr>
   <tr><td class="l">Kalibratie</td><td>{cal['x']:.2f} × {cal['y']:.2f} µm/px (OCT {cal['oct_mm'][0]:.0f}×{cal['oct_mm'][1]:.0f} mm)</td></tr>
  </table>
  {reg_comp}
  <div class="note">{reg_note}</div>
 </div>
</div>

<h2>1 · Poriëntelling in de area of interest</h2>
<p>De <b>AOI</b> is de volledige OCT-beeldarea ({r['roi_mm2']:.1f} mm²); via de registratie wordt
dezelfde area in het immunolabel-beeld aangehouden. Het <b>eerlijke gebied</b> is het deel van de AOI
waar het immunolabel-beeld afdruk-signaal heeft ({fr['mm2']:.1f} mm², {fr['pct_of_aoi']}% van de AOI):
alleen daar kunnen beide methodes een porie zien. Buiten het eerlijke gebied is elke OCT-porie per
definitie "alleen-OCT".</p>
<div class="cols">
 <div>
  <table>
   <tr><th class="l">Gebied</th><th>OCT</th><th>immunolabel</th></tr>
   <tr><td class="l">AOI ({r['roi_mm2']:.1f} mm²)</td><td>{cf['oct']}</td><td>{cf['imm']}</td></tr>
   <tr><td class="l">eerlijk gebied — AOI ∩ immuno-signaal ({fr['mm2']:.1f} mm²)</td><td>{ff['oct']}</td><td>{ff['imm']}</td></tr>
   <tr><td class="l">dichtheid AOI (/mm²)</td><td>{r['density_per_mm2']['oct']}</td><td>{r['density_per_mm2']['imm']}</td></tr>
   <tr><td class="l">dichtheid eerlijk gebied (/mm²)</td><td>{dfr.get('oct', '—')}</td><td>{dfr.get('imm', '—')}</td></tr>
  </table>
 </div>
 <div>{img(f_counts, 'Poriëntelling per modaliteit.')}</div>
</div>
{('<div class="cols"><div>' + img(os.path.join(out_dir,'overlay.png'), 'Volledige AOI (OCT-area).') + '</div><div>' + img(os.path.join(out_dir,'overlay_aoi.png'), 'Alleen het eerlijke gebied (AOI ∩ immuno-signaal); daarbuiten gedimd.') + '</div></div>') if os.path.exists(os.path.join(out_dir,'overlay_aoi.png')) else ''}

<h2>2 · Matching van poriën</h2>
<p>{_match_method_text(r)}
Klassen: <b>gedeeld</b> (zelfde positie in beide), <b>alleen OCT</b>, <b>alleen immunolabel</b>.
Cijfers voor het eerlijke gebied.</p>
<div class="cols">
 <div>{img(os.path.join(out_dir,'analysis.png'), 'Ruimtelijke matching-kaart: groen=gedeeld, magenta=alleen-OCT, geel=alleen-immuno. Oranje=AOI, blauw=eerlijk gebied.')}</div>
 <div>
  {img(f_match, 'Verdeling gedeeld / alleen-OCT / alleen-immuno.')}
  {img(f_radius, 'Gedeelde poriën, verwacht door toeval en boven toeval, per match-straal. De gekozen straal heeft de meeste poriën boven toeval.') if f_radius else ''}
  <table>
   <tr><th class="l">{'Positie-poort (drempel × factor)' if r.get('match_method')=='matlab' else 'Match-straal'}</th><th>gedeeld</th><th>verwacht door toeval</th><th>boven toeval</th><th>alleen OCT</th><th>alleen immuno</th></tr>
   {sens_rows}
  </table>
  <div class="cap">Gevoeligheid rond de gebruikte straal (eerlijk gebied). "Verwacht door toeval" = de
   toevalsbaseline (zie hieronder) bij die straal.</div>
  {chance_html}
  <p style="font-size:13px">Positie-overeenkomst van gematchte paren: <b>{_stat(r['matched_pair_agreement_um'])}</b>.</p>
 </div>
</div>

<h2>3 · Interporie-afstand</h2>
<p>Nearest-neighbour afstand tussen poriën (in µm, via de OCT-kalibratie), over <b>alle poriën in het
eerlijke gebied</b>, per methode. OCT detecteert de meeste poriën en is daarom de <b>beste schatting</b>;
immuno mist poriën, waardoor de afstand hoger uitvalt. Poriën die dichter bij de rand van het gebied
liggen dan bij hun buur zijn weggelaten (hun echte buur kan buiten het gebied liggen); de overige
zijn gewogen volgens Hanisch, zodat dat weglaten de afstand niet naar beneden trekt.</p>
<div class="cols">
 <div>
  <table>
   <tr><th class="l">Set</th><th>mediaan</th><th>gem.</th><th>sd</th><th>n</th></tr>
   {_ipd_row('<b>OCT — alle poriën, eerlijk gebied</b> (beste schatting)', fip.get('oct'), bold=True)}
   {_ipd_row('immuno — alle poriën, eerlijk gebied', fip.get('imm'))}
   <tr><td class="l" colspan="5" style="color:#666;font-size:12px">Rand-correctie: {fip.get('n_excluded_edge', {}).get('oct', '—')} van {fip.get('n_in_region', {}).get('oct', '—')} OCT- en
     {fip.get('n_excluded_edge', {}).get('imm', '—')} van {fip.get('n_in_region', {}).get('imm', '—')} immuno-poriën weggelaten.</td></tr>
   <tr><th class="l" colspan="5">Context</th></tr>
   {_ipd_row('alle AOI-poriën — OCT (zonder rand-correctie)', ipd.get('all_oct'))}
   {_ipd_row('alle AOI-poriën — immuno (zonder rand-correctie)', ipd.get('all_imm'))}
   {_ipd_row('gematchte poriën — OCT (naar boven vertekend)', ipd.get('matched_oct'))}
   {_ipd_row('gematchte poriën — immuno (naar boven vertekend)', ipd.get('matched_imm'))}
  </table>
  <div class="cap">Waarden in µm. De afstand binnen de <b>gematchte</b> subset is naar boven vertekend: die
   subset is ijler (niet elke porie is gematcht), dus de dichtstbijzijnde gematchte buur ligt verder weg.</div>
  <p style="font-size:13px">Positie-overeenkomst van gematchte paren (OCT ↔ immuno): <b>{_stat(r['matched_pair_agreement_um'])}</b>.</p>
 </div>
 <div>{img(f_ipd, 'Interporie-afstand (mediaan ± sd).')}</div>
</div>

{_wi5_section(out_dir, r, img)}

{_imm_detection_section(out_dir, r, img)}

{_detection_quality_section(out_dir, img)}

<h2>Methode &amp; kanttekeningen</h2>
<ul style="font-size:13px">
 <li>Detectie: white-tophat + lokale maxima (OCT grijswaarden; immuno rood kanaal, afdruk-mask).
     {_oct_settings_text(r)}</li>
 <li>Registratie: {t['n_points']} handmatige ankerpunten → {_KIND_NL.get(t['kind'], t['kind'])} transform (OCT→immuno){', automatisch gekozen op laagste leave-one-out-fout' if t.get('selection') == 'auto' else ''}.</li>
 <li>Fysieke maten uit de OCT-kalibratie ({cal['oct_mm'][0]:.0f}×{cal['oct_mm'][1]:.0f} mm).</li>
 <li>Het OCT/immuno-telverschil is deels detectiegevoeligheid (immuno-signaal is dimmer/onvollediger);
     de immuno-telling is een <b>ondergrens</b>. "Alleen-immuno" kan echte poriën óf labelruis zijn.</li>
 <li>De interporie-afstand wordt over álle poriën in het eerlijke gebied bepaald (met rand-correctie);
     die van gematchte poriën ligt hoger omdat de gematchte set ijler is en staat alleen als context.</li>
</ul>

<footer>Gegenereerd door porepair · bestanden: report.html · RESULTS.md · results.json · matched_pairs.csv · overlay.png · analysis.png</footer>
</body></html>"""
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path
