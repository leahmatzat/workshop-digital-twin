"""Builds the Catch & Respond progress report (report/index.html) from report/state.json.

Every stage of the build writes its results into state.json with set_section(); this script
turns that into one page. Blocks: table, img, list, text, timeline, bars.
"""
import html, json, os, datetime

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(PACK, "report")
STATE = os.path.join(REPORT, "state.json")

STAGES = ["Setup", "Camera regions", "Twin reference", "Separation report",
          "Watcher", "Training scorecard", "Test calls", "Live round"]


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"headline": "", "stage": 0, "sections": {}, "log": []}


def save_state(s):
    os.makedirs(REPORT, exist_ok=True)
    json.dump(s, open(STATE, "w"), indent=1)


def set_section(key, title, lead, blocks, stage=None, headline=None, log=None, order=None):
    s = load_state()
    s["sections"][key] = {"title": title, "lead": lead, "blocks": blocks,
                          "order": order if order is not None else len(s["sections"])}
    if stage is not None:
        s["stage"] = stage
    if headline:
        s["headline"] = headline
    if log:
        s["log"].insert(0, {"t": datetime.datetime.now().strftime("%d %b %H:%M"), "msg": log})
    save_state(s)
    build()


e = lambda x: html.escape("" if x is None else str(x))


def cell(v):
    if isinstance(v, dict):  # {"v": text, "tone": good|bad|warn|muted}
        return f'<span class="tone-{e(v.get("tone",""))}">{e(v.get("v"))}</span>'
    return e(v)


def block(b):
    t = b["type"]
    if t == "text":
        return f'<p class="txt">{e(b["text"])}</p>'
    if t == "list":
        return '<ul class="lst">' + "".join(f"<li>{e(i)}</li>" for i in b["items"]) + "</ul>"
    if t == "table":
        num = set(b.get("numeric", []))
        head = "".join(f'<th class="{"n" if i in num else ""}">{e(c)}</th>' for i, c in enumerate(b["columns"]))
        rows = "".join("<tr>" + "".join(f'<td class="{"n" if i in num else ""}">{cell(v)}</td>' for i, v in enumerate(r)) + "</tr>"
                       for r in b["rows"])
        cap = f'<p class="cap">{e(b["caption"])}</p>' if b.get("caption") else ""
        cls = "stack" if not num else "scroll-t"
        return f'<div class="scroll"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>{cap}'
    if t == "img":
        return f'<figure class="shot"><img src="{e(b["src"])}" alt="{e(b.get("caption",""))}" loading="lazy"><figcaption>{e(b.get("caption",""))}</figcaption></figure>'
    if t == "imgs":
        return '<div class="grid">' + "".join(block({"type": "img", **i}) for i in b["items"]) + "</div>"
    if t == "timeline":
        total = b["total"]
        segs = "".join(
            f'<div class="seg s{i % 4}" style="left:{100*p["t0"]/total:.2f}%;width:{100*(p["t1"]-p["t0"])/total:.2f}%" title="{e(p["name"])}"><span>{e(p["name"])}</span></div>'
            for i, p in enumerate(b["phases"]))
        marks = "".join(f'<div class="mark" style="left:{100*m["t"]/total:.2f}%"><span>{e(m["name"])}</span></div>' for m in b.get("marks", []))
        ticks = "".join(f'<div class="tick" style="left:{100*x/total:.2f}%">{x}s</div>' for x in range(0, int(total) + 1, 60))
        return f'<div class="tl"><div class="lane">{segs}</div><div class="marks">{marks}</div><div class="ticks">{ticks}</div></div>'
    if t == "lines":   # certainty over run time: series of (t, p) steps, with Warn/Alarm guides
        W, H, L, B = 760, 230, 34, 26
        xmax = b["xmax"]
        X = lambda x: L + (W - L - 8) * x / xmax
        Y = lambda p: 8 + (H - B - 8) * (1 - p)
        cols = ["var(--claret)", "var(--teal)", "var(--amber)", "#5f6f8a", "#7b4a62", "#3f8f96", "var(--mute)", "#b0476b"]
        g = []
        for p, name in ((0.9, "alarm 0.9"), (0.6, "warn 0.6")):
            g.append(f'<line x1="{L}" x2="{W-8}" y1="{Y(p):.1f}" y2="{Y(p):.1f}" stroke="var(--ink)" stroke-dasharray="4 4" stroke-width="1"/>'
                     f'<text x="{W-10}" y="{Y(p)-4:.1f}" text-anchor="end" font-size="11" fill="var(--mute)">{name}</text>')
        for x in range(0, int(xmax) + 1, 60):
            g.append(f'<text x="{X(x):.1f}" y="{H-8}" text-anchor="middle" font-size="11" fill="var(--mute)">{x}s</text>')
        g.append(f'<text x="{L-6}" y="{Y(1)+4:.1f}" text-anchor="end" font-size="11" fill="var(--mute)">1</text><text x="{L-6}" y="{Y(0)+4:.1f}" text-anchor="end" font-size="11" fill="var(--mute)">0</text>')
        leg = []
        for i, s in enumerate(b["series"]):
            pts = [(0, s.get("p0", 0.12))] + s["points"]
            d = f"M{X(pts[0][0]):.1f},{Y(pts[0][1]):.1f}" + "".join(f" H{X(t):.1f} V{Y(p):.1f}" for t, p in pts[1:]) + f" H{X(xmax):.1f}"
            c = cols[i % len(cols)]
            g.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2.2"/>')
            leg.append(f'<span><i style="background:{c}"></i>{e(s["name"])}</span>')
        cap = f'<p class="cap">{e(b["caption"])}</p>' if b.get("caption") else ""
        return (f'<div class="chart"><svg viewBox="0 0 {W} {H}" role="img" aria-label="{e(b.get("caption",""))}">{"".join(g)}</svg>'
                f'<div class="legend">{"".join(leg)}</div></div>{cap}')
    if t == "bars":
        mx = max([abs(r[1]) for r in b["rows"]] + [b.get("threshold") or 0, 1e-9])
        thr = b.get("threshold")
        out = []
        for lab, v, *rest in b["rows"]:
            tone = rest[0] if rest else ("bad" if thr and v >= thr else "")
            out.append(f'<div class="bar"><span class="bl">{e(lab)}</span><span class="bt"><i class="tone-bg-{e(tone)}" style="width:{100*abs(v)/mx:.1f}%"></i>'
                       + (f'<b style="left:{100*thr/mx:.1f}%"></b>' if thr else "") + f'</span><span class="bv">{v:.1f}</span></div>')
        cap = f'<p class="cap">{e(b["caption"])}</p>' if b.get("caption") else ""
        return '<div class="bars">' + "".join(out) + "</div>" + cap
    return ""


CSS = """
/* VOICE: a lab notebook kept by a newspaper graphics desk: finding first, evidence beneath.
   IDEA: a run sheet that fills in as the watcher is built, stage by stage.
   PICTURE: the stage strip plus the robot's own camera frames with regions drawn on.
   COLOUR and TYPE: pale pink ground, ink, teal for ok, claret for faults; Libre Franklin.
   LAYOUT: one column up to 1100px, sections as bands, tables scroll on phones. */
:root{color-scheme:light dark;--bg:light-dark(#ffe3dc,#1c1512);--card:light-dark(#fff6f2,#261d19);--ink:light-dark(#1a1817,#f3e9e4);
--mute:light-dark(#6b5f5a,#b3a49c);--line:light-dark(#efc9bd,#3d2f29);--teal:light-dark(#0d7680,#4fb8c0);--claret:light-dark(#990f3d,#ff6f97);--amber:light-dark(#9a6200,#f0b04a)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Libre Franklin",system-ui,sans-serif;overflow-x:clip}
.band{padding:clamp(24px,4vw,52px) max(5vw,16px);max-width:1180px;margin:0 auto}
h1{font-weight:800;font-size:clamp(30px,4.6vw,48px);line-height:1.05;margin:0 0 10px;text-wrap:balance}
h2{font-weight:800;font-size:clamp(22px,2.6vw,30px);line-height:1.1;margin:0 0 6px;text-wrap:balance}
.lead{color:var(--mute);max-width:70ch;margin:0 0 18px}.headline{font-size:clamp(18px,2vw,22px);max-width:62ch;margin:0}
.stages{display:flex;flex-wrap:wrap;gap:6px;margin:22px 0 0;padding:0;list-style:none}
.stages li{padding:7px 12px;border-radius:999px;border:1px solid var(--line);font-size:14px;color:var(--mute)}
.stages li.done{background:var(--teal);border-color:var(--teal);color:#fff}.stages li.now{border:2px solid var(--claret);color:var(--ink);font-weight:700}
section{border-top:2px solid var(--ink)}
table{border-collapse:collapse;width:100%;font-size:14px;background:var(--card)}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:700;font-size:13px;color:var(--mute)}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.scroll{overflow-x:auto;margin:10px 0}.cap{font-size:13px;color:var(--mute);margin:4px 0 16px}
.tone-good{color:var(--teal);font-weight:700}.tone-bad{color:var(--claret);font-weight:700}.tone-warn{color:var(--amber);font-weight:700}.tone-muted{color:var(--mute)}
.txt{max-width:72ch}.lst{max-width:76ch;padding-left:20px}.lst li{margin:4px 0}
.shot{margin:12px 0}.shot img{width:100%;height:auto;display:block;border-radius:4px;border:1px solid var(--line)}figcaption{font-size:13px;color:var(--mute);margin-top:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}
.tl{position:relative;margin:16px 0 8px}.lane{position:relative;height:54px;background:var(--card);border:1px solid var(--line)}
.seg{position:absolute;top:0;bottom:0;border-right:1px solid var(--bg);overflow:hidden;font-size:12px;color:#fff;padding:4px 5px;line-height:1.2}
.s0{background:var(--teal)}.s1{background:#3f8f96}.s2{background:#5f6f8a}.s3{background:#7b4a62}
.marks{position:relative;height:40px}.mark{position:absolute;top:0;border-left:2px solid var(--claret);height:12px}.mark span{position:absolute;top:12px;left:-4px;font-size:11px;white-space:nowrap;color:var(--claret)}
.mark:nth-child(even) span{top:24px}
.ticks{position:relative;height:18px;font-size:11px;color:var(--mute)}.tick{position:absolute;transform:translateX(-50%)}
.bars{background:var(--card);border:1px solid var(--line);padding:10px 12px;margin:10px 0}.bar{display:grid;grid-template-columns:minmax(0,15em) minmax(0,1fr) 3.5em;gap:10px;align-items:center;font-size:13px;margin:3px 0}
.bt{position:relative;height:12px;background:light-dark(#f6d9d0,#33261f)}.bt i{position:absolute;inset:0 auto 0 0;background:var(--teal)}.bt i.tone-bg-bad{background:var(--claret)}.bt i.tone-bg-warn{background:var(--amber)}
.bt b{position:absolute;top:-3px;bottom:-3px;border-left:2px dashed var(--ink)}.bv{text-align:right;font-variant-numeric:tabular-nums}
.log{font-size:14px;color:var(--mute);padding-left:0;list-style:none}.log li{margin:3px 0}.log b{color:var(--ink);font-weight:600;margin-right:8px}
.chart{background:var(--card);border:1px solid var(--line);padding:10px;margin:10px 0}.chart svg{width:100%;height:auto;display:block}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;margin-top:6px}.legend i{display:inline-block;width:14px;height:3px;margin-right:6px;vertical-align:middle}
.toc{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:14px;margin-top:14px}.toc a{color:var(--ink)}
@media(max-width:600px){table{font-size:13px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px}.stack td{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em;text-align:start}.stack td::before{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;white-space:normal;color:var(--mute)}.stack td:empty{display:none}
.bar{grid-template-columns:minmax(0,1fr) 3.5em}.bl{grid-column:1/-1}.seg span{display:none}}
"""


def build():
    s = load_state()
    secs = sorted(s["sections"].items(), key=lambda kv: kv[1]["order"])
    st = s.get("stage", 0)
    stages = "".join(f'<li class="{"done" if i < st else "now" if i == st else ""}">{e(n)}</li>' for i, n in enumerate(STAGES))
    toc = "".join(f'<a href="#{e(k)}">{e(v["title"])}</a>' for k, v in secs)
    body = "".join(
        f'<section id="{e(k)}"><div class="band"><h2>{e(v["title"])}</h2><p class="lead">{e(v["lead"])}</p>'
        + "".join(block(b) for b in v["blocks"]) + "</div></section>" for k, v in secs)
    log = "".join(f'<li><b>{e(x["t"])}</b>{e(x["msg"])}</li>' for x in s["log"][:20])
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flex Run Watcher</title><link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Libre+Franklin:wght@400;600;700;800&display=swap" rel="stylesheet"><style>{CSS}</style>
<script>new MutationObserver(()=>{{for(const c of document.querySelectorAll('.stack td:not([data-l])')){{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}}}).observe(document,{{childList:true,subtree:true}})</script></head><body>
<header class="band"><h1>Catch &amp; Respond: Flex run watcher</h1><p class="headline">{e(s.get("headline"))}</p>
<ol class="stages">{stages}</ol><nav class="toc">{toc}</nav></header>
{body}
<section><div class="band"><h2>Build log</h2><ul class="log">{log}</ul></div></section>
</body></html>"""
    open(os.path.join(REPORT, "index.html"), "w").write(page)
    return os.path.join(REPORT, "index.html")


if __name__ == "__main__":
    print(build())
