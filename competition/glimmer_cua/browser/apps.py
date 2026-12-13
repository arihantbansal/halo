"""Offline desktop apps. The benchmark observes their live DOM through __BENCH_STATE__."""

import json
import random
from typing import Literal

App = Literal["sheet", "slider", "canvas", "toolbar"]

SLIDERS = {
    "volume": ("Master Volume", 0, 100, "%", "Output"),
    "monitor": ("Monitor Volume", 0, 100, "%", "Output"),
    "tempo": ("Project Tempo", 0, 250, " BPM", "Timing"),
    "preview-tempo": ("Preview Tempo", 0, 250, " BPM", "Timing"),
    "gain": ("Input Gain", -60, 12, " dB", "Signal"),
    "trim": ("Output Gain", -60, 12, " dB", "Signal"),
    "opacity": ("Overlay Opacity", 0, 100, "%", "Picture"),
    "mask-opacity": ("Mask Opacity", 0, 100, "%", "Picture"),
    "pan": ("Stereo Pan", -100, 100, "", "Signal"),
    "width": ("Stereo Width", 0, 100, "%", "Output"),
}

TOOLS = {
    "save": ("Save", "M4 3h13l4 4v13H3V3z M7 3v6h10V3 M7 20v-7h10v7"),
    "format": ("Format", "M4 5h16 M4 10h11 M4 15h16 M4 20h9"),
    "run": ("Run", "M7 4l14 8-14 8z"),
    "debug": (
        "Debug",
        "M8 9h8v7a4 4 0 0 1-8 0z M8 9a4 4 0 0 1 8 0 M9 6 7 3m8 3 2-3M4 11h4m8 0h4M4 16h4m8 0h4M12 10v10",
    ),
    "split": ("Split Pane", "M3 5h18v14H3z M12 5v14"),
    "diff": (
        "Git Diff",
        "M6 6v12m0-5c7 0 12-1 12-7 M6 2a2 2 0 1 0 0 4 2 2 0 0 0 0-4 M6 18a2 2 0 1 0 0 4 2 2 0 0 0 0-4 M18 2a2 2 0 1 0 0 4 2 2 0 0 0 0-4",
    ),
    "export": ("Export", "M12 3v12m-4-8 4-4 4 4 M4 13v7h16v-7"),
    "settings": ("Settings", "M4 7h16M4 17h16 M8 4v6m8 4v6"),
    "delete": (
        "Delete Workspace",
        "M4 6h16M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7m4-7v7",
    ),
    "save-copy": ("Save Copy", "M4 3h13l4 4v13H3V3z M7 3v6h10V3 M7 20v-7h10v7"),
    "run-file": ("Run File", "M7 4l14 8-14 8z"),
    "split-terminal": ("Split Terminal", "M3 5h18v14H3z M12 5v14"),
    "export-log": ("Export Log", "M12 3v12m-4-8 4-4 4 4 M4 13v7h16v-7"),
    "delete-branch": (
        "Delete Branch",
        "M4 6h16M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7m4-7v7",
    ),
}

COMMON_CSS = """
*{box-sizing:border-box} body{margin:0;font:14px system-ui,sans-serif;user-select:none;overflow:hidden}
button,input{font:inherit} button{cursor:pointer} h1,h2,h3,p{margin:0} button:focus-visible,input:focus-visible{outline:2px solid #337fff;outline-offset:3px}
.top{height:61px;display:flex;align-items:center;gap:13px;padding:0 24px;border-bottom:1px solid var(--line);background:var(--panel)}
.brand{display:grid;place-items:center;border-radius:9px;width:31px;height:31px;background:var(--accent);color:white;font-weight:800;font-size:17px}
.product{font-weight:750;font-size:15px;white-space:nowrap}.crumb{color:var(--muted);border-left:1px solid var(--line);padding-left:14px}
.spacer{flex:1}.avatar{display:grid;place-items:center;width:29px;height:29px;border-radius:50%;background:var(--avatar);font-size:11px;font-weight:750}
.status{color:var(--muted);font-size:12px}.status::before{content:'';display:inline-block;width:7px;height:7px;background:#43b989;border-radius:50%;margin-right:7px}
.side{background:var(--panel);font-size:13px;padding:19px 13px;min-width:0}.side h2{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:7px 9px 12px}
.side p{padding:9px;border-radius:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.side .active{background:var(--active);font-weight:650}
.light{--bg:#f4f6fa;--panel:white;--line:#e1e6ef;--muted:#657389;--text:#17253a;--accent:#285bce;--avatar:#e2ebff;--active:#edf2ff}
.dark{--bg:#121720;--panel:#1a2230;--line:#2b3546;--muted:#a0aec3;--text:#edf2fb;--accent:#6b55de;--avatar:#384064;--active:#2a3550}
body{background:var(--bg);color:var(--text)} [data-bench]{touch-action:none}
"""

COMMON_JS = """
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const benchId = node => node?.closest('[data-bench]')?.dataset.bench ?? null;
const attempts = [];
const activeAttempts = new Map();
document.addEventListener('pointerdown', event => {
    const attempt = {target:benchId(event.target), x:event.clientX, y:event.clientY, travelX:0, up:null};
    attempts.push(attempt);
    activeAttempts.set(event.pointerId, attempt);
}, true);
document.addEventListener('pointermove', event => {
    const attempt = activeAttempts.get(event.pointerId);
    if (attempt) attempt.travelX = Math.max(attempt.travelX, Math.abs(event.clientX - attempt.x));
}, true);
document.addEventListener('pointerup', event => {
    const attempt = activeAttempts.get(event.pointerId);
    if (attempt) attempt.up = {x:event.clientX, y:event.clientY};
    activeAttempts.delete(event.pointerId);
}, true);
document.addEventListener('pointercancel', event => activeAttempts.delete(event.pointerId), true);
const box = node => {
    const {left, top, right, bottom} = node.getBoundingClientRect();
    return {left, top, right, bottom};
};
function report(read) {
    Object.defineProperty(window, '__BENCH_STATE__', {get: () => ({...read(), attempts:[...attempts]})});
}
function track(event, move, finish = () => {}) {
    const node = event.target;
    const pointer = event.pointerId;
    const listeners = new AbortController();
    node.setPointerCapture(pointer);
    node.addEventListener('pointermove', next => { if (next.pointerId === pointer) move(next); }, {signal:listeners.signal});
    node.addEventListener('lostpointercapture', () => listeners.abort(), {once:true, signal:listeners.signal});
    node.addEventListener('pointerup', end => {
        if (end.pointerId !== pointer) return;
        move(end);
        finish(end);
        listeners.abort();
    }, {signal:listeners.signal});
}
const underPointer = event => document.elementFromPoint(event.clientX, event.clientY);
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
"""


def _page(title: str, theme: str, shift: bool, content: str, css: str, script: str) -> str:
    layout = " shifted" if shift else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>{title}</title><style>{COMMON_CSS}{css}</style></head>
<body class="{theme}{layout}">{content}<script>{COMMON_JS}{script}</script></body></html>"""


def _top(mark: str, product: str, document: str, status: str) -> str:
    return f'<header class="top"><span class="brand">{mark}</span><span class="product">{product}</span><span class="crumb">{document}</span><span class="spacer"></span><span class="status">{status}</span><span class="avatar">JL</span></header>'


SHEET_CSS = """
body{--accent:#13795a;--active:#e0f4ea;--avatar:#d9f0e4}
.ribbon,.formula,.tabs{display:flex;align-items:center;gap:17px;background:white;border-bottom:1px solid var(--line);padding:0 18px;height:39px}
.ribbon span{font-size:13px;color:#354754}.ribbon b{font-size:15px}.ribbon i{height:20px;border-left:1px solid var(--line)}
.formula{height:36px;gap:13px;color:#617081;font-size:12px}.formula output{display:inline-block;width:90px;color:#145a47;font-weight:650}.formula i{font-size:17px;font-family:Georgia}
.sheet-workspace{height:calc(100vh - 176px);display:flex;overflow:hidden}.sheet-area{flex:1;min-width:0;overflow:auto;background:white;display:grid;align-content:start}
.shifted .sheet-workspace{flex-direction:row-reverse}.shifted .sheet-area{padding:13px 0 0 13px;background:#edf3f0}.sheet-workspace .side{width:179px;border-inline:1px solid var(--line);flex:none}
.shifted .sheet-workspace .side{width:223px}.grid{display:grid;width:max-content;background:white;grid-auto-flow:row;font-variant-numeric:tabular-nums}
.cell,.head{min-width:0;position:relative;border-right:1px solid #e0e6e5;border-bottom:1px solid #e0e6e5;padding:0 8px;display:flex;align-items:center;white-space:nowrap;overflow:hidden;font-size:12px}
.head{justify-content:center;overflow:visible;background:#f1f6f4;color:#3d5b52;font-weight:650}.row{justify-content:center}
.cell{cursor:cell;color:#233b34}.cell.numeric{justify-content:end}.cell.table-head{background:#e0f1e9;color:#165640;font-weight:750}.cell.selected{background:#d9f1e5;box-shadow:inset 0 0 0 1px #21996b;z-index:1}
.cell.unavailable{background:repeating-linear-gradient(-45deg,#f1f3f3,#f1f3f3 4px,#e9eded 4px,#e9eded 8px);cursor:default}
.col-grip,.row-grip{position:absolute;z-index:2}.col-grip{right:-4px;top:3px;bottom:3px;width:9px;cursor:col-resize}.row-grip{bottom:-4px;left:4px;right:4px;height:9px;cursor:row-resize}
.col-grip::after,.row-grip::after{content:'';position:absolute;background:#9db5aa;border-radius:2px}.col-grip::after{top:6px;bottom:6px;left:4px;width:2px}.row-grip::after{left:11px;right:11px;top:4px;height:2px}
.tabs{position:absolute;bottom:0;width:100%;height:40px;border-block:1px solid var(--line);font-size:12px;color:#657389}.tabs strong{color:#147758}.tabs .spacer{min-width:0}
"""

SHEET_JS = """
const grid = $('.grid');
function tracks() {
    grid.style.gridTemplateColumns = '45px ' + config.widths.map(value => value+'px').join(' ');
    grid.style.gridTemplateRows = '27px ' + config.heights.map(value => value+'px').join(' ');
}
tracks();
const cells = all('.cell[data-bench]');
function select(start, end) {
    const bounds = key => [+start.dataset[key], +end.dataset[key]].sort((a,b) => a-b);
    const [col1, col2] = bounds('col');
    const [row1, row2] = bounds('row');
    cells.forEach(cell => cell.classList.toggle('selected', cell.dataset.col >= col1 && cell.dataset.col <= col2 && cell.dataset.row >= row1 && cell.dataset.row <= row2));
    const address = (col, row) => `${'ABCDEFGH'[col]}${row}`;
    $('output').textContent = start === end ? address(col1, row1) : `${address(col1, row1)}:${address(col2, row2)}`;
    $('#sheet-value').textContent = start === end ? start.textContent : 'Selected range';
}
grid.addEventListener('pointerdown', event => {
    const grip = event.target.closest('.col-grip,.row-grip');
    if (grip) {
        const column = grip.classList.contains('col-grip');
        const values = column ? config.widths : config.heights;
        const axis = column ? 'clientX' : 'clientY';
        const index = +grip.dataset.index;
        const initial = values[index];
        track(event, next => {
            values[index] = clamp(initial + next[axis] - event[axis], column ? 52 : 18, column ? 270 : 100);
            tracks();
        });
    } else if (event.target.matches('.cell[data-bench]')) {
        const start = event.target;
        select(start, start);
        track(event, next => {
            const end = underPointer(next)?.closest('.cell[data-bench]');
            if (end) select(start, end);
        });
    }
});
report(() => ({
    gridBounds:box(grid),
    selected:all('.cell.selected').map(cell => cell.dataset.bench.slice(5)),
    selectedRange:$('output').value === '—' ? null : $('output').value,
    colWidths:Object.fromEntries(all('.head[data-column]').map(head => [head.dataset.column,head.getBoundingClientRect().width])),
    rowHeights:Object.fromEntries(all('.head[data-row]').map(head => [head.dataset.row,head.getBoundingClientRect().height]))
}));
"""


def _sheet(rng: random.Random, shift: bool, hidden: str | None) -> str:
    columns = "ABCDEFGH"
    widths = [rng.randrange(91, 107) for _ in columns]
    widths[0] += 19
    heights = [rng.randrange(25, 30) for _ in range(16)]
    config = json.dumps({"widths": widths, "heights": heights})
    headers = (
        "Workstream",
        "Owner",
        "Forecast",
        "Actual",
        "Variance",
        "Region",
        "Phase",
        "Budget",
    )
    projects = (
        "Discovery",
        "Migration",
        "Analytics",
        "Partnerships",
        "Onboarding",
        "Ops review",
        "Billing",
        "Design library",
    )
    owners = ("J. Lin", "R. Peters", "M. Khan", "T. Xu", "A. Li", "S. Bell")
    parts = ['<span class="head"></span>']
    for i, col in enumerate(columns):
        grip = (
            f'<span class="col-grip" data-bench="col:{col}" data-index="{i}"></span>' if hidden != f"col:{col}" else ""
        )
        parts.append(f'<span class="head" data-column="{col}">{col}{grip}</span>')
    for row in range(1, 17):
        grip = (
            f'<span class="row-grip" data-bench="row:{row}" data-index="{row - 1}"></span>'
            if hidden != f"row:{row}"
            else ""
        )
        parts.append(f'<span class="head row" data-row="{row}">{row}{grip}</span>')
        values = (
            projects[(row - 2) % len(projects)],
            rng.choice(owners),
            f"{rng.randrange(1200, 7800):,}",
            f"{rng.randrange(1200, 7800):,}",
            f"{rng.randrange(-12, 14):+d}%",
            rng.choice(("AMER", "EMEA", "APAC")),
            rng.choice(("Planning", "Active", "Closed")),
            f"${rng.randrange(8, 56)}k",
        )
        for i, (col, value) in enumerate(zip(columns, headers if row == 1 else values, strict=True)):
            key = f"cell:{col}{row}"
            css = " table-head" if row == 1 else " numeric" if i in (2, 3, 4, 7) else ""
            if key == hidden:
                parts.append('<span class="cell unavailable" aria-label="Unavailable"></span>')
            else:
                parts.append(
                    f'<span class="cell{css}" data-bench="{key}" data-col="{i}" data-row="{row}">{value}</span>'
                )
    content = (
        _top(
            "▦",
            "Spreadsheet Pro",
            "Operations  /  Quarterly forecast",
            "All changes saved",
        )
        + f"""
<div class="ribbon"><span>File</span><span>Edit</span><span>View</span><span>Insert</span><span>Format</span><span>Data</span><i></i><span>↶</span><span>↷</span><i></i><span>100%</span><span>Inter</span><span>11</span><b>B</b><em>I</em><span>▧</span></div>
<div class="formula"><output aria-label="Selection">—</output><i>ƒx</i><span id="sheet-value"></span></div>
<div class="sheet-workspace"><aside class="side"><h2>Workbook</h2><p class="active">▦ &nbsp; Quarterly forecast</p><p>▦ &nbsp; Actuals</p><p>▦ &nbsp; Assumptions</p><h2>Named ranges</h2><p>Forecast totals</p><p>Regional summary</p></aside>
<main class="sheet-area"><div class="grid" aria-label="Quarterly forecast">{"".join(parts)}</div></main></div>
<footer class="tabs"><span>＋</span><strong>Quarterly forecast</strong><span>Actuals</span><span>Assumptions</span><span class="spacer"></span><span>Grid view &nbsp; · &nbsp; 100%</span></footer>
"""
    )
    return _page(
        "Spreadsheet Pro",
        "light",
        shift,
        content,
        SHEET_CSS,
        f"const config = {config};\n{SHEET_JS}",
    )


SLIDER_CSS = """
body{--accent:#7864e7}.studio{display:flex;height:calc(100vh - 61px)}.studio .side{width:199px;flex:none;border-inline:1px solid var(--line)}
.shifted .studio{flex-direction:row-reverse}.shifted .studio .side{width:235px}
.mixer{flex:1;min-width:0;padding:30px clamp(22px,4vw,72px);max-width:1500px;margin:0 auto}.mixer h1{font-size:25px;letter-spacing:-.03em}
.mixer header{margin-bottom:23px;display:flex;align-items:center;justify-content:space-between}.mixer header p{font-size:12px;color:var(--muted);margin-top:4px}.transport{display:flex;gap:12px;align-items:center;font-variant-numeric:tabular-nums;background:#0e121b;padding:9px 13px;border:1px solid var(--line);border-radius:8px;color:#bcb0ff}
.channels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 15px}.channel{padding:13px 16px 11px;background:#1b2433;border:1px solid #303d51;border-radius:10px;min-width:0}
.channel label{font-weight:700;font-size:13px}.channel output{align-self:start;border:1px solid #35425a;border-radius:5px;background:#111824;color:#d6ccff;font:12px ui-monospace,monospace;padding:4px 7px;white-space:nowrap}.strip{display:flex;align-items:center;justify-content:space-between;gap:5px}
.channel small{display:block;color:#a9b7cc;margin-top:3px;font-size:10px;letter-spacing:.05em;text-transform:uppercase}
input[type=range]{appearance:none;display:block;margin:9px 0 3px;width:100%;height:18px;background:transparent;cursor:ew-resize}
input[type=range]::-webkit-slider-runnable-track{height:5px;border-radius:5px;background:linear-gradient(to right,#9d86ff var(--fill),#48556e var(--fill))}
input[type=range]::-webkit-slider-thumb{appearance:none;width:18px;height:18px;margin-top:-6.5px;background:#e2d9ff;border:3px solid #9a82fa;border-radius:50%;box-shadow:0 0 0 2px #1b2433}
.ticks{display:flex;justify-content:space-between;color:#9eabc1;font:10px ui-monospace,monospace;padding:0 5px}.ticks span::before{content:'';display:block;width:1px;height:4px;background:#687791;margin:0 auto 3px}
"""

SLIDER_JS = """
const sliders = all('input[type=range][data-bench]');
const initialThumbs = Object.fromEntries(sliders.map(input => {
    const {left, right, top, bottom} = box(input);
    const radius = (bottom - top) / 2;
    const fraction = (input.valueAsNumber - input.min) / (input.max - input.min);
    const x = left + radius + fraction * (right - left - 2 * radius);
    return [input.id, {left:x-radius, right:x+radius, top, bottom}];
}));
function refresh(input) {
    const output = input.closest('.channel').querySelector('output');
    output.value = `${input.value}${input.dataset.unit}`;
    input.style.setProperty('--fill', `${100 * (input.value - input.min) / (input.max - input.min)}%`);
}
sliders.forEach(input => { refresh(input); input.addEventListener('input', () => refresh(input)); });
report(() => ({
    sliders:Object.fromEntries(sliders.map(input => [input.id,input.valueAsNumber])),
    initialThumbs
}));
"""


def _slider(rng: random.Random, shift: bool, hidden: str | None) -> str:
    channels = []
    for name, (label, minimum, maximum, unit, group) in SLIDERS.items():
        value = rng.randint(minimum + 3, minimum + (maximum - minimum) // 3)
        slot = ' style="visibility:hidden"' if name == hidden else ""
        target = "disabled" if name == hidden else f'data-bench="{name}"'
        ticks = "".join(f"<span>{round(minimum + (maximum - minimum) * i / 4)}</span>" for i in range(5))
        channels.append(f"""<section class="channel"{slot}><div class="strip"><div><label for="{name}">{label}</label><small>{group}</small></div><output for="{name}"></output></div>
<input id="{name}" {target} type="range" min="{minimum}" max="{maximum}" value="{value}" data-unit="{unit}"><div class="ticks">{ticks}</div></section>""")
    if shift:
        channels = channels[4:] + channels[:4]
        channels = [channel for i in range(0, len(channels), 2) for channel in channels[i : i + 2][::-1]]
    content = (
        _top("≋", "Signal Studio", "Sessions  /  Nightline mix", "Audio engine online")
        + f"""
<div class="studio"><aside class="side"><h2>Session</h2><p>◫ &nbsp; Timeline</p><p class="active">◉ &nbsp; Mixer</p><p>◈ &nbsp; Plug-ins</p><p>▣ &nbsp; Media bin</p><h2>Output devices</h2><p>Studio monitors</p><p>Headphone bus</p><p>48 kHz · Stereo</p></aside>
<main class="mixer"><header><div><h1>Mix controls</h1><p>Nightline · Main session</p></div><div class="transport">▷ &nbsp; 00:01:24:08 &nbsp; ●</div></header><div class="channels">{"".join(channels)}</div></main></div>
"""
    )
    return _page("Signal Studio", "dark", shift, content, SLIDER_CSS, SLIDER_JS)


COLUMNS = ("Backlog", "In Progress", "Review", "Done")
SHAPES = {
    "story": "Story Card",
    "story-alt": "Summary Card",
    "crop": "Hero Crop Box",
    "crop-alt": "Thumbnail Crop Box",
}
CARDS = {
    "export-spec": ("Export Spec", 0, "Design", "JL"),
    "export-audit": ("Export Audit", 0, "Design", "MP"),
    "release-notes": ("Release Notes", 1, "Docs", "MR"),
    "release-draft": ("Release Draft", 1, "Docs", "SL"),
    "design-qa": ("Design QA", 2, "Review", "TK"),
    "cover-art": ("Cover Art", 3, "Design", "JL"),
}
CANVAS_CSS = """
body{--accent:#5a4cdf;--active:#eeebff;--avatar:#e6e0ff}.editor{height:calc(100vh - 61px);display:flex}.editor .side{width:167px;border-inline:1px solid var(--line);flex:none}
.editor>.inspector{width:190px}.shifted .editor{flex-direction:row-reverse}.shifted .editor>.inspector{display:none}.shifted .editor>.side{width:224px}
.workspace{flex:1;min-width:0;overflow:auto}.workspace h1,.workspace h2{font-size:15px;letter-spacing:-.018em}.board-heading,.slide-heading{display:flex;align-items:center;justify-content:space-between;margin-bottom:11px}
.workspace small,.subtle{color:var(--muted)}.slide{padding:14px 22px 15px;background:#e9edf4;border-bottom:1px solid #d9dfeb}.shifted .slide{padding-top:23px}
.artboard{height:310px;width:100%;max-width:774px;margin:auto;position:relative;isolation:isolate;overflow:hidden;background:#fff;box-shadow:0 1px 5px #172b4729}
.slide-kicker{position:absolute;top:20px;left:25px;color:#5745c7;letter-spacing:.13em;font-weight:790;font-size:10px}.slide-title{position:absolute;top:39px;left:25px;font-size:28px;font-weight:800;letter-spacing:-.055em}
.shape{position:absolute;border:1px solid #ac9ff2;border-radius:6px;background:#f1edff;padding:9px;color:#41348a;cursor:pointer;font-weight:740;font-size:12px;line-height:1.15}
.shape small{display:block;margin-top:5px;color:#5f5389;font-weight:500}.shape.crop{background:#e0f2f8;border-color:#74adc1;color:#154d69}.shape.crop small{color:#396780}
.shape.selected{outline:2px solid #6852e4;z-index:1}.grip{position:absolute;background:white;border:1px solid #6852e4;border-radius:2px;width:9px;height:9px;z-index:2}
.grip.corner{right:-5px;bottom:-5px;cursor:nwse-resize}.grip.edge{right:-5px;top:50%;margin-top:-5px;cursor:ew-resize}
.board{padding:14px 22px 22px}.columns{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}.lane{background:#ebeff6;border:1px solid #dee5f0;border-radius:8px;min-height:178px;padding:9px;position:relative}
.lane h3{font-size:12px;white-space:nowrap;margin:0 0 8px;display:flex;align-items:center;justify-content:space-between;gap:2px}.count{color:#53637e;background:#dce4f1;border-radius:10px;padding:1px 6px;font-size:10px}
.card{background:#fff;border:1px solid #dce3ef;border-radius:6px;padding:8px;margin-bottom:6px;cursor:grab;box-shadow:0 1px 2px #18283b12;font-size:12px;white-space:nowrap}
.card strong{display:block;overflow:hidden;text-overflow:ellipsis}.card small{display:inline-block;padding:2px 4px;margin-top:5px;border-radius:4px;background:#efedff;color:#5449a0}.card .initials{float:right;color:#61728d;padding:2px 0;margin-top:5px;font-size:9px}
.card.dragging{position:relative;z-index:3;pointer-events:none;cursor:grabbing;box-shadow:0 8px 16px #23176743}
"""

CANVAS_JS = """
function updateBoard() {
    all('.lane').forEach(lane => { lane.querySelector('.count').textContent = lane.querySelectorAll('.card[data-bench]').length; });
}
updateBoard();
const artboard = $('.artboard');
$('.workspace').addEventListener('pointerdown', event => {
    const grip = event.target.closest('.grip');
    const shape = event.target.closest('.shape');
    const card = event.target.closest('.card');
    if (shape) {
        all('.shape.selected').forEach(node => node.classList.remove('selected'));
        shape.classList.add('selected');
        $('#layer').textContent = shape.querySelector('strong').textContent;
    }
    if (grip) {
        const initial = shape.getBoundingClientRect();
        const bounds = artboard.getBoundingClientRect();
        const corner = grip.classList.contains('corner');
        track(event, next => {
            shape.style.width = `${clamp(initial.width + next.clientX - event.clientX, 72, bounds.right - initial.left - 5)}px`;
            if (corner) shape.style.height = `${clamp(initial.height + next.clientY - event.clientY, 36, bounds.bottom - initial.top - 5)}px`;
        });
    } else if (card) {
        card.classList.add('dragging');
        track(event, next => {
            card.style.transform = `translate(${next.clientX-event.clientX}px,${next.clientY-event.clientY}px)`;
        }, end => {
            const lane = underPointer(end)?.closest('.lane');
            card.classList.remove('dragging');
            card.style.removeProperty('transform');
            if (lane) lane.append(card);
            updateBoard();
        });
    }
});
report(() => {
    const origin = artboard.getBoundingClientRect();
    return {
        selectedShape:benchId($('.shape.selected')),
        shapes:Object.fromEntries(all('.shape').map(shape => {
            const {x,y,width,height} = shape.getBoundingClientRect();
            return [shape.dataset.bench,{x:x-origin.x,y:y-origin.y,width,height}];
        })),
        cards:Object.fromEntries(all('.card[data-bench]').map(card => [card.dataset.bench,card.closest('.lane').dataset.column]))
    };
});
"""


def _canvas(rng: random.Random, shift: bool, hidden: str | None) -> str:
    original_positions = [(26, 88), (26, 209), (325, 87), (325, 209)]
    shifted_positions = [(319, 199), (319, 83), (33, 199), (33, 83)]
    shapes = []
    for (name, label), (x, y) in zip(SHAPES.items(), shifted_positions if shift else original_positions, strict=True):
        width, height = rng.randrange(154, 182), rng.randrange(46, 59)
        crop_class = " crop" if "crop" in name else ""
        caption = "Image frame" if crop_class else "Content block"
        if name != hidden:
            shapes.append(f"""<div class="shape{crop_class}" data-bench="{name}" style="left:{x}px;top:{y}px;width:{width}px;height:{height}px"><strong>{label}</strong><small>{caption}</small>
<span class="grip edge" data-bench="{name}:edge" aria-label="Resize {label} horizontally"></span><span class="grip corner" data-bench="{name}:corner" aria-label="Resize {label} from bottom right"></span></div>""")
    lanes = []
    for index, column in enumerate(COLUMNS):
        cards = []
        for name, (label, initial_column, badge, initials) in CARDS.items():
            if index == initial_column:
                slot = 'style="visibility:hidden"' if name == hidden else f'data-bench="{name}"'
                cards.append(
                    f'<div class="card" {slot}><strong>{label}</strong><small>{badge}</small><span class="initials">{initials}</span></div>'
                )
        lanes.append(
            f'<section class="lane" data-column="{column}"><h3>{column}<span class="count"></span></h3>{"".join(cards)}</section>'
        )
    content = (
        _top("◈", "Frame Studio", "Launch kit  /  Product overview", "Draft saved")
        + f"""
<div class="editor"><aside class="side"><h2>Presentation</h2><p>01 &nbsp; Cover</p><p class="active">02 &nbsp; Product overview</p><p>03 &nbsp; Roadmap</p><p>04 &nbsp; Closing</p></aside>
<main class="workspace"><section class="slide"><div class="slide-heading"><h1>Slide 02</h1><small>Canvas &nbsp; · &nbsp; 100%</small></div>
<div class="artboard"><div class="slide-kicker">NORTHSTAR STUDIO &nbsp; / &nbsp; PRODUCT BRIEF</div><p class="slide-title">A clearer launch plan.</p>{"".join(shapes)}</div></section>
<section class="board"><div class="board-heading"><h2>Production board</h2><small>Launch kit</small></div><div class="columns">{"".join(lanes)}</div></section></main>
<aside class="side inspector"><h2>Properties</h2><p id="layer" class="active">Slide 02</p><p>Arrange</p><p>Stroke</p><p>Fill</p></aside></div>
"""
    )
    return _page("Frame Studio", "light", shift, content, CANVAS_CSS, CANVAS_JS)


TOOLBAR_CSS = """
body{--accent:#4d75d9;--active:#283955;--avatar:#32486c}.toolbar{display:flex;align-items:center;gap:5px;min-height:49px;background:#202a39;padding:6px 12px;border-bottom:1px solid var(--line)}
.tool{display:flex;align-items:center;gap:5px;padding:7px 6px;white-space:nowrap;background:#263345;color:#e6eefb;border:1px solid #3a4960;border-radius:5px;font-size:11px;font-weight:600}
.tool:hover{background:#354961}.tool[data-bench^=delete]{color:#ffc2c6;border-color:#714655;background:#3d2a38}.tool svg{width:15px;height:15px;flex:none;stroke:currentColor;fill:none;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}
.ide{display:flex;height:calc(100vh - 138px)}.ide .side{width:199px;flex:none;border-inline:1px solid var(--line)}.shifted .ide{flex-direction:row-reverse}.shifted .ide .side{width:246px}
.ide-main{min-width:0;flex:1;display:flex;flex-direction:column}.file-tabs{height:38px;background:#171f2d;border-bottom:1px solid var(--line);display:flex;align-items:stretch;color:#a0aec3;font-size:12px}
.file-tabs span{padding:10px 15px;border-right:1px solid var(--line)}.file-tabs .current{background:#243148;color:#edf2fc;border-top:1px solid #81aaf4}
.code{margin:0;flex:1;overflow:hidden;padding:14px 20px 17px;color:#d7e5fa;font:13px/1.7 ui-monospace,monospace;counter-reset:line}.code span.line{display:block;white-space:pre}.line::before{counter-increment:line;content:counter(line);display:inline-block;width:28px;margin-right:15px;text-align:right;color:#8294b0}
.syntax{color:#bba2f5}.string{color:#98debc}.function{color:#a4c8ff}.comment{color:#8ba1bd}
.console{height:129px;background:#161d2a;border-top:1px solid var(--line);font:12px/1.65 ui-monospace,monospace;color:#9cb2d0;display:flex;flex-direction:column;overflow:hidden}
.console h2{font:650 12px system-ui,sans-serif;padding:8px 12px;border-bottom:1px solid var(--line);color:#e0e7f5}.console p{padding:7px 14px 0}.console ol{margin:4px 14px 8px;padding:0;list-style:none;overflow:auto}.console li{color:#9ce1ba}.console li::before{content:'› ';color:#7c9fe4}
.ide-status{background:#253b62;border-top:1px solid #374f7b;padding:4px 12px;font-size:11px;display:flex;gap:16px;height:28px;align-items:center;white-space:nowrap}
"""

TOOLBAR_JS = """
$('.toolbar').addEventListener('click', event => {
    const tool = event.target.closest('button[data-bench]');
    if (!tool) return;
    const entry = document.createElement('li');
    entry.dataset.action = tool.dataset.bench;
    entry.textContent = tool.dataset.label + ' complete';
    $('#action-log').append(entry);
    $('#action-log').scrollTop = $('#action-log').scrollHeight;
    $('#current-action').textContent = tool.dataset.label + ' complete';
});
report(() => ({actionLog:all('#action-log li').map(entry => entry.dataset.action)}));
"""


def _toolbar(rng: random.Random, shift: bool, hidden: str | None) -> str:
    order = list(TOOLS)
    if shift:
        order = order[6:] + order[:6]
        order = order[::2] + order[1::2]
    buttons = []
    for name in order:
        if name == hidden:
            continue
        label, path = TOOLS[name]
        buttons.append(
            f'<button class="tool" type="button" data-bench="{name}" data-label="{label}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="{path}"/></svg>{label}</button>'
        )
    port = rng.choice((4173, 4321, 5020, 8080))
    code = f"""<span class="syntax">import</span> {{ defineConfig }} <span class="syntax">from</span> <span class="string">'vite'</span>;
<span class="syntax">import</span> {{ resolve }} <span class="syntax">from</span> <span class="string">'node:path'</span>;

<span class="comment">// Local preview for the component workspace.</span>
<span class="syntax">const</span> root = <span class="function">resolve</span>(import.meta.dirname, <span class="string">'src'</span>);

<span class="syntax">export default</span> <span class="function">defineConfig</span>({{
  root,
  resolve: {{
    alias: {{ <span class="string">'@'</span>: root }},
  }},
  server: {{
    port: {port},
    strictPort: <span class="syntax">true</span>,
  }},
  build: {{
    outDir: <span class="string">'../dist'</span>,
    sourcemap: <span class="syntax">true</span>,
  }},
}});"""
    lines = "".join(f'<span class="line">{line or " "}</span>' for line in code.splitlines())
    content = (
        _top("⟐", "Workbench IDE", "Atlas  /  Component workspace", "Workspace ready")
        + f"""
<nav class="toolbar" aria-label="Workspace commands">{"".join(buttons)}</nav>
<div class="ide"><aside class="side"><h2>Explorer</h2><p>⌄ &nbsp; atlas</p><p>› &nbsp; fixtures</p><p>› &nbsp; src</p><p>› &nbsp; tests</p><p>◇ &nbsp; package.json</p><p>◇ &nbsp; tsconfig.json</p><p class="active">◇ &nbsp; vite.config.ts</p></aside>
<main class="ide-main"><div class="file-tabs"><span class="current">TS &nbsp; vite.config.ts</span><span>README.md</span><span>package.json</span></div><pre class="code">{lines}</pre>
<section class="console"><h2>Output &nbsp; · &nbsp; Workspace</h2><p>Atlas initialized. Watching project files.</p><ol id="action-log" aria-live="polite"></ol></section></main></div>
<footer class="ide-status"><span>⑂ &nbsp; main</span><span id="current-action">Ready</span><span class="spacer"></span><span>Ln 1, Col 1</span><span>TypeScript</span><span>UTF-8</span></footer>
"""
    )
    return _page("Workbench IDE", "dark", shift, content, TOOLBAR_CSS, TOOLBAR_JS)


RENDERERS = {"sheet": _sheet, "slider": _slider, "canvas": _canvas, "toolbar": _toolbar}


def render_app(
    app: App,
    seed: int,
    layout_shift: bool = False,
    remove_target_keep_decoy: bool = False,
    *,
    target: str | None = None,
) -> str:
    """Render one complete document. When removing a target, pass its app-local ID."""
    if remove_target_keep_decoy and target is None:
        raise ValueError("Pass the app-local target ID when removing a target.")
    return RENDERERS[app](random.Random(seed), layout_shift, target if remove_target_keep_decoy else None)
