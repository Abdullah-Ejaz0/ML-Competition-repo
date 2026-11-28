"""Automatic daily reports: a PDF per target day (charts + tables + observations) and one Excel workbook with
every result. Generated after each automatic run; any other day's PDF is built on request and cached."""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from fpdf import FPDF  # noqa: E402

from ..pipeline import ROOT  # noqa: E402

REPORT_DIR = ROOT / "outputs"     # reports sit next to the submission files
INK, BLUE, AMBER, RED, GRID = "#1D2733", "#2457A6", "#C98A00", "#C0392B", "#D5DBE1"


def _ascii(s) -> str:
    return (str(s).replace("–", "-").replace("—", "-").replace("×", "x").replace("≥", ">=")
            .replace("’", "'").replace("…", "...").encode("latin-1", "replace").decode("latin-1"))


# --------------------------------------------------------------------------------------------- charts
def _station_chart(eng, wid) -> bytes:
    st = eng.stations()
    fig, axes = plt.subplots(1, len(st), figsize=(11, 2.4), sharey=False)
    for ax, s in zip(np.atleast_1d(axes), st):
        v = eng.station_view(wid, s)
        h = np.arange(24)
        ax.fill_between(h, np.sum(v["drawn"], axis=0), step="mid", color=BLUE, alpha=0.25, lw=0, label="Load after plan")
        ax.step(h, np.sum(v["forecast"], axis=0), where="mid", color=INK, lw=1.2, ls=":", label="Forecast demand")
        ax.step(h, v["supply"], where="mid", color=RED, lw=1.6, label="Available supply")
        ax.set_title(s, fontsize=9, loc="left", color=INK)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.tick_params(labelsize=7, colors="#56616D")
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.grid(axis="y", color=GRID, lw=0.5)
    np.atleast_1d(axes)[0].legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=160)
    plt.close(fig)
    return b.getvalue()


def _risk_chart(eng, wid) -> bytes:
    A = eng.R["A"][eng.R["A"].window_id == wid]
    fd = eng.R["feeders"]
    M = A.pivot(index="feeder_id", columns="block", values="trip_prob").reindex(fd.feeder_id).to_numpy().T
    fig, ax = plt.subplots(figsize=(11, 1.7))
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(0.4, float(np.nanmax(M))))
    ax.set_yticks(range(4), ["00-06", "06-12", "12-18", "18-24"], fontsize=7)
    ax.set_xticks(range(len(fd)), fd.feeder_id, fontsize=5.5, rotation=90)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=160)
    plt.close(fig)
    return b.getvalue()


# --------------------------------------------------------------------------------------------- PDF
class _PDF(FPDF):
    title_text = ""

    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(86, 97, 109)
        self.cell(0, 6, _ascii(self.title_text), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(213, 219, 225)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(2)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(120, 130, 140)
        self.cell(0, 6, f"FEEDER-24 control room - page {self.page_no()}", align="R")


def _h(pdf, text, size=12):
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", size)
    pdf.set_text_color(29, 39, 51)
    pdf.cell(0, 7, _ascii(text), new_x="LMARGIN", new_y="NEXT")


def _table(pdf, cols, rows, widths, size=7.5):
    pdf.set_font("Helvetica", "B", size)
    pdf.set_fill_color(238, 241, 244)
    pdf.set_text_color(29, 39, 51)
    for c, w in zip(cols, widths):
        pdf.cell(w, 5.5, _ascii(c), border="B", fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", size)
    for r in rows:
        if pdf.get_y() > 275:
            pdf.add_page()
        for c, w in zip(r, widths):
            txt = _ascii(c)
            while pdf.get_string_width(txt) > w - 1 and len(txt) > 3:
                txt = txt[:-4] + "..."
            pdf.cell(w, 5, txt, border="B")
        pdf.ln()


def _hours(row):
    idx = [i for i, v in enumerate(row) if v]
    if not idx:
        return "-"
    out, s, p = [], idx[0], idx[0]
    for h in idx[1:] + [None]:
        if h is None or h != p + 1:
            out.append(f"{s:02d}-{p + 1:02d}")
            if h is not None:
                s = h
        if h is not None:
            p = h
    return ", ".join(out)


def day_pdf(eng, wid: int) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    dv = eng.day_view(wid)
    k = dv["kpi"]
    date = eng.R["windows"][wid]
    path = REPORT_DIR / f"daily_report_{date:%Y-%m-%d}.pdf"
    pdf = _PDF()
    pdf.title_text = f"Daily operations report - {date:%A %d %B %Y}"
    pdf.set_auto_page_break(True, 14)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(29, 39, 51)
    pdf.cell(0, 10, _ascii(f"Plan for {date:%A %d %B %Y}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(86, 97, 109)
    pdf.multi_cell(0, 4.5, new_x="LMARGIN", new_y="NEXT", text=_ascii(f"Generated automatically {time.strftime('%Y-%m-%d %H:%M')} from {eng.folder.name}. "
                                  f"System status: {eng.health['overall']}."))
    # observations
    obs = []
    obs.append(f"Peak demand across the network is forecast at {k['peak_demand']} MW ({k['energy_mwh']:,.0f} MWh for the day).")
    short = [s for s in dv["stations"] if s["short_hours"]]
    if short:
        obs.append(f"{len(short)} of {len(dv['stations'])} stations are short of supply: "
                   + ", ".join(f"{s['station']} for {s['short_hours']} h" for s in short) + ".")
    obs.append(f"The plan switches off {k['shed_hours']} feeder-hours at an expected cost of {k['plan_cost']:,.0f}, "
               f"against {k['cost_nothing']:,.0f} if nothing is shed.")
    if k["overload_hours"]:
        obs.append(f"{k['overload_hours']} station-hours may still overload; the grid operator should be asked for more power.")
    obs.append(f"{k['high_risk_feeders']} feeders have a trip probability of 35% or more in at least one block.")
    if k["meter_issues"]:
        obs.append(f"{k['meter_issues']} feeder meters sent faulty readings in the last week; they were corrected automatically.")
    _h(pdf, "Key observations")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(29, 39, 51)
    for o in obs:
        pdf.multi_cell(0, 5, _ascii("- " + o), new_x="LMARGIN", new_y="NEXT")
    _h(pdf, "Demand vs supply by station")
    pdf.image(io.BytesIO(_station_chart(eng, wid)), w=190)
    rows = [[s["station"], s["peak_forecast"], f"{min(s['supply']):.1f}", s["short_hours"], int(np.sum(s["plan"])),
             f"{s['cost']:,.0f}", ", ".join(f"{h:02d}:00" for h in s["overload_hours"]) or "-"] for s in dv["stations"]]
    _table(pdf, ["Station", "Peak forecast MW", "Min supply MW", "Hours short", "Feeder-h off", "Expected cost", "Overload at"],
           rows, [20, 28, 26, 22, 24, 26, 44])
    _h(pdf, "Trip risk by feeder and block")
    pdf.image(io.BytesIO(_risk_chart(eng, wid)), w=190)
    A = eng.R["A"][eng.R["A"].window_id == wid].sort_values("trip_prob", ascending=False).head(10)
    fd = eng.R["feeders"].set_index("feeder_id")
    blk = ["00:00-06:00", "06:00-12:00", "12:00-18:00", "18:00-24:00"]
    _table(pdf, ["Feeder", "Station", "Category", "Block", "Probability"],
           [[r.feeder_id, fd.loc[r.feeder_id, "grid_station"], fd.loc[r.feeder_id, "category"], blk[int(r.block)],
             f"{r.trip_prob:.0%}"] for r in A.itertuples()], [25, 25, 35, 35, 30])
    pdf.add_page()
    _h(pdf, "Switching schedule")
    rows = []
    for s in dv["stations"]:
        for f, p, c in zip(s["feeders"], s["plan"], s["critical"]):
            if sum(p):
                rows.append([f, s["station"], _hours(p), int(sum(p))])
    _table(pdf, ["Feeder", "Station", "Switch off (hours)", "Hours"], rows or [["-", "-", "Nothing to shed", 0]], [25, 25, 110, 20])
    _h(pdf, "Open alerts")
    al = [a for a in eng.alerts if a["status"] == "open" and a["window"] in (wid, None)][:25]
    _table(pdf, ["Severity", "Type", "Alert"], [[a["severity"], a["category"], a["title"]] for a in al] or [["-", "-", "No open alerts"]],
           [22, 32, 136])
    _h(pdf, "System health")
    h = eng.health
    _table(pdf, ["Area", "Check", "Status"], [[c["area"], c["name"], c["status"]] for c in h["checks"]], [28, 140, 22])
    pdf.output(str(path))
    return path


# --------------------------------------------------------------------------------------------- XLSX (no extra package)
def _col(n):
    s = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _sheet_xml(cols, rows):
    out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetViews><sheetView workbookViewId="0">'
           '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><sheetData>']
    for i, r in enumerate([cols] + rows):
        cells = []
        for j, v in enumerate(r):
            ref = f"{_col(j)}{i + 1}"
            st = ' s="1"' if i == 0 else ""
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and i > 0:
                cells.append(f'<c r="{ref}"{st}><v>{float(v):.6g}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"{st}><is><t>{escape(str(v))}</t></is></c>')
        out.append(f'<row r="{i + 1}">{"".join(cells)}</row>')
    out.append("</sheetData></worksheet>")
    return "".join(out)


def write_xlsx(path: Path, sheets: dict):
    names = list(sheets)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                             for i in range(len(names))) + "</Types>")
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                  '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                                      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                   + "".join(f'<sheet name="{escape(n[:31])}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, n in enumerate(names))
                   + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>'
                             for i in range(len(names)))
                   + f'<Relationship Id="rId{len(names) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
        z.writestr("xl/styles.xml", '<?xml version="1.0" encoding="UTF-8"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                                    '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
                                    '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
                                    '<borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs>'
                                    '<cellXfs count="2"><xf/><xf fontId="1" applyFont="1"/></cellXfs></styleSheet>')
        for i, n in enumerate(names):
            cols, rows = sheets[n]
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", _sheet_xml(cols, rows))


def workbook(eng) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    R = eng.R
    fd = R["feeders"].set_index("feeder_id")
    path = REPORT_DIR / "feeder24_results.xlsx"
    summ, plan_rows = [], []
    for wid, date in sorted(R["windows"].items(), key=lambda x: x[1]):
        for s in eng.stations():
            v = eng.station_view(wid, s)
            summ.append([f"{date:%Y-%m-%d}", s, v["peak_forecast"], round(min(v["supply"]), 2), v["short_hours"],
                         int(np.sum(v["plan"])), v["cost"], v["cost_nothing"], len(v["overload_hours"])])
            for f, p in zip(v["feeders"], v["plan"]):
                plan_rows.append([f"{date:%Y-%m-%d}", s, f] + [int(x) for x in p])
    B = R["B"].copy()
    B["date"] = B["date"].dt.strftime("%Y-%m-%d")
    Bw = B.pivot_table(index=["date", "feeder_id"], columns="hour", values="demand_mw").reset_index()
    A = R["A"].copy()
    A["date"] = A["date"].dt.strftime("%Y-%m-%d")
    Aw = A.pivot_table(index=["date", "feeder_id"], columns="block", values="trip_prob").reset_index()
    sheets = {
        "Summary": (["Date", "Station", "Peak forecast MW", "Min supply MW", "Hours short", "Feeder-hours off",
                     "Expected cost", "Cost if nothing shed", "Overload hours"], summ),
        "Demand forecast MW": (["Date", "Feeder"] + [f"{h:02d}:00" for h in range(24)],
                               [[r[0], r[1]] + [round(x, 4) for x in r[2:]] for r in Bw.itertuples(index=False)]),
        "Trip risk": (["Date", "Feeder", "00-06", "06-12", "12-18", "18-24"],
                      [[r[0], r[1]] + [round(x, 4) for x in r[2:]] for r in Aw.itertuples(index=False)]),
        "Shedding plan": (["Date", "Station", "Feeder"] + [f"{h:02d}:00" for h in range(24)], plan_rows),
        "Alerts": (["Severity", "Type", "Date", "Station", "Alert", "Detail", "Status"],
                   [[a["severity"], a["category"], a["date"], a["station"], a["title"], a["detail"], a["status"]] for a in eng.alerts]),
        "Health checks": (["Area", "Check", "Status", "Detail"], [[c["area"], c["name"], c["status"], c["detail"]] for c in eng.health["checks"]]),
        "Meter data quality": (["Window", "Feeder", "Readings", "kW readings", "Frozen", "Spikes", "Zero", "Duplicates", "Missing"],
                               eng.dq[["window_id", "feeder_id", "readings", "kw", "frozen", "spike", "zero", "duplicates", "missing"]].values.tolist()),
        "Feeders": (["Feeder", "Station", "Category", "Critical", "Capacity MW", "Priority"],
                    [[f, r.grid_station, r.category, int(r.critical), r.capacity_mw, r.priority_weight] for f, r in fd.iterrows()]),
    }
    write_xlsx(path, sheets)
    return path


def list_reports():
    if not REPORT_DIR.exists():
        return []
    return [{"name": p.name, "kind": p.suffix[1:], "size_kb": round(p.stat().st_size / 1024, 1),
             "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))}
            for p in sorted(REPORT_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) if p.suffix in (".pdf", ".xlsx")]


def generate_all(eng):
    first = min(eng.R["windows"].items(), key=lambda x: x[1])[0]
    day_pdf(eng, first)
    workbook(eng)
    return list_reports()
