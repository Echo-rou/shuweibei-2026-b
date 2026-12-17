# -*- coding: utf-8 -*-
# =============================================================================
# AI 工具使用标注（《数维杯人工智能工具使用规定（2026 年修订）》第 7 条）
#   工具名称：OpenAI Codex
#   版本/型号：GPT-6.2 Sol
#   开发机构：OpenAI
#   版本发布日期：2026-11-17（OpenAI 官方发布日期）
#   使用日期：2026-11-20、2026-11-21
#   使用环节：数值交叉核对、代码编辑与调试、结果整理；论文正文引用见参考文献 [2]
#   人工核验：本队逐行复核并重跑，结果与论文正文一致；改动与核验记录见
#             《队员独立核验与改写记录》对应条目
# =============================================================================
"""Build the linked English scenario appendix from the validated result files."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Flowable, Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from problem4_time_scope import outage_timing, time_scope
from build_word_manuscript_v4 import verdict

ROOT = Path(__file__).resolve().parent
INK = HexColor("#142534")
ACCENT = HexColor("#126663")
MUTED = HexColor("#425464")
RULE = HexColor("#D0DBE2")
W = A4[0] - 112
S = getSampleStyleSheet()
S.add(ParagraphStyle(name="PaperTitle", fontName="Helvetica-Bold", fontSize=27,
                     leading=31, textColor=INK, spaceAfter=19))
S.add(ParagraphStyle(name="PaperH1", fontName="Helvetica-Bold", fontSize=19,
                     leading=23, textColor=INK, spaceAfter=13))
S.add(ParagraphStyle(name="PaperH2", fontName="Helvetica-Bold", fontSize=12,
                     leading=14, textColor=ACCENT, spaceBefore=6, spaceAfter=4, keepWithNext=True))
S.add(ParagraphStyle(name="PaperBody", fontName="Times-Roman", fontSize=11.1,
                     leading=15.5, textColor=INK, spaceAfter=9, alignment=TA_LEFT))
S.add(ParagraphStyle(name="Small", fontName="Helvetica", fontSize=8.4,
                     leading=11.7, textColor=MUTED, spaceAfter=7))
S.add(ParagraphStyle(name="Cell", fontName="Helvetica", fontSize=8.2,
                     leading=10.7, textColor=INK))
S.add(ParagraphStyle(name="CompactCell", parent=S["Cell"], fontSize=8.0, leading=9.1))
S.add(ParagraphStyle(name="CellHead", parent=S["Cell"], fontName="Helvetica-Bold",
                     textColor=colors.white))
S.add(ParagraphStyle(name="Equation", parent=S["PaperBody"], fontName="Times-Italic",
                     leftIndent=15, spaceAfter=10))

POLICIES = (("keep", "Original retention"), ("enhanced", "Enhanced retention"),
            ("reschedule", "Full rescheduling"))
EVENTS = {"depart":"depart", "arrive":"arrive", "pointing_done":"aimed",
          "obs_start":"start", "obs_end":"end", "reset":"reset"}
SCOPES = {"no_outage":"No outage", "other_outage":"Valid outage", "short_outage":"3 s outage"}
REASONS = {"joint_ready_after_window":"Joint readiness outside window",
           "unreachable_station":"Unreachable station", "blocked_by_route_order":"Blocked by route order",
           "invalid_station_pair":"Invalid station pair", "frozen_leg_not_continued":"Frozen leg discontinued",
           "vehicle_failure":"Vehicle failure"}


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def para(text, kind="PaperBody"):
    return Paragraph(text, S[kind])


def table(headers, rows, widths, compact=False):
    blocks = [[para(escape(str(x)), "CellHead") for x in headers]]
    blocks.extend([[para(str(x), "CompactCell" if compact else "Cell") for x in row] for row in rows])
    pad = 1.5 if compact else 6
    t = Table(blocks, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#F1F6F7")]),
        ("LINEBELOW", (0, 0), (-1, -1), .25, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), pad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
    ]))
    return t


class Bookmark(Flowable):
    def __init__(self, key, name):
        super().__init__()
        self.key = key
        self.name = name

    def draw(self):
        self.canv.bookmarkPage(self.key)
        self.canv.addOutlineEntry(self.name, self.key, level=0)


def footer(label):
    def draw(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setStrokeColor(RULE)
        canvas.line(50, h-40, w-50, h-40)
        canvas.line(50, 43, w-50, 43)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(50, h-31, label)
        canvas.drawString(50, 29, "2026 ShuWei Cup  |  Problem B")
        canvas.drawRightString(w-50, 29, str(doc.page))
        canvas.restoreState()
    return draw


def build(name, story, title, label):
    doc = SimpleDocTemplate(str(ROOT / name), pagesize=A4, leftMargin=50, rightMargin=50,
                            topMargin=55, bottomMargin=55, title=title)
    doc.build(story, onFirstPage=footer(label), onLaterPages=footer(label))


def point(xy, digits=3):
    return "(" + ", ".join(f"{z:.{digits}f}" for z in xy) + ")"


def format_event(e):
    text = f"{e['t']:.3f} {escape(str(e.get('target', '')))} {EVENTS.get(e['event'], e['event'])}"
    pos = e.get("pos")
    if pos is None and e.get("path"):
        pos = e["path"][0]
    if pos is not None and e["event"] in ("depart", "arrive"):
        text += " " + point(pos, 2)
    if e.get("duration_s") is not None:
        text += f" ({e['duration_s']:.3f} s)"
    return text


def scenario_detail(row, validation=False):
    sid = row["id"]
    rec, duration = outage_timing(row)
    p = row["input"]
    new = p.get("new_alert")
    alert = (f"{new['theta_deg']:g} deg, {new['R_m']:g} m range, {new['H_m']:g} m high" if new else "None")
    story = [Bookmark(sid, sid), para(sid, "PaperH1"),
             para(f"{'Verification run' if validation else SCOPES[time_scope(row)]} | Recovery or decision {rec:g} s | "
                  f"Actual outage {duration:g} s | Failed vehicle {p['failed_vehicle'] or 'None'} | New alert {alert}", "Small"),
             table(["Policy", "Started / total", "Completion", "Latest start (s)", "Alert starts (s)"],
                   [(label, f"{row[k]['k']}/{row[k]['N']}", f"{row[k]['eta']:.2%}", f"{row[k]['t_last']:.6f}",
                     ", ".join(f"{a} {v:.3f}" if v is not None else f"{a} unstarted" for a,v in row[k]["starts"].items()))
                    for k,label in POLICIES], [104,71,76,83,W-334], compact=True)]
    for k,label in POLICIES:
        strategy = row[k]
        story.append(para(label, "PaperH2"))
        records = []
        for vehicle, events in strategy["timelines"].items():
            trail = " &gt; ".join(format_event(e) for e in events) or "No vehicle events."
            end = strategy.get("vehicle_state_at_60_s", {}).get(vehicle)
            if end:
                trail += f" <i>At 60 s</i> {end['phase']} at {point(end['pos'])}."
            records.append((vehicle, trail))
        story.append(table(["Vehicle", "Recorded timeline (s) and horizon state"], records, [47,W-47], compact=True))
        notes = []
        for item in strategy.get("unstarted_vehicle_tasks", []):
            reason = REASONS.get(item["reason"], item["reason"].replace("_"," "))
            note = f"{item['vehicle']} {item['target']} - {reason}"
            if item.get("t") is not None:
                note += f" at {item['t']:.3f} s"
            if item.get("projected_joint_ready_s") is not None:
                note += f" (projected {item['projected_joint_ready_s']:.3f} s)"
            notes.append(note)
        if notes:
            story.extend([Spacer(1,2), para(escape(". ".join(notes)+ "."), "Small")])
    return story


def make_appendix(p22, q4):
    rows = q4["scenarios"]
    extra = q4["verification_scenarios"]
    story = [Bookmark("index","Scenario index"), para("Scenario Results and Vehicle Timelines", "PaperTitle"),
             para("Use a scenario ID in the index to jump to its three policies. The same ID is a PDF bookmark. "
                  "Completion is the share of alerts with a valid observation start before 60 s. A latest-start score of 60 s is used "
                  "whenever an alert is unstarted. Timelines show all recorded event times, departure and arrival positions, and 60 s status when logged. "
                  "Recovery time is strictly above 5 s and at most 30 s for an outage. Its duration is recovery minus 5 s. The 3 s outages meet the recovery-time wording and are outside the stated duration-range subset. A decision at 5 s with duration 0 s is a no-outage control.", "Small")]
    assert p22["frozen_sha256"] == q4["baseline_sha256"]
    story.append(para("Frozen input latest start 10.835120 s. Result compares full rescheduling with enhanced retention.", "Small"))
    story.append(para("Frozen input SHA-256 " + q4["baseline_sha256"], "Small"))
    header = ["Scenario ID","Recovery / outage (s)","Time scope","Original eta / last","Enhanced eta / last",
              "Reschedule eta / last","RS vs enhanced"]
    def index_row(row, validation):
        rec,duration = outage_timing(row)
        sid = row["id"]
        result = ("Verification" if validation else {1:"Win",0:"Tie",-1:"Loss"}[verdict(row)])
        return (f'<link href="#{sid}" color="#126663"><b>{sid}</b></link>', f"{rec:g} / {duration:g}",
                "Verification" if validation else SCOPES[time_scope(row)],
                *(f"{row[k]['eta']:.2%} / {row[k]['t_last']:.3f}" for k,_ in POLICIES), result)
    widths = [99,60,59,65,67,70,W-420]
    for i, batch in enumerate((rows[:22],rows[22:44],rows[44:])):
        if i:
            story.extend([PageBreak(),para("Scenario index, continued","PaperH1")])
        story.append(table(header, [index_row(row,False) for row in batch], widths, compact=True))
    story.extend([PageBreak(), para("Verification runs and frozen baseline","PaperH1"),
                  table(header,[index_row(row,True) for row in extra],widths,compact=True),
                  para("Optimized Problem 2 baseline vehicle timelines","PaperH2")])
    story.append(table(["Vehicle","Frozen event times (s)"], [
        (v, " &gt; ".join(format_event(e) for e in ev) or "No vehicle events.")
        for v,ev in p22["optimized"]["timelines"].items()], [47,W-47], compact=True))
    for row in rows + extra:
        story.append(PageBreak())
        story.extend(scenario_detail(row,row in extra))
    build("B_English_Scenario_Appendix.pdf",story,"Scenario Results and Vehicle Timelines","English appendix")


def main():
    make_appendix(load("problem2_2_official.json"), load("problem4_official.json"))


if __name__ == "__main__":
    main()

