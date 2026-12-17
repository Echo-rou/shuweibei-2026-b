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
"""Build the editable manuscript with the organizer's original summary masthead."""
import json
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

import model_common as mc
from collections import Counter
from problem4_time_scope import outage_timing

POLICIES = ("keep", "enhanced", "reschedule")


def verdict(row):
    res, keep = row["reschedule"], row["enhanced"]
    if res["k"] != keep["k"]:
        return 1 if res["k"] > keep["k"] else -1
    gap = keep["t_last"] - res["t_last"]
    return 0 if abs(gap) <= 1e-9 else (1 if gap > 0 else -1)


def wlt(counts):
    return " / ".join(map(str, counts))

ROOT = Path(__file__).resolve().parent
TEAM = "SWBMCM2630751"
TITLE = "Cooperative UAV Localization with Mobile Observation Vehicles"


def load(name):
    return json.loads((ROOT/name).read_bytes())


def fmt_point(coords):
    return "(" + ", ".join(f"{c:.6f}" for c in coords) + ")"


def table_data():
    a = load("problem1_results.json")
    p21 = load("problem2_1_results.json")
    p22 = load("problem2_2_official.json")
    p3 = load("problem3_results_v2.json")
    q3_mc = load("problem3_results_v3.json")["monte_carlo"]["rows"][-2]
    q4 = load("problem4_official.json")
    audit = load("independent_acceptance.json")
    certificate = load("q22_optimality.json")
    assert p22["frozen_sha256"] == q4["baseline_sha256"] == audit["baseline_sha256"]
    q = q4["scenarios"]
    ids = {r["id"]:r for r in q}
    A, B = p21["case_A"], p21["case_B"]
    scopes = [("Recovery-time interpretation", q4["summaries"]["all"]),
              ("Duration-range subset", q4["summaries"]["duration_check"])]
    def table(headers, lines):
        return [headers, *lines]
    def scrow(id):
        r=ids[id]
        return (id, *(f'{r[p]["eta"]:.1%} / {r[p]["t_last"]:.3f}' for p in POLICIES))
    def group(duration):
        rows = [r for r in q if outage_timing(r)[1] == duration]
        counts = Counter(map(verdict, rows))
        return (duration+5, duration, len(rows), wlt(counts[k] for k in (1,-1,0)))
    groups = [group(d) for d in (0,3,15,25)]
    return {
        "alerts": table(("Alert","Azimuth (deg)","Range (m)","Altitude (m)"),[(k,*v) for k,v in mc.ALERTS.items()]),
        "vehicles": table(("Vehicle","East (m)","North (m)"),[(k,*map(float,v)) for k,v in mc.VEHICLES.items()]),
        "visibility": table(("Test","Boundary convention"),[
            ("Vehicle footprint","Tangency at 1.5 m clearance is feasible"),
            ("Line of sight","Touching any building surface is occluded"),("Elevation","Both angular endpoints are allowed")]),
        "grid": table(("Footprint test","Visible grid stations"),[
            ("Expanded rectangles","90,412"),("Exact circular clearance","90,437")]),
        "p1": table(("Quantity","Recomputed value"),[("Station (m)",fmt_point(a["station_xy"])),
            ("Horizontal range (m)",f'{a["horizontal_distance_m"]:.9f}'),("Elevation (deg)",f'{a["elevation_deg"]:.9f}'),
            ("Quality Q (1/m)",f'{a["quality_Q_per_m"]:.9f}')]),
        "bounds": table(("Case","rmin (m)","Baseline (m)","Angle (deg)","Bound (m)"),[
            (label,f'{c["r_min_m"]:.9f}',f'{c["baseline_m"]:.6f}',f'{c["intersection_angle_deg"]:.1f}',
             f'{c["theoretical_lower_bound_m"]:.9f}') for label,c in (("A",A),("B",B))]),
        "pair": table(("Case","Vehicle","Station (m)","Travel (s)"),[
            (label,c[k]["vehicle"],fmt_point(c[k]["xy"]),f'{c[k]["travel_s"]:.3f}')
            for label,c in (("A",A),("B",B)) for k in ("station1","station2")]),
        "search": table(("Stage","Computation"),[
            ("Observable grid", ", ".join(f"{a} {n:,} stations" for a,n in p22["grid_sizes"].items())),
            ("Assignment enumeration","Ten vehicle pairs for each alert and six start orders"),
            ("Relaxation","Euclidean travel, aiming and per-vehicle time chains"),
            ("Five-vehicle refinement","Exhaust all 360 patterns with one reused vehicle"),
            ("Independent replay","Verify station clearance, sightlines, times and resets")]),
        "schedule": table(("Policy","T1 (s)","T2 (s)","T3 (s)","Latest (s)"),[
            (label,*[f'{p22[key]["starts"][k]:.6f}' for k in ("T1","T2","T3")],f'{p22[key]["makespan"]:.6f}')
            for label,key in (("Target nearest","target_nearest"),("Vehicle nearest","vehicle_nearest"),("Full grid","optimized"))]),
        "assignment": table(("Alert","First vehicle and station (m)","Second vehicle and station (m)"),[
            (key,f"{row[0]} {fmt_point(row[1])}",f"{row[2]} {fmt_point(row[3])}")
            for key,row in p22["optimized"]["schedule"].items()]),
        "v3": table(("V3 event","Time (s)"),[
            (e["target"]+" "+e["event"].replace("_"," "),f'{e["t"]:.6f}')
            for e in p22["optimized"]["timelines"]["V3"]
            if e["event"] in ("depart","arrive","obs_start","reset")]),
        "certificate": table(("Vehicles used","Pair assignments and start orders","Lower bound (s)"),[
            (n,f'{certificate["structure_counts"][str(n)]:,}',
             f'{certificate["lower_by_active_vehicle_count_s"][str(n)]:.9f}') for n in (2,3,4,5)]),
        "losses": table(("Scenario","k/N","Enhanced (s)","Reschedule (s)"),[
            (r["id"],f'{r["n"]}/{r["n"]}',f'{r["enhanced_last_s"]:.6f}',f'{r["reschedule_last_s"]:.6f}')
            for r in audit["losses_against_enhanced"]]),
        "monte": table(("Check","Distance (m)","Probability"),[
            ("Quadrature at linear boundary",f'{p3["linear_first_order_smax_m"]:.6f}',f'{p3["linear_first_order_prob_at_smax"]:.8f}'),
            ("Monte Carlo, 200,000 trials",f'{p3["linear_first_order_smax_m"]:.6f}',f'{q3_mc["prob"]:.6f}'),
            ("Quadrature just below root",f'{p3["nonlinear_boundary_smax_m"]-.01:.6f}',f'{p3["prob_at_boundary_low"]:.8f}'),
            ("Quadrature just above root",f'{p3["nonlinear_boundary_smax_m"]+.01:.6f}',f'{p3["prob_at_boundary_high"]:.8f}')]),
        "new_alerts": table(("Alert group","Azimuth (deg)","Range (m)","Altitude (m)"),[
            (r["id"].split("_")[0],*[r["input"]["new_alert"][k] for k in ("theta_deg","R_m","H_m")]) for r in q[:3]]),
        "states": table(("Recovery phase","Information restored"),[
            ("Travel","Position on the route and remaining travel"),("Aim or wait","Station, current aim and readiness"),
            ("Observe","Recorded joint start and remaining observation"),("Reset","Original task and remaining reset")]),
        "examples": table(("Scenario","Original η / last","Enhanced η / last","Reschedule η / last"),[
            scrow(k) for k in ("N1_only","F_V1_only","C_8_only","N1_F1_C20","N3_C30")]),
        "completion": table(("Scope","Cases","Original","Enhanced","Reschedule"),[
            (label, row["n"], *(f'{row["means"][p]:.2%}' for p in POLICIES)) for label,row in scopes]),
        "sensitivities": table(("Scope","Vs original","Vs enhanced"),[
            (label,wlt(row["reschedule_vs_keep"]),wlt(row["reschedule_vs_enhanced"])) for label,row in scopes]),
        "groups": table(("Decision (s)","Outage (s)","Cases","Wins / losses / ties"),groups),
        "checks": table(("Question","Verification evidence"),[
            ("1","Independent circular clearance and sightline tests"),
            ("2(1)","Continuous route and covariance recomputation"),
            ("2(2)","Full-grid bound and independent optimized and comparator replays"),
            ("3","Nonlinear quadrature and directed Monte Carlo checks"),
            ("4","62 design cases, 3 verification cases, and 11 time-only losses")]),
    }


def set_font(run, size=12, bold=None):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string("17232D")
    if bold is not None:
        run.bold = bold


def add_field(p, instruction):
    for tag, kind in (("fldChar","begin"),("instrText",instruction),("fldChar","separate"),("fldChar","end")):
        r=p.add_run()
        e=OxmlElement("w:"+tag)
        if tag=="fldChar":
            e.set(qn("w:fldCharType"),kind)
        else:
            e.text=" "+kind+" "
            e.set(qn("xml:space"),"preserve")
        r._r.append(e)
        set_font(r)


def text(doc, value, *, size=12, bold=False, after=10, before=0, center=False):
    p=doc.add_paragraph()
    if center:
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after=Pt(after)
    p.paragraph_format.space_before=Pt(before)
    p.paragraph_format.line_spacing=1.24
    p.paragraph_format.keep_together=True
    r=p.add_run(value)
    set_font(r,size,bold)
    return p


# The Word template's masthead is retained. Its sample sections are replaced
# with an unnumbered summary/contents section and numbered manuscript.
def main(template):
    d=Document(template)
    body=d._element.body
    cover=d.tables[0]
    for node in list(body):
        if node is not cover._tbl and node.tag!=qn("w:sectPr"):
            body.remove(node)
    first=d.sections[0]
    for tag in ("headerReference","footerReference","pgNumType","titlePg"):
        for elem in first._sectPr.findall(qn("w:"+tag)):
            first._sectPr.remove(elem)
    first.page_width,first.page_height=Mm(210),Mm(297)
    first.left_margin,first.right_margin=Mm(25.4),Mm(25.4)
    first.top_margin,first.bottom_margin=Mm(25.4),Mm(25.4)
    first.header_distance=Mm(12.7)
    style=d.styles["Normal"]
    style.font.name="Times New Roman"
    style.font.size=Pt(12)
    style.paragraph_format.line_spacing=1.22
    for cell,block in zip(cover.rows[0].cells, (("Problem Chosen","B"),("2026","ShuWei Cup","Summary Sheet"),("Team Control Number",TEAM))):
        cell.text=""
        p=cell.paragraphs[0]
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        for i,line in enumerate(block):
            if i:
                p.add_run().add_break()
            set_font(p.add_run(line),12,i==len(block)-1)
    text(d,TITLE,size=22,bold=True,center=True,before=30,after=18)
    text(d,"Summary",size=15,bold=True,center=True,after=16)
    text(d,"This paper considers station selection, bearing accuracy, vehicle scheduling and disturbance recovery for five mobile cameras. "
           "A circular vehicle-footprint model adds 25 observable locations on the 0.25 m T1 grid. The continuous T1 station is (80.500000, 63.648651) m, "
           "with quality Q = 0.131890261 m⁻¹.")
    text(d,"For T2, an orthogonal station pair at the elevation-limited radius attains a 0.101557 m uncertainty bound. "
           "The full 2.5 m grid gives a nominal latest start of 10.835120 s. A vehicle-nearest comparator reaches 26.249965 s "
           "and the target-nearest comparator takes 54.356447 s. A lower bound certifies the solution within the discrete timing model.")
    text(d,"Nonlinear integration gives a 95% travel limit of 66.837258 m. In 62 design scenarios on the new frozen schedule, "
           "full rescheduling starts every alert, compared with mean completion of 83.33% under each retention policy. "
           "Against enhanced retention it records 49 wins, 11 losses and two ties. The 43-case duration subset yields 36 wins, five losses and two ties. "
           "Every loss occurs at equal completion and is decided by the latest start.")
    text(d,"Keywords  Bearing-only localization, line of sight, vehicle scheduling, pointing uncertainty, outage sensitivity",bold=True,after=8)
    pages=re.split(r"(?m)^# ",(ROOT/"english_manuscript_source_v4.md").read_text(encoding="utf-8-sig"))[1:]
    d.add_page_break()
    text(d,"Contents",size=20,bold=True,center=True,after=13)
    contents=d.add_paragraph()
    add_field(contents,r'TOC \o "1-1" \h \z \u')
    section=d.add_section(WD_SECTION.NEW_PAGE)
    section.header.is_linked_to_previous=False
    section.footer.is_linked_to_previous=False
    section.different_first_page_header_footer=False
    pg=OxmlElement("w:pgNumType")
    pg.set(qn("w:start"),"1")
    section._sectPr.append(pg)
    h=section.header.paragraphs[0]
    h.paragraph_format.tab_stops.add_tab_stop(Mm(159),WD_TAB_ALIGNMENT.RIGHT)
    set_font(h.add_run(f"Team {TEAM}\tPage "))
    add_field(h,"PAGE")
    set_font(h.add_run(" of "))
    add_field(h,"SECTIONPAGES")
    tables=table_data()
    table_number=0
    captions={'alerts': 'Original alerts', 'vehicles': 'Initial vehicle locations', 'visibility': 'Boundary conventions for feasibility', 'grid': 'Observable stations on the common 0.25 m grid', 'p1': 'Best visible station for T1', 'bounds': 'T2 baselines, intersection angles and attained accuracy bounds', 'pair': 'Selected stations and travel times for T2', 'search': 'Schedule search stages', 'schedule': 'Observation starts for the optimized and nearest schedules', 'assignment': 'Frozen vehicle and station assignments', 'v4': 'Selected event times for V4', 'monte': 'Nonlinear quadrature and Monte Carlo checks', 'new_alerts': 'Representative additional alerts', 'states': 'Vehicle state at decision time', 'examples': 'Selected scenario scores', 'sensitivities': 'Results under the two readings of outage timing', 'decomposed': 'Reasons for the rescheduling wins', 'groups': 'Scenario counts by actual outage duration', 'checks': 'Verification by subproblem'}
    captions.update(v3="Selected event times for V3",
                    certificate="Lower bounds by number of vehicles used",
                    completion="Mean completion for the three policies",
                    sensitivities="Rescheduling wins, losses and ties against retention",
                    losses="Scenarios with later full-rescheduling starts")
    assert len(pages)==25
    for i, page in enumerate(pages):
        heading,*items=page.splitlines()
        hp=text(d,heading,size=16,bold=True,after=10,before=10)
        hp.style=d.styles["Heading 1"]
        hp.paragraph_format.keep_with_next=True
        hp.paragraph_format.page_break_before = i > 0
        for line in items:
            if not line.strip():
                continue
            if line.startswith("## "):
                p=text(d,line[3:],size=13,bold=True,after=7,before=6)
                p.paragraph_format.keep_with_next=True
            elif line.startswith("@eq "):
                text(d,line[4:],center=True,after=13,before=4)
            elif line.startswith("@figure "):
                filename,caption,*width=line[8:].split("|")
                pp=d.add_paragraph()
                pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
                pp.paragraph_format.keep_with_next=True
                pp.add_run().add_picture(str(ROOT/"paper_figures"/(filename+".png")),
                                         width=Inches(float(width[0]) if width else 4.85))
                text(d,caption,center=True,after=13)
            elif line.startswith("@table "):
                table_name=line.split()[1]
                values=tables[table_name]
                table_number += 1
                caption=text(d,f"Table {table_number}. {captions[table_name]}",bold=True,after=5,before=4)
                caption.paragraph_format.keep_with_next=True
                t=d.add_table(rows=len(values),cols=len(values[0]))
                t.style="Table Grid"
                widths = {"pair": (0.65, 0.85, 3.5, 1.1), "losses": (1.75, .65, 1.85, 1.85)}
                if table_name in widths:
                    t.autofit=False
                    for column, width in zip(t.columns, widths[table_name], strict=True):
                        column.width=Inches(width)
                        for cell in column.cells:
                            cell.width=Inches(width)
                t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                for ri, (r, vals) in enumerate(zip(t.rows,values)):
                    trPr=r._tr.get_or_add_trPr()
                    trPr.append(OxmlElement("w:cantSplit"))
                    for cell,val in zip(r.cells,vals):
                        p=cell.paragraphs[0]
                        p.paragraph_format.space_after=Pt(3)
                        p.paragraph_format.space_before=Pt(3)
                        p.paragraph_format.line_spacing=1.12
                        p.paragraph_format.keep_with_next=ri < len(values)-1
                        set_font(p.add_run(str(val)),bold=ri==0)
                        if ri==0:
                            shade=OxmlElement("w:shd")
                            shade.set(qn("w:fill"),"E9EDF0")
                            cell._tc.get_or_add_tcPr().append(shade)
                text(d,"",after=2).paragraph_format.line_spacing=0.5
            else:
                text(d,line)
    h1=d.styles["Heading 1"]
    h1.paragraph_format.page_break_before=False
    d.core_properties.author=""
    d.core_properties.last_modified_by=""
    d.core_properties.subject="2026 ShuWei Cup Problem B"
    d.core_properties.title=TITLE
    d.save(ROOT/"BSWBMCM2630751.docx")


if __name__=="__main__":
    main(Path(sys.argv[1]))

