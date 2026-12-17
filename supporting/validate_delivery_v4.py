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
"""Validate the rendered Word and the linked scenario appendix."""
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


def check_bounds(page):
    assert all(0<=b[0] and 0<=b[1] and b[2]<=page.rect.width and b[3]<=page.rect.height
               for b in page.get_text("blocks")),page.number+1


def contact(doc,path,columns):
    w,h=160,214
    panel=Image.new("RGB",(columns*w,((len(doc)+columns-1)//columns)*h),"#d9dfe4")
    draw=ImageDraw.Draw(panel)
    for i,page in enumerate(doc):
        pix=page.get_pixmap(matrix=fitz.Matrix(.23,.23),alpha=False)
        image=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
        x,y=i%columns*w,i//columns*h
        panel.paste(image,(x+12,y+16))
        draw.text((x+12,y+2),str(i+1),fill="black")
    panel.save(path)


def main():
    out=Path("qa")
    out.mkdir(exist_ok=True)
    doc=fitz.open("BSWBMCM2630751.pdf")
    assert len(doc)==27 and "Contents" in doc[1].get_text()
    assert "Page 1 of 25" not in doc[0].get_text()+doc[1].get_text()
    for page in doc:
        check_bounds(page)
    for n in range(1,26):
        page=doc[n+1]
        assert f"Page {n} of 25" in " ".join(page.get_text().split()),n
        page.get_pixmap(matrix=fitz.Matrix(1.25,1.25),alpha=False).save(str(out/f"body-{n:02}.png"))
    abstract=" ".join(doc[0].get_text().split())
    for value in ("10.835120","26.249965","54.356447","83.33%","49 wins","11 losses","36 wins"):
        assert value in abstract,value
    for n,value in ((10,"6,000"),(11,"26.249965"),(12,"2.840461"),(13,"36.934013"),(18,"2.840461"),
                    (21,"49 / 11 / 2"),(21,"36 / 5 / 2"),(22,"25.311709"),(23,"N2_only"),(24,"975")):
        assert value in " ".join(doc[n+1].get_text().split()),(n,value)
    assert [i+1 for i,p in enumerate(doc) if "36.934013" in p.get_text()]==[15]
    assert "historical 36.934013 s schedule" in doc[14].get_text()

    appendix=fitz.open("B_English_Scenario_Appendix.pdf")
    values=json.loads(Path("problem4_official.json").read_bytes())
    rows=values["scenarios"]+values["verification_scenarios"]
    marks=appendix.get_toc()
    assert len(appendix)==69 and len(marks)==66 and len(rows)==65
    links=[link for page in appendix for link in page.get_links()]
    destinations=[int(link["page"]) if isinstance(link["page"],str) else link["page"]+1 for link in links]
    assert len(links)==65 and set(destinations)==set(range(5,70))
    assert values["baseline_sha256"] in appendix[0].get_text()
    for (_,name,pageno),record in zip(marks[1:],rows,strict=True):
        assert name==record["id"]
        page=appendix[pageno-1]
        check_bounds(page)
        text=page.get_text()
        for i,(policy,label) in enumerate((("keep","Original retention"),("enhanced","Enhanced retention"),
                                          ("reschedule","Full rescheduling"))):
            row=record[policy]
            assert text.count(label)==2,(name,label)
            idx=text.index(label)
            sample=text[idx:idx+135]
            assert f'{row["t_last"]:.6f}' in sample,(name,label,row["t_last"],sample)
            assert f'{row["k"]}/{row["N"]}' in sample,(name,label)
    for n in (1,4,5,17,67,69):
        appendix[n-1].get_pixmap(matrix=fitz.Matrix(1.25,1.25),alpha=False).save(out/f"app-{n:02}.png")
    contact(doc,out/"body-contact.png",6)
    contact(appendix,out/"appendix-contact.png",12)
    print("Verified 25 numbered body pages, current summary and tables, 69 appendix pages, 65 working links and all 195 scenario-policy scores.")


if __name__=="__main__":
    main()
