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
"""论文随包交付的冻结基线及其字节级校验。"""
import hashlib
import json
from pathlib import Path

BASELINE_PATH = Path(__file__).resolve().with_name("frozen_baseline_full_grid.json")
EXPECTED_SHA256 = "CFF9212232F304F3E179DB392D51615185FE35186F1906C86B4446DC64A86F06"


class BaselineError(ValueError):
    """交接基线文件缺失或字节与论文版不符。"""


def load_paper_baseline() -> tuple[dict, str]:
    try:
        content = BASELINE_PATH.read_bytes()
    except FileNotFoundError as exc:
        raise BaselineError(
            f"缺少交接基线 {BASELINE_PATH}\n"
            f"预期 SHA-256 {EXPECTED_SHA256}\n实际值：文件缺失"
        ) from exc
    actual = hashlib.sha256(content).hexdigest().upper()
    if actual != EXPECTED_SHA256:
        raise BaselineError(
            f"交接基线 {BASELINE_PATH} 的 SHA-256 不匹配\n"
            f"预期 SHA-256 {EXPECTED_SHA256}\n实际 SHA-256 {actual}"
        )
    return json.loads(content), actual
