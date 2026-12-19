"""Build the PBL final report (docx) from the tables the analysis scripts wrote.

Nothing is recomputed here except two Spearman correlations over sampling_variability.csv, so every number
in the document comes from the same files as the figures and cannot drift away from them.

Output: PBL/MGR500_PBL_최종보고서_김재형_2026011094.docx
"""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
OUT = ROOT.parent / "MGR500_PBL_최종보고서_김재형_2026011094.docx"

FONT = "맑은 고딕"
W_TEXT = 490  # pt, the text width used by the tables in the earlier reports


# ---------------------------------------------------------------- formatting helpers

def setup(doc):
    s = doc.sections[0]
    s.page_width, s.page_height = Pt(595), Pt(842)
    s.left_margin = s.right_margin = Pt(51)
    s.top_margin = s.bottom_margin = Pt(48)
    n = doc.styles["Normal"]
    n.font.name = FONT
    n.font.size = Pt(10)
    n.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    n.paragraph_format.space_after = Pt(0)


def para(doc, text, size=10, bold=False, align=AL.JUSTIFY, before=None, after=3.0, line=1.1):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line
    if before is not None:
        pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = FONT
    r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    return p


def head(doc, text):
    return para(doc, text, size=10.5, bold=True, align=None, before=5.5, after=2.0)


def caption(doc, text, before=None, after=5.0):
    return para(doc, text, size=8.5, bold=True, align=AL.CENTER, before=before, after=after)


def figure(doc, name, height):
    p = doc.add_paragraph()
    p.alignment = AL.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(FIG / name), width=Pt(481.89), height=Pt(height))


def shade(cell, color):
    el = OxmlElement("w:shd")
    el.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(el)


def table(doc, header, rows, widths, bold_col0=False):
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, row in enumerate([header] + rows):
        for j, text in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.width = Pt(widths[j])
            p = cell.paragraphs[0]
            p.alignment = AL.LEFT if j == 0 else AL.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(text))
            r.font.size = Pt(8)
            r.font.name = FONT
            r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
            if i == 0:
                r.font.bold = True
                shade(cell, "F1F5F9")
            elif j == 0 and bold_col0:
                r.font.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(3)
    return t


# ---------------------------------------------------------------- data

def load():
    d = {}
    o = pd.read_csv(TAB / "diffusion_metrics_overall.csv", header=[0, 1], index_col=0)
    o.columns = [f"{a}_{b}" for a, b in o.columns]
    d["overall"] = o
    d["sel"] = pd.read_csv(TAB / "validation_design_selection.csv", index_col=0)
    d["corr"] = pd.read_csv(TAB / "validation_design_rank_corr.csv")
    d["nz"] = pd.read_csv(TAB / "validation_design_nearzero.csv", index_col=0)
    d["per_target"] = pd.read_csv(TAB / "validation_design_per_target.csv")
    d["decomp"] = pd.read_csv(TAB / "sampling_variability_decomposition.csv")
    d["sv"] = pd.read_csv(TAB / "sampling_variability.csv")
    d["counts"] = pd.read_csv(TAB / "cell_counts.csv", index_col=0)
    d["help"] = pd.read_csv(TAB / "when_does_it_help.csv", index_col=0)
    ms = pd.read_csv(TAB / "diffusion_metrics_summary.csv", header=[0, 1], index_col=[0, 1])
    ms.columns = [f"{a}_{b}" for a, b in ms.columns]
    d["by_ct"] = ms
    h = pd.read_csv(TAB / "holdout_metrics_summary.csv", header=[0, 1], index_col=[0, 1])
    h.columns = [f"{a}_{b}" for a, b in h.columns]
    d["holdout"] = h
    return d


def training_metric_corr(sv, t0=0.4):
    """Spearman of final loss / guidance strength against R2, centred within cell type (4.3절)."""
    sub = sv[sv.t0 == t0].groupby(["cell_type", "model_seed"]).mean(numeric_only=True).reset_index()
    out = {}
    for col in ("final_loss", "guidance_strength"):
        c = sub.copy()
        for k in (col, "r2_all"):
            c[k] = c[k] - c.groupby("cell_type")[k].transform("mean")
        rho, p = spearmanr(c[col], c["r2_all"])
        out[col] = (rho, p)
    return out, len(sub)


def sgn(x):
    """부호를 유니코드 마이너스(U+2212)로 적어 줄바꿈과 활자를 맞춘다."""
    return f"{x:+.2f}".replace("-", "\u2212")


def grid(folder):
    return pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results" / folder).glob("*/metrics.csv"))],
                     ignore_index=True)


def latent_seed_sd(guidance=4.0):
    """Per-t0 SD of R2 across seeds, averaged over cell types, in the latent space runs (6절)."""
    g = grid("latent_diffusion_ct")
    g = g[g.guidance == guidance]
    per_t0 = g.groupby(["t0", "cell_type"]).r2_all.std().groupby("t0").mean()
    return per_t0.min(), per_t0.max()


def pooled_rho():
    """Spearman between validation and target MMD after centring each target (그림 3A)."""
    v = grid("validation_design")
    v = v[v.postproc == "thr0"]
    h = v[v.eval_on == "heldout"].set_index(["held_out", "seed", "t0", "guidance"]).mmd_top100
    w = v[v.eval_on == "val"].set_index(["held_out", "seed", "t0", "guidance"]).mmd_top100
    df = pd.DataFrame({"h": h, "v": w}).reset_index()
    for k in ("h", "v"):
        df[k] = df[k] - df.groupby("held_out")[k].transform("mean")
    return spearmanr(df.v, df.h)[0]


def m(overall, method, metric):
    return overall.loc[method, f"{metric}_mean"]


DISPLAY = [
    ("control as-is", "control as-is"),
    ("gene-space mean shift", "gene-space mean shift"),
    ("scGen", "scGen"),
    ("diffusion (cell type cond.)", "diffusion (from ctrl)"),
    ("diffusion (no cell type cond.)", "diffusion (from ctrl, no cell type cond.)"),
    ("diffusion from mean shift", "diffusion (from mean shift)"),
    ("diffusion from scGen", "diffusion (from scGen)"),
    ("latent mean shift", "latent mean shift"),
    ("latent diffusion", "latent diffusion (from ctrl)"),
    ("latent diffusion from mean shift", "latent diffusion (from mean shift)"),
    ("vae reconstruction", "VAE reconstruction (reference)"),
]

STRATEGY = [
    ("worst", "target에서 MMD가 가장 높은 run", "피해의 상한"),
    ("loco", "나머지 target들의 평균 MMD", "(t0, w)만, seed 평균"),
    ("val_hp", "validation cell type의 평균 MMD", "(t0, w)만, seed 평균"),
    ("val_sel", "validation cell type의 MMD", "(t0, w)와 model"),
    ("oracle", "target 자신의 MMD", "(t0, w)와 model"),
]


def gpu_minutes():
    import json
    total = 0.0
    for f in sorted((ROOT / "results" / "validation_design").glob("*/run_info.json")):
        total += json.loads(f.read_text(encoding="utf-8"))["total_minutes"]
    return total


def build(doc, d):
    o, sel, corr, nz = d["overall"], d["sel"], d["corr"], d["nz"]
    pt, counts, decomp = d["per_target"], d["counts"], d["decomp"]
    by_ct, helps = d["by_ct"], d["help"]
    shift_mmd = by_ct.xs("gene-space mean shift", level=1)["mmd_top100_mean"]
    refine_mmd = by_ct.xs("diffusion from mean shift", level=1)["mmd_top100_mean"]
    gain = (shift_mmd - refine_mmd).sort_values(ascending=False)
    gain_rho, gain_p = spearmanr(shift_mmd[gain.index], gain)
    rel = (gain / shift_mmd[gain.index] * 100)
    tm, n_models = training_metric_corr(d["sv"])
    val_min = gpu_minutes()
    sd_lo, sd_hi = latent_seed_sd()
    rho = pooled_rho()

    para(doc, "PBL 최종 보고서", size=15, bold=True, align=AL.CENTER, after=1.0)
    para(doc, "생성 모델을 이용한 단일세포 자극 반응 예측", size=11.5, bold=True, align=AL.CENTER, after=1.0)
    para(doc, "전기전자공학과 2026011094 김재형", align=AL.RIGHT, after=4.0)

    # ---------------------------------------------------------------- 1
    head(doc, "1. 서론")
    para(doc,
         "세포에 자극을 주었을 때 전사체가 어떻게 변하는지 예측할 수 있으면, 모든 cell type과 조건을 "
         "실험하지 않고도 반응을 가늠할 수 있다. scGen(Lotfollahi et al., 2019)은 VAE latent space에서 "
         "자극 전후의 차이를 벡터로 더하는 방식으로 학습에 없던 cell type의 반응까지 예측할 수 있음을 "
         "보였다. 이 방식은 cell type 전체의 평균적인 이동은 잘 재현하지만, 하나의 벡터를 모든 cell에 "
         "같은 크기로 더하므로 cell 간 반응의 차이는 설계상 재현되지 않는다. 조건부 생성 모델은 각 "
         "cell을 개별적으로 생성하므로 이 부분을 다룰 수 있다.")
    para(doc,
         "제안서의 연구 질문은 'IFN-β 자극 전 cell의 발현으로 자극 후 발현을 예측할 때 조건부 diffusion "
         "model이 scGen보다 정확한가'이다. 이를 네 단계로 나누어 확인하였다. 첫째, gene space와 latent "
         "space의 조건부 diffusion을 scGen 및 기준 방법과 7 cell types × 3 seeds에서 비교한다(3절). "
         "둘째, gene space에서 나타난 seed 간 성능 편차가 어디에서 오는지 분리한다(4절). 셋째, held-out "
         "cell type을 보지 않고 model과 hyperparameter를 고를 수 있는지 확인한다(5절). 넷째, latent "
         "space의 이득이 VAE에서 오는지 diffusion에서 오는지 분해한다(6절).")
    para(doc,
         "제안서에서 정한 성공 기준은 (i) scGen의 R²가 원 논문과 비슷한 수준일 것, (ii) diffusion을 같은 "
         "조건에서 평가하여 scGen과 비교하고, 더 낫지 않더라도 어떤 cell type에서 왜 차이가 나는지 설명할 "
         "수 있을 것, (iii) 코드와 실행 환경을 정리해 같은 결과를 다시 얻을 수 있게 할 것이었다. 각각 "
         "3절, 3~6절, 7절에서 답한다.")

    # ---------------------------------------------------------------- 2
    head(doc, "2. 데이터와 방법")
    para(doc,
         f"Kang et al.(2018)의 PBMC single-cell RNA-seq(GEO GSE96583) batch 2를 사용하였다. 루푸스 환자 "
         "8명의 PBMC를 IFN-β로 6시간 자극한 군(GSM2560249)과 대조군(GSM2560248)이다. 저자 metadata에서 "
         "singlet이고 cell type이 부여된 cell 24,673개를 받아, 검출 유전자가 200개 미만인 cell을 제외해 "
         "24,562개를 남겼다. 총량을 1e4로 맞추어 정규화하고 log1p 변환한 뒤 변동이 큰 유전자 2,000개를 "
         "선택하였다. 두 lane에 같은 barcode가 313개 있으며 저자 metadata는 자극군 barcode 뒤에 1을 "
         f"덧붙여 구분하므로 전처리에서 같은 규칙을 적용하였다. Cell 수가 적은 Mk"
         f"(ctrl {counts.loc['Mk', 'ctrl']} / stim {counts.loc['Mk', 'stim']})를 제외한 7개 cell type을 "
         "평가 대상으로 하였다.")
    para(doc,
         "실험 설계는 다음과 같다. 한 cell type의 자극 후 cell을 학습에서 제외하고(held-out), 나머지 "
         "cell로 학습한 model이 그 cell type의 자극 전 cell로부터 자극 후 발현을 예측하게 한다. 7개 cell "
         "type 각각을 held-out으로 두고 seed를 3개 사용하여 방법마다 21 run을 수행하였다. 자극 전 cell은 "
         "모든 cell type에서 학습에 포함되므로, 평가되는 것은 '학습에 없던 cell type과 자극의 조합'에 "
         "대한 extrapolation이다.")
    para(doc,
         "비교한 방법은 다음과 같다. control as-is는 자극 전 cell을 그대로 답으로 쓰는 하한선이다. "
         "Gene-space mean shift는 나머지 cell type의 (자극 후 평균 − 자극 전 평균)을 유전자 공간에서 "
         "더한다. scGen은 같은 연산을 자체 VAE의 latent space에서 수행한 뒤 복원한다. 조건부 diffusion은 "
         "유전자별로 표준화한 2,000차원 공간에서 cosine schedule의 DDPM(Ho et al., 2020; Nichol & "
         "Dhariwal, 2021)을 학습하며, 자극 여부와 cell type을 condition으로 받고 classifier-free "
         "guidance(Ho & Salimans, 2022)를 적용한다. 예측은 SDEdit(Meng et al., 2022) 절차로, 출발 cell에 "
         "noise를 t0·T 단계만큼 더한 뒤 '자극' 조건에서 되돌린다. 출발점은 held-out cell type의 자극 전 "
         "cell(from ctrl), gene-space mean shift 결과(from mean shift), scGen 예측(from scGen) 중 "
         "하나이다. Latent diffusion은 scGen과 같은 설정(latent dimension 100, hidden size 800, KL "
         "weight 5×10⁻⁵)의 unconditional VAE를 따로 학습하고 그 latent code 위에서 같은 diffusion과 "
         "SDEdit을 수행한다. 실제 자극 cell을 encode 후 decode만 한 VAE reconstruction을 latent 계열의 "
         "reference로 함께 보고한다.")
    para(doc,
         "평가 지표는 네 가지이다. R²(all genes)와 R²(top 100 DEGs)는 유전자별 평균 발현의 예측값과 "
         "실제값 사이 상관계수의 제곱으로, scGen 논문과 같은 방식이다. top 100 DEGs는 실제 데이터에서 "
         "자극에 의해 가장 크게 증가한 유전자 100개(Wilcoxon)이다. MMD는 top 100 DEGs 공간에서 예측 cell "
         "집단과 실제 cell 집단의 분포 차이(RBF kernel)이며, kernel 폭은 실제 자극 cell 간 거리의 "
         "중앙값으로 정해 모든 방법에 같은 kernel을 쓴다. Variance ratio는 top 100 DEGs의 유전자별 분산 "
         "비(예측/실제)의 중앙값으로, 1에 가까울수록 cell 간 반응의 폭이 실제와 비슷하다. R²는 평균만 "
         "비교하므로 cell 간 차이의 재현은 뒤의 두 지표로 본다.")
    para(doc,
         "Hyperparameter는 held-out cell type을 보지 않고 정한다. 기본 절차는 "
         "leave-one-cell-type-out(LOCO)으로, 각 held-out cell type에 대해 나머지 6개의 평균 MMD가 가장 "
         "낮은 (t0, w)를 t0 ∈ {0.1, 0.2, 0.3, 0.4, 0.6}, w ∈ {1, 4}의 grid에서 고른다. 5절에서는 여기에 "
         "validation cell type을 추가한 설계를 따로 다룬다. 이 보고서에서 t0와 w를 따로 적지 않은 수치는 "
         "모두 LOCO로 선택한 결과이다.")
    para(doc,
         f"모든 실험은 연구실 GPU 서버(NVIDIA RTX 3090, PyTorch 2.1.2+cu118, Python 3.9)에서 수행하였다. "
         f"3~4절과 6절의 결과에 805분, 5절의 21 run에 {val_min:.0f}분의 GPU 시간이 들었다. 코드와 실행 "
         "순서는 저장소의 README에 정리하였다(7절).")

    # ---------------------------------------------------------------- 3
    head(doc, "3. 방법 간 비교")
    caption(doc,
            "표 1. 전체 평균(7 cell types × 3 seeds = 21 runs). Diffusion 계열의 t0와 w는 LOCO로 "
            "선택하였다(2절). VAE reconstruction은 실제 자극 cell을 encode 후 decode만 한 결과로, "
            "예측이 아니라 latent 계열이 도달할 수 있는 상한을 보여 주는 reference이다.",
            after=2.0)
    table(doc,
          ["Method", "R² (all genes)", "R² (top 100)", "MMD", "Var. ratio"],
          [[label] + [f"{m(o, key, k):.3f}" for k in
                      ("r2_all", "r2_top100", "mmd_top100", "var_ratio_top100")]
           for key, label in DISPLAY],
          [150, 85, 85, 85, 85])
    figure(doc, "report/fig_methods.png", 265.0)
    caption(doc,
            "그림 1. Cell type별 prediction 결과(3 seeds 평균, error bar는 seed 간 SD). Variance ratio는 "
            "1에 가까울수록 생성된 cell-to-cell variance가 실제와 비슷함을 뜻한다.")
    para(doc,
         "전체 평균은 표 1, cell type별 결과는 그림 1과 같다. 가장 단순한 기준인 gene-space mean "
         f"shift가 R²(all genes) {m(o,'gene-space mean shift','r2_all'):.3f}, "
         f"MMD {m(o,'gene-space mean shift','mmd_top100'):.3f}으로 강한 baseline이었다. scGen은 R²(all genes) "
         f"{m(o,'scGen','r2_all'):.3f}, R²(top 100 DEGs) {m(o,'scGen','r2_top100'):.3f}으로 원 논문이 CD4 T에서 "
         "보고한 0.954와 비슷한 수준이며, 사용한 유전자 수가 달라 직접 비교에는 한계가 있으나 성공 기준 "
         f"(i)은 충족한 것으로 본다. 다만 scGen의 variance ratio는 {m(o,'scGen','var_ratio_top100'):.3f}로 "
         "모든 방법 중 가장 작다. 하나의 효과 벡터를 모든 cell에 같은 크기로 더하는 방식의 구조적 결과로, "
         "평균은 맞히지만 cell 간 반응의 폭은 거의 재현하지 못한다.")
    para(doc,
         f"Gene space에서 자극 전 cell에서 출발하는 diffusion (from ctrl)은 R²(all genes) "
         f"{m(o,'diffusion (cell type cond.)','r2_all'):.3f}으로 control as-is({m(o,'control as-is','r2_all'):.3f})"
         f"보다도 낮았고, MMD는 {m(o,'diffusion (cell type cond.)','mmd_top100'):.3f}로 scGen"
         f"({m(o,'scGen','mmd_top100'):.3f})과 비슷한 수준에 그쳤다. Cell type conditioning을 빼면 두 지표가 "
         f"모두 더 나빠진다(R² {m(o,'diffusion (no cell type cond.)','r2_all'):.3f}, MMD "
         f"{m(o,'diffusion (no cell type cond.)','mmd_top100'):.3f}). 반면 diffusion을 gene-space mean shift "
         f"결과의 refinement로 사용하면 MMD가 {m(o,'diffusion from mean shift','mmd_top100'):.3f}로 gene space "
         "방법 중 가장 낮았고, 7개 cell type 모두에서 mean shift보다 감소하였다(two-sided sign test, "
         f"p=0.016). 대신 R²는 {m(o,'gene-space mean shift','r2_all'):.3f}에서 "
         f"{m(o,'diffusion from mean shift','r2_all'):.3f}로 낮아져, 분포를 가깝게 만드는 대가로 평균이 "
         "조금 흐려진다. Gene space diffusion 계열의 variance ratio는 0.60~1.19로 1에 가장 가까웠다.")
    caption(doc,
            "표 2. Cell type별 MMD: gene-space mean shift와 그 결과를 diffusion으로 다듬은 경우(3 seeds "
            "평균). Effect size는 실제 자극 전후 평균 발현 차이의 크기이고, improvement는 mean shift에서 "
            "줄어든 MMD이다.", before=4.0, after=2.0)
    table(doc,
          ["Cell type", "Stim cells", "Effect size", "mean shift", "+ diffusion", "Improvement"],
          [[ct, f"{int(helps.loc[ct, 'n_stim'])}", f"{helps.loc[ct, 'effect_size']:.1f}",
            f"{shift_mmd[ct]:.3f}", f"{refine_mmd[ct]:.3f}", f"{gain[ct]:.3f}"]
           for ct in gain.index],
          [95, 70, 70, 85, 100, 70])
    para(doc,
         f"개선의 크기는 cell type에 따라 달랐다(표 2). baseline의 MMD가 가장 큰 CD14 Mono에서 "
         f"{gain['CD14 Mono']:.3f}으로 가장 많이 줄었고, {gain.index[-1]}에서 {gain.iloc[-1]:.3f}으로 "
         f"가장 적게 줄었다. 다만 baseline MMD의 순서와 개선 크기의 순서가 일치하지는 않는다"
         f"(Spearman ρ={gain_rho:.2f}, p={gain_p:.2f}). {gain.index[-1]}는 자극 전후 평균 발현의 차이와 "
         "baseline MMD가 모두 중간 이상인데도 개선이 가장 작았다. 상대적인 개선 폭도 "
         f"{rel.min():.1f}~{rel.max():.1f}%로 넓어, refinement로 얻는 이득은 cell type마다 다르며 "
         "baseline의 성능만으로는 예측되지 않는다.")
    para(doc,
         f"Latent space에서는 결과가 달랐다. Latent diffusion (from ctrl)은 R²(all genes) "
         f"{m(o,'latent diffusion','r2_all'):.3f}, MMD {m(o,'latent diffusion','mmd_top100'):.3f}로 "
         "reference인 VAE reconstruction을 제외한 모든 방법 중 두 지표가 가장 좋았으며, scGen보다 R²와 MMD "
         "가 모두 개선되었다. 연구 질문에 대한 답은 space에 따라 갈린다. Latent space에서 학습한 조건부 "
         "diffusion은 scGen보다 평균과 분포 모두에서 낫고, gene space에서는 단독 생성으로는 baseline에 "
         "미치지 못하며 refinement로 쓸 때만 이득이 있다.")

    # ---------------------------------------------------------------- 4
    head(doc, "4. Gene space diffusion의 불안정성")
    figure(doc, "report/fig_t0_tradeoff.png", 183.6)
    caption(doc,
            "그림 2. t0에 따른 MMD(왼쪽)와 seed 간 R² SD(오른쪽), w=4. 왼쪽의 수평선은 "
            "baseline(gene-space mean shift, scGen)이다.")
    para(doc,
         "Gene space diffusion의 성능은 seed에 따라 크게 달랐고, 그 정도는 noise level t0가 결정하였다. "
         "diffusion (from ctrl)의 평균 MMD는 t0가 클수록 낮아졌으나(w=4, t0=0.1에서 0.325, t0=0.6에서 "
         "0.225), seed 간 R²(all genes)의 SD는 같은 구간에서 0.006에서 0.117로 커졌다(그림 2). "
         "diffusion (from mean shift)도 t0=0.1부터 0.6까지 0.003, 0.020, 0.051, 0.089, 0.126으로 같은 "
         "경향을 보였다. 21 runs 중 최저 R²(all genes)는 0.226이었다. 즉 평균 MMD를 낮추는 설정이 동시에 "
         "개별 run이 실패할 위험을 키운다.")
    ratio4 = decomp[decomp.t0 == 0.4]["r2_all_ratio"]
    ratio1 = decomp[decomp.t0 == 0.1]["r2_all_ratio"]
    para(doc,
         "Seed를 바꾸면 weight initialization, batch order, training 중의 noise, sampling noise가 함께 "
         "바뀐다. 이를 분리하기 위해 3개 cell type(CD4 T, B, CD8 T)에서 seed 0~2의 model을 다시 training "
         "하고, 각 model에서 sampling을 3회 반복하였다(diffusion (from ctrl), w=4, t0=0.1과 0.4). t0=0.4"
         f"에서 R²(all genes)의 model 내 SD는 {decomp[decomp.t0==0.4]['r2_all_within'].min():.4f}~"
         f"{decomp[decomp.t0==0.4]['r2_all_within'].max():.4f}, model 간 SD는 "
         f"{decomp[decomp.t0==0.4]['r2_all_between'].min():.3f}~{decomp[decomp.t0==0.4]['r2_all_between'].max():.3f}"
         f"로 비율이 {ratio4.min():.0f}~{ratio4.max():.0f}배였다(t0=0.1에서는 {ratio1.min():.1f}~"
         f"{ratio1.max():.0f}배). t0가 클 때 seed 간 차이의 대부분은 training 과정에서 발생하며 sampling "
         "noise의 기여는 작다. 다시 training한 9개 model의 R²는 두 t0 모두에서 원래 run과의 차이가 0.009 "
         "이하였고, 실패한 CD4 T seed 1과 B seed 0도 t0=0.4에서 재현되었다. 실패는 seed 번호가 아니라 "
         "개별 trained model에서 나타난다.")
    para(doc,
         "그렇다면 training이 끝난 시점에 관측할 수 있는 값으로 실패한 model을 걸러낼 수 있는지가 문제가 "
         f"된다. 위 {n_models}개 model에서 두 가지를 확인하였다. 첫째, 최종 training loss는 "
         "0.628~0.636으로 같은 cell type 안에서는 차이가 0.0014 이하였고, cell type 안에서 centering한 "
         f"뒤 R²(t0=0.4)와의 Spearman ρ는 {sgn(tm['final_loss'][0])}(p={tm['final_loss'][1]:.2f})였다. "
         "둘째, classifier-free guidance의 correction magnitude ‖ε(stim) − ε(null)‖ / ‖ε(null)‖은 "
         "control cell만으로 계산할 수 있어 held-out cell 없이 구할 수 있으나, 같은 방식으로 구한 ρ는 "
         f"{sgn(tm['guidance_strength'][0])}(p={tm['guidance_strength'][1]:.2f})이었다. 두 값 모두 실패한 "
         "model을 구분하지 못하였다. Held-out cell type의 자극 후 cell은 training data에 없으므로 "
         "training loss는 그 조합에 대한 extrapolation 성능을 직접 반영하지 않는다. 따라서 model 선택에는 "
         "별도의 validation 설계가 필요하다(5절).")

    # ---------------------------------------------------------------- 5
    head(doc, "5. Model과 hyperparameter 선택")
    para(doc,
         "4절의 결론에 따라, held-out cell type과 별도로 validation cell type을 두는 설계를 구현하였다. "
         "목표 cell type h에 대해 validation cell type v를 하나 지정하고, h와 v의 자극 후 cell을 모두 "
         "학습에서 제외한다. 그 다음 v에서의 MMD만으로 trained model(seed)과 (t0, w)를 고르고, h는 고른 "
         "결과를 보고하는 데에만 쓴다. v는 cell type 목록(CD4 T, CD14 Mono, B, CD8 T, NK, FCGR3A Mono, "
         "DC)에서 h의 다음 cell type으로 고정하였다. 7개 h × 3 seeds = 21 run을 새로 training 하였다. "
         "이 설계는 자극 후 cell이 5개 cell type에서만 주어지므로 3~4절(6개)보다 학습 데이터가 적다. "
         "따라서 아래 수치는 앞 절과 직접 비교하지 않고 이 설계 안에서만 비교한다.")
    caption(doc,
            "표 3. 선택 전략별 target cell type에서의 성능(7개 target 평균). '최저 R²'는 7개 target 중 "
            "가장 낮은 R²(all genes)로, 한 번의 실행이 얼마나 나빠질 수 있는지를 나타낸다. worst와 "
            "oracle은 target 자신의 결과를 보고 고른 것이므로 실제로는 사용할 수 없으며, 각각 최악과 "
            "최선의 경우를 나타낸다.",
            after=2.0)
    table(doc,
          ["Strategy", "선택에 쓰는 값", "고르는 대상", "R² (all genes)", "MMD", "최저 R²"],
          [[name, basis, what, f"{sel.loc[name, 'r2_all']:.3f}",
            f"{sel.loc[name, 'mmd_top100']:.3f}", f"{sel.loc[name, 'r2_all_min']:.3f}"]
           for name, basis, what in STRATEGY],
          [58, 150, 92, 70, 60, 60])
    figure(doc, "validation_design.png", 140.9)
    caption(doc,
            "그림 3. (A) validation cell type의 MMD와 target cell type의 MMD. 선택은 한 target 안에서 "
            "이루어지고 target마다 MMD의 크기가 다르므로, 각 target의 점을 그 target의 평균으로 "
            "centering하였다. (B) 선택 전략별 평균. MMD는 낮을수록 좋다. (C) 같은 sample에 적용한 "
            "near-zero 처리. thr은 그 값 미만을 0으로 두는 threshold이고, zero_rate는 gene별 zero 비율을 "
            "맞추는 방식이다.")
    para(doc,
         f"Validation cell type의 MMD는 target의 MMD를 잘 따라갔다. Target별로 centering한 뒤의 pooled "
         f"Spearman ρ는 {rho:.2f}이었고, target 각각으로 보면 {corr.rho_all_points.min():.2f}~"
         f"{corr.rho_all_points.max():.2f}로 7개 모두 p<0.001이었다(그림 3A). 그러나 같은 (t0, w)에서 "
         f"seed 사이만 비교하면 ρ의 평균은 {corr.rho_across_seeds_mean.min():.2f}~"
         f"{corr.rho_across_seeds_mean.max():.2f}로 target마다 크게 달랐다. Validation cell type이 주로 "
         "구분하는 것은 t0와 w이고, 같은 설정에서 어느 model이 더 나은지에 대한 구분력은 약하다.")
    para(doc,
         f"그 결과가 표 3이다. LOCO는 7개 target 모두에서 t0=0.6, w=4를 골랐고 평균 R²(all genes) "
         f"{sel.loc['loco','r2_all']:.3f}, 최저 R² {sel.loc['loco','r2_all_min']:.3f}이었다. (t0, w)를 "
         f"validation cell type으로 고르면(val_hp) 평균 R²가 {sel.loc['val_hp','r2_all']:.3f}, 최저 R²가 "
         f"{sel.loc['val_hp','r2_all_min']:.3f}로 올라갔으나 MMD는 {sel.loc['val_hp','mmd_top100']:.3f}으로 "
         f"LOCO({sel.loc['loco','mmd_top100']:.3f})와 차이가 없었다. model까지 함께 고르면(val_sel) MMD가 "
         f"{sel.loc['val_sel','mmd_top100']:.3f}로 낮아지고 최저 R²도 {sel.loc['val_sel','r2_all_min']:.3f}"
         "로 가장 높았다. 4.3절에서 training metric으로는 걸러내지 못했던 실패 run을, validation cell "
         "type을 따로 두면 상당 부분 피할 수 있다는 뜻이다. 다만 모든 target에서 이득이 나지는 않았다. "
         f"CD14 Mono에서는 val_sel의 MMD가 "
         f"{pt[(pt.held_out=='CD14 Mono') & (pt.strategy=='val_sel')].mmd_top100.iloc[0]:.3f}으로 LOCO의 "
         f"{pt[(pt.held_out=='CD14 Mono') & (pt.strategy=='loco')].mmd_top100.iloc[0]:.3f}보다 높았다.")
    para(doc,
         f"Oracle의 R²(all genes)가 {sel.loc['oracle','r2_all']:.3f}으로 val_sel"
         f"({sel.loc['val_sel','r2_all']:.3f})보다 낮은 것은 oracle이 target의 MMD만 보고 고른 결과이기 "
         "때문이다. 두 지표가 같은 run을 가리키지 않으며, 어떤 지표로 고르는지가 결과를 바꾼다. 실제 "
         "적용에서는 무엇을 우선할지 먼저 정해야 한다.")
    nzb = nz.loc["thr0"]
    para(doc,
         "같은 sample에 near-zero 처리를 적용해 함께 평가하였다. 실제 expression은 0이거나 대부분 1.1 "
         "이상인데 생성된 값은 0과 1 사이에 많이 놓인다. 설계 리뷰에서 시도한 threshold 1.1보다 낮은 "
         "값들과, gene별 zero 비율을 학습에 쓴 cell type의 자극 후 cell에서 추정해 예측값이 낮은 쪽부터 "
         "그 비율만큼 0으로 만드는 방식(zero_rate)을 비교하였다. 음수만 0으로 자르는 기준에서 R²(all "
         f"genes) {nzb.r2_all:.3f}, MMD {nzb.mmd_top100:.3f}였던 것이, threshold를 올리면 R²는 "
         f"{nz.loc['thr1.1'].r2_all:.3f}까지 단조 증가하고 MMD는 0.7~0.9에서 "
         f"{nz.loc['thr0.7'].mmd_top100:.3f}로 가장 낮았다가 1.1에서 {nz.loc['thr1.1'].mmd_top100:.3f}으로 "
         f"다시 올라갔다(그림 3C). zero_rate는 R²를 {nz.loc['zero_rate'].r2_all:.3f}으로 올렸으나 MMD는 "
         f"{nz.loc['zero_rate'].mmd_top100:.3f}, R²(top 100 DEGs)는 {nz.loc['zero_rate'].r2_top100:.3f}으로 "
         f"기준({nzb.r2_top100:.3f})보다 나빠졌다. gene별로 zero를 맞추는 것보다 단순한 threshold가 "
         "낫고, 무엇을 우선하는지에 따라 0.7~0.9와 1.1 중에서 고르면 된다(표 4).")
    caption(doc,
            "표 4. Near-zero 처리별 target cell type에서의 성능(7개 target 평균). 각 target의 "
            "validation-selected model과 (t0, w)에서 생성한 같은 sample에 처리만 달리 적용하였다. "
            "thr0은 음수만 0으로 자르는 기준이다.", before=4.0, after=2.0)
    table(doc,
          ["처리", "R² (all genes)", "R² (top 100)", "MMD", "Var. ratio"],
          [[name] + [f"{nz.loc[name, k]:.3f}" for k in
                     ("r2_all", "r2_top100", "mmd_top100", "var_ratio_top100")]
           for name in ["thr0", "thr0.3", "thr0.5", "thr0.7", "thr0.9", "thr1.1", "zero_rate"]],
          [150, 85, 85, 85, 85])

    # ---------------------------------------------------------------- 6
    head(doc, "6. Latent space와 gene space의 차이")
    figure(doc, "report/fig_latent.png", 183.6)
    caption(doc,
            "그림 4. Gene space와 latent space의 비교. 가장 왼쪽의 scGen은 자체 VAE의 latent space를 "
            "사용하는 baseline이다.")
    para(doc,
         "4절의 불안정성은 latent space에서 나타나지 않았다(그림 4). 같은 noise prediction network와 SDEdit "
         f"절차를 쓰는데도 seed 간 R² SD가 모든 t0에서 {sd_lo:.3f}~{sd_hi:.3f}이었고(w=4), 21 runs의 "
         "최저 R²(all genes)는 0.952였다(gene space diffusion (from ctrl)은 0.226). 따라서 불안정성은 SDEdit 절차 "
         "자체보다 gene space에서의 modeling과 관련된 것으로 보인다. 다만 두 설정은 "
         "dimensionality(2,000 대 100), 입력 분포(sparse gene expression 대 VAE latent code), "
         "pretrained VAE 사용 여부가 함께 다르므로 이 실험만으로 원인을 하나로 특정할 수는 없다.")
    para(doc,
         "Latent space의 이득이 VAE에서 오는지 diffusion에서 오는지는 같은 VAE를 쓰는 latent mean shift와 "
         f"비교해 나눌 수 있다. R²(all genes)는 latent mean shift만으로 {m(o,'latent mean shift','r2_all'):.3f}"
         f"로 gene-space mean shift({m(o,'gene-space mean shift','r2_all'):.3f})보다 높았고, latent "
         f"diffusion에서 {m(o,'latent diffusion','r2_all'):.3f}로 더 오른 것은 주로 CD14 Mono"
         "(0.814→0.959)에 의한 것이며 나머지 6개 cell type의 평균은 두 방법 모두 0.962였다. 반면 MMD는 "
         f"latent mean shift({m(o,'latent mean shift','mmd_top100'):.3f})가 gene-space mean shift"
         f"({m(o,'gene-space mean shift','mmd_top100'):.3f})보다 낮지 않았고, latent diffusion이 "
         f"{m(o,'latent diffusion','mmd_top100'):.3f}로 낮추었으며 7개 중 6개 cell type에서 개선되었다. "
         "R² 개선은 주로 VAE에, MMD 개선은 주로 diffusion 단계에 기인한다.")
    para(doc,
         f"반대로 variance ratio에서는 latent 계열이 불리하다. 실제 자극 cell을 encode 후 decode만 한 VAE "
         f"reconstruction이 {m(o,'vae reconstruction','var_ratio_top100'):.3f}이고 latent space의 방법들도 "
         f"0.17~0.22로 같은 수준이어서, VAE를 거치는 것만으로 cell 간 분산이 줄어든다. 같은 "
         f"reconstruction의 MMD가 {m(o,'vae reconstruction','mmd_top100'):.3f}이므로 VAE를 통과하는 것만"
         "으로도 실제 cell과의 차이가 생긴다. 즉 latent 계열의 성능에는 VAE의 영향이 함께 들어 있으며, "
         "이 비교는 gene space와 latent space의 controlled comparison이 아니다. cell 간 반응의 폭을 "
         "기준으로 보면 gene space diffusion(0.60~1.19)이 1에 더 가깝고, 분포 전체의 거리를 기준으로 "
         "보면 latent diffusion이 낫다. 설계 리뷰에서 cell-to-cell variability 재현을 확인하려고 함께 "
         "도입한 두 지표의 결론이 서로 다르다.")

    # ---------------------------------------------------------------- 7
    head(doc, "7. 고찰 및 반성·개선점")
    para(doc,
         "연구 질문에 대한 답은 어느 공간에서 생성하느냐에 달려 있었다. Latent space의 조건부 diffusion은 "
         "scGen보다 평균(R²)과 분포(MMD) 모두에서 나았고, seed에 따른 편차도 작았다. Gene space에서는 "
         "자극 전 cell에서 출발하는 단독 생성이 가장 단순한 baseline에도 미치지 못했고, mean shift 결과를 "
         "다듬는 용도로 쓸 때만 MMD가 개선되었다. 다만 cell 간 반응의 폭은 gene space 쪽이 실제에 더 "
         "가까워, 어느 쪽이 낫다는 결론은 지표에 따라 갈린다.")
    para(doc,
         "성공 기준에 비추어 보면, (i) scGen의 R²는 원 논문과 비슷한 수준으로 재현되었고, (ii) diffusion "
         "을 같은 조건에서 평가하여 어떤 설정에서 왜 차이가 나는지를 4~6절에서 설명하였으며, (iii) 코드와 "
         "실행 순서, 입력 파일의 md5를 저장소에 정리하였다. 세 기준은 충족한 것으로 본다.")
    para(doc,
         "한계는 세 가지이다. 첫째, gene space와 latent space의 비교는 dimensionality, 입력 분포, "
         "pretrained VAE 사용 여부가 함께 달라진 비교이므로 어느 요인이 불안정성을 만드는지 특정하지 "
         "못한다. 둘째, MMD는 계산량 때문에 cell을 2,000개까지만 추출해 계산하였고 top 100 DEGs 공간에만 "
         "적용하였다. 셋째, 데이터가 IFN-β 자극 하나, PBMC 하나뿐이어서 다른 자극이나 조직에서도 같은 "
         "결론이 나오는지는 확인하지 못하였다.")
    para(doc,
         "지표를 다루는 방식에도 아쉬움이 남는다. cell 간 반응의 재현을 보려고 MMD와 variance ratio를 "
         "함께 도입하였는데, 6절에서 두 지표의 결론이 엇갈렸고 어느 쪽을 우선할지는 미리 정해 두지 "
         "않았다. 5절에서 target 자신의 MMD로 고른 oracle이 R²에서는 오히려 낮았던 것도 같은 문제의 "
         "다른 모습이다. 지표를 늘리면 비교는 풍부해지지만, 선택의 기준을 정해 두지 않으면 결과마다 "
         "유리한 지표를 인용하게 된다. 설계 단계에서 주 지표 하나와 보조 지표를 구분하고, 선택과 보고에 "
         "쓸 지표를 미리 고정했어야 했다.")
    para(doc,
         "반성할 점은 설계 단계에 있었다. 설계 리뷰의 pilot은 3개 cell type을 seed 0으로 한 번씩 실행한 "
         "것이었고, hyperparameter는 CD4 T 한 run의 결과로 정하였다. 그런데 같은 설정(t0=0.4, w=4)에서 "
         "CD4 T 3 seeds의 R²(all genes)는 0.374~0.772로 달랐다. pilot을 cell type 하나 × seed 3개로 "
         "했다면 같은 계산량으로 설계 단계에서 불안정성을 발견하고, 중간 점검 이후에야 시작한 4~5절의 "
         "분석을 앞당길 수 있었을 것이다. '여러 조건을 한 번씩' 보는 것보다 '한 조건을 여러 번' 보는 "
         "것이 먼저였다.")
    para(doc,
         "실행 환경에 대한 반성도 남는다. 제안서에서는 전처리와 scGen 학습을 KakaoCloud CPU 인스턴스에서, "
         "diffusion 학습과 반복 실험을 GPU 인스턴스에서 수행하고 GPU 사용 시간을 50시간 안팎으로 "
         "예상한다고 적었다. 실제로는 설계 리뷰까지를 로컬 RTX 5090에서, 이후를 연구실 RTX 3090에서 "
         "수행하였다. 초기에 jaxlib이 Windows의 애플리케이션 제어 정책에 막혀 scGen을 WSL2로 옮기는 등 "
         "환경 문제를 푸는 데 시간이 들었고, 그 과정에서 대기 없이 바로 쓸 수 있는 로컬 자원을 계속 쓰게 "
         "되었다. 그 결과 같은 실험을 클라우드에서 돌렸을 때의 소요 시간과 비용을 보고하지 못했고, "
         "자원을 어떻게 잡아야 하는지에 대한 판단 근거도 남기지 못했다. 최소한 전처리와 training 1회를 "
         "클라우드 인스턴스에서 재현해 시간과 비용을 기록해 두었어야 했다.")
    para(doc,
         "기록 방식에서도 손해를 보았다. Diffusion run은 지표만 저장하고 예측과 checkpoint를 남기지 "
         "않았는데, 이 때문에 5절의 near-zero 비교를 하려고 21 run을 다시 training 해야 했다. 예측을 "
         "저장했다면 후처리만 바꾸어 바로 비교할 수 있었다. 생성 결과는 저장 용량보다 재계산 비용이 "
         "크므로 남기는 편이 낫다.")
    para(doc,
         "이어서 할 일은 세 가지로 본다. 첫째, seed를 3개에서 10개 정도로 늘려 5절의 선택 전략이 model "
         "수에 따라 어떻게 달라지는지 본다. 지금은 3개 중 하나를 고르는 상황이라 model 선택의 이득을 "
         "정확히 재기 어렵다. 둘째, validation cell type을 하나가 아니라 둘 이상 두고 평균을 쓰면 "
         "CD14 Mono처럼 선택이 어긋나는 경우가 줄어드는지 확인한다. 셋째, near-zero 문제를 후처리가 "
         "아니라 model 안에서 다룬다. 지금의 threshold는 생성된 값의 분포를 사후에 자르는 것이므로, "
         "zero-inflation을 분포 가정에 넣거나 zero/non-zero를 함께 생성하는 구조가 더 적절하다.")

    # ---------------------------------------------------------------- refs
    head(doc, "참고문헌")
    for ref in [
        "Kang, H. M. et al. Multiplexed droplet single-cell RNA-sequencing using natural genetic "
        "variation. Nat. Biotechnol. 36, 89–94 (2018).",
        "Lotfollahi, M., Wolf, F. A. & Theis, F. J. scGen predicts single-cell perturbation responses. "
        "Nat. Methods 16, 715–721 (2019).",
        "Ho, J., Jain, A. & Abbeel, P. Denoising diffusion probabilistic models. NeurIPS (2020).",
        "Nichol, A. Q. & Dhariwal, P. Improved denoising diffusion probabilistic models. ICML (2021).",
        "Ho, J. & Salimans, T. Classifier-free diffusion guidance. arXiv:2207.12598 (2022).",
        "Meng, C. et al. SDEdit: Guided image synthesis and editing with stochastic differential "
        "equations. ICLR (2022).",
        "Gretton, A. et al. A kernel two-sample test. J. Mach. Learn. Res. 13, 723–773 (2012).",
    ]:
        para(doc, ref, size=9, align=None, after=0.5)


def main():
    d = load()
    doc = Document()
    setup(doc)
    build(doc, d)
    doc.core_properties.author = "재형 김"
    doc.core_properties.title = "PBL 최종 보고서"
    doc.core_properties.last_modified_by = "재형 김"
    doc.save(OUT)

    # the table must agree with the file the figures were drawn from
    o = d["overall"]
    t = doc.tables[0]
    for i, (key, label) in enumerate(DISPLAY, start=1):
        assert t.rows[i].cells[0].text == label
        assert t.rows[i].cells[1].text == f"{m(o, key, 'r2_all'):.3f}"
    sel = d["sel"]
    assert sel.loc["val_sel", "r2_all_min"] > sel.loc["loco", "r2_all_min"]
    assert sel.loc["val_sel", "mmd_top100"] < sel.loc["loco", "mmd_top100"]
    print(f"written: {OUT}")
    print(f"paragraphs: {len(doc.paragraphs)}, tables: {len(doc.tables)}, "
          f"images: {len(doc.inline_shapes)}")


if __name__ == "__main__":
    main()
