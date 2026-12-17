"""
[17 viz] 보고서·포트폴리오용 그림 (PNG). 원본 데이터 없이 result/stats 의 집계 결과만 사용합니다.

 01_funnel.png            전처리 단계별 트립 수
 02_dong_ratio_map.png    법정동별 '대중교통 ÷ 실제' 비율 지도 + 전체보다 유의하게 불리한 동 테두리
 03_region_ratio.png      서울·인천·경기 비율(가중 중앙값): 전체 트립 vs 대중교통 정황 트립, 서울 대비 배수 95% CI
 04_timeband_ratio.png    출발 시간대별 비율 중앙값
 05_priority_top15.png    개선 우선순위 Top 15 (이용자 영향), 처방 유형 표시
 06_route_overlap.png     가설 B: 추천 묶음(최대 6개) 안 비율 vs 최단 경로 1개·무작위 기준, 지역별
 07_access_wait.png       보조 지표: 탑승 전 접근·대기(분), 지역별·시간대별
 08_time_loss.png         보조 지표: 대중교통 정황 트립 중 실제가 추천보다 느린 비율과 손실(분), 지역별
색: 기준 팔레트 · 순서 고정 · 순차형(지도)은 파랑 한 색 밝음→어둠

 비율 = 주 지표(최단 도착 경로의 첫 탑승 ~ 터미널 2km 진입 ÷ 실제 새 출발 ~ 2km 진입).
 그림 속 숫자(기준 비율, 불리 동 수, 배수, 검정 통계량 등)도 모두 result/stats 에서 읽어 적습니다.
 01_funnel 의 단계별 트립 수만 고정값입니다(전처리 규칙을 바꾸면 함께 고칠 것).

 입력: result/stats/*.csv, data/csv/metrics/trip_metrics.csv, data/open/emd_WGS84.json
 출력: result/figures/*.png
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.patches import Patch

from src.metrics.trip_metrics import MAIN_RATIO
from src.stats.priority import SLOW_X
from src.storage import read_table
from src.report import StepReport

OUT = Path("result/figures")
STATS_DIR = Path("result/stats")
EMD = Path("data/open/emd_WGS84.json")
SURF = "#fcfcfb"     # 배경
INK = "#0b0b0b"      # 본문 글자
INK2 = "#52514e"     # 보조 글자
GRID = "#e4e3df"     # 격자선
SER = ["#2a78d6", "#eb6834", "#1baf7a"]           # 범주형 1~3번 (고정 순서)
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
NODATA = "#ecebe7"
plt.rcParams.update({
    "font.family": ["Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "sans-serif"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURF,
    "axes.facecolor": SURF,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})


def save(fig, name, note):
    """그림 아래에 설명(출처·주의)을 달고 PNG 로 저장."""
    fig.text(0.01, -0.04, note, fontsize=8.5, color=INK2, ha="left", va="top")
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def funnel():
    """01 전처리 단계별 트립 수 (가로 막대). 숫자는 funnel.csv·refine_summary.csv 의 결과값."""
    steps = [
        ("원본 트립(11일)", 233825),
        ("육지 출발 → 공항 도착", 58721),
        ("스파이크 정제", 58593),
        ("출발·도착 재정의·이상 처리", 54055),
        ("API 표본(528개 동 × 20)", 10560),
    ]
    labels = [label for label, _ in steps]
    counts = [count for _, count in steps]

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ypos = np.arange(len(steps))[::-1]          # 첫 단계가 맨 위
    ax.barh(ypos, counts, color=SER[0], height=0.55)
    for bar_y, count in zip(ypos, counts):
        ax.text(count + 3000, bar_y, f"{count:,}", va="center", fontsize=10, color=INK)
    ax.set_yticks(ypos, labels)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("전처리 단계별 트립 수", loc="left", fontsize=13, fontweight="bold")
    save(fig, "01_funnel.png", "원본의 60%(140,902건)는 공항 안 이동(운서동 출발)이라 제외. 출처: LG U+ 유동인구 2024-08 11일")


def dong_map():
    """02 법정동 지도: 색 = 비율 중앙값(구간별 7단계), 빨간 테두리 = A2 '전체보다 유의하게 불리'."""
    dong = read_table(STATS_DIR / "a1_a2_by_dong.csv").set_index("ori_emd_cd")
    geojson = json.loads(EMD.read_text(encoding="utf-8"))
    bounds = [0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 7.0]     # 맨 아래 칸 = 실제보다 빠름(1.0 미만), 맨 위 칸 = 2.5배 이상
    cmap = LinearSegmentedColormap.from_list("b", SEQ, N=len(SEQ))
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.set_facecolor("#e8f0f8")                  # 바다

    polys, cols, sig = [], [], []                # 다각형, 채움색, 유의하게 불리한 동 다각형
    for feat in geojson["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        emd_cd = feat["properties"]["EMD_CD"]
        if geom["type"] == "Polygon":
            rings = [geom["coordinates"]]
        else:                                    # MultiPolygon
            rings = geom["coordinates"]
        for poly in rings:
            outer = np.array(poly[0])[:, :2]     # 바깥 테두리만 그림
            polys.append(outer)
            if emd_cd not in dong.index:
                cols.append(NODATA)
                continue
            ratio = np.clip(dong.loc[emd_cd, "비율 중앙값"], 0.5, 6.99)
            cols.append(cmap(norm(ratio)))
            if dong.loc[emd_cd, "전체보다 유의하게 불리"]:
                sig.append(outer)

    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=SURF, linewidths=0.25))
    ax.add_collection(PolyCollection(sig, facecolors="none", edgecolors="#e34948", linewidths=1.1))
    for term, (lat, lon) in {"T1": (37.449, 126.4505), "T2": (37.4692, 126.433)}.items():
        ax.plot(lon, lat, "s", color=INK, ms=6)
        ax.text(lon + 0.02, lat, term, fontsize=9, va="center")

    ax.set_xlim(126.35, 127.6)
    ax.set_ylim(36.9, 37.95)
    ax.set_aspect(1 / np.cos(np.radians(37.45)))   # 위도 37.45° 에서 가로·세로 거리 비율 맞춤
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    scalar_map = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(scalar_map, ax=ax, shrink=0.55, pad=0.01, ticks=bounds[:-1])
    cbar.set_ticklabels(["1.0 미만"] + [f"{bound:.2f}" for bound in bounds[1:-2]] + ["2.50+"])
    cbar.set_label("대중교통(첫 탑승 ~ 터미널 2km) ÷ 실제 소요 · 중앙값", color=INK2)
    cbar.outline.set_visible(False)

    ref = read_table(STATS_DIR / "robustness.csv").iloc[0]["기준 비율(가중 중앙값)"]   # 주 지표 수도권 전체 기준
    n_worse = int(dong["전체보다 유의하게 불리"].sum())
    ax.plot([], [], color="#e34948", lw=1.5, label=f"수도권 전체({ref:.2f}배)보다 유의하게 불리 ({n_worse}개 동, BH q<0.05)")
    ax.plot([], [], "s", color=NODATA, ms=9, label="표본 20건 미만(분석 제외)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0), frameon=False, fontsize=9.5)
    ax.set_title("출발 법정동별 공항 접근 대중교통 격차", loc="left", fontsize=14, fontweight="bold")
    save(fig, "02_dong_ratio_map.png", "528개 법정동 × 20 트립. 1.0 = 실제 이동과 같음. 실제 이동에는 자가용·택시 포함")


def region():
    """03 서울·인천·경기 비율(가중 중앙값): 전체 트립과 대중교통 정황 트립을 나란히, 서울 대비 배수의 95% CI."""
    tbl = read_table(STATS_DIR / "a6_transit_regions.csv")
    tbl = tbl[tbl["지역"].isin(["서울", "인천", "경기"])]
    groups = [("전체 트립", "전체 트립 (자가용·택시 포함)"), ("대중교통 정황 트립", "대중교통 정황 트립 (정류장·역 체류)")]
    fig, ax = plt.subplots(figsize=(7, 3.9))
    xpos = np.arange(3)
    bar_w = 0.36
    for i, (key, lab) in enumerate(groups):
        sub = tbl[tbl["대상"] == key].set_index("지역").loc[["서울", "인천", "경기"]]
        shift = (i - 0.5) * bar_w
        values = sub["비율(가중 중앙값)"].to_numpy()
        ax.bar(xpos + shift, values, bar_w * 0.92, color=SER[0] if i == 0 else "#9cc2ee", label=lab)
        seoul = values[0]
        for j, (value, ci_lo, ci_hi) in enumerate(zip(values, sub["배수 CI 하한"], sub["배수 CI 상한"])):
            top = value
            if j > 0 and pd.notna(ci_lo):                      # 서울 대비 배수 CI 를 비율 단위로
                lo, hi = ci_lo * seoul, ci_hi * seoul
                ax.errorbar(j + shift, value, yerr=[[max(value - lo, 0)], [max(hi - value, 0)]], color=INK, capsize=4, lw=1.2)
                top = max(hi, value)
            ax.text(j + shift, top + 0.05, f"{value:.2f}", ha="center", fontsize=10, color=INK)
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.set_xticks(xpos, ["서울", "인천", "경기"])
    ax.set_ylim(0, 1.9)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("지역별 대중교통 ÷ 실제 소요: 경기만 이용자 기준으로도 불리", loc="left", fontsize=13, fontweight="bold")
    full = tbl[tbl["대상"] == "전체 트립"].set_index("지역")
    tr = tbl[tbl["대상"] == "대중교통 정황 트립"].set_index("지역")
    note = (f"점선 = 실제와 같음(1.0). 선 = 서울 대비 배수 95% CI(동 단위 클러스터 부트스트랩). "
            f"경기/서울 {full.loc['경기', '서울 대비 배수']:.2f}배 → 정황 트립 {tr.loc['경기', '서울 대비 배수']:.2f}배")
    save(fig, "03_region_ratio.png", note)


def timeband():
    """04 출발 시간대(5구간)별 비율 중앙값."""
    bands = read_table(STATS_DIR / "a4_timebands.csv")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xpos = np.arange(len(bands))
    ax.bar(xpos, bands["비율중앙값"], color=SER[0], width=0.55)
    for i, (value, n_trips) in enumerate(zip(bands["비율중앙값"], bands["트립"])):
        ax.text(i, value + 0.05, f"{value:.2f}배", ha="center", fontsize=11)
        ax.text(i, 0.08, f"{n_trips:,}건", ha="center", fontsize=8.5, color="white")
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.set_xticks(xpos, bands["band"])
    ax.set_ylim(0, 2.4)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("출발 시간대별 대중교통 ÷ 실제 소요 (중앙값)", loc="left", fontsize=13, fontweight="bold")
    note = (f"탑승 후 구간만 비교해도 새벽·심야가 낮보다 불리 (탑승 전 대기는 07 그림). "
            f"Kruskal–Wallis H={bands['KW H'].iloc[0]:.0f}, p<0.001")
    save(fig, "04_timeband_ratio.png", note)


def priority():
    """05 개선 우선순위 Top 15 (A·B 둘 다 = 주황, A 만 = 파랑)."""
    top = read_table(STATS_DIR / "final_priority.csv")
    top = top[top["결론"].isin(["개선 우선(A·B)", "소요시간 격차(A)"])]
    top = top.sort_values("이용자 영향(하루)", ascending=False).head(15)
    top = top[::-1]                              # 가로 막대는 아래부터 그려지므로 1위가 맨 위에 오도록 뒤집음

    fig, ax = plt.subplots(figsize=(8.5, 6))
    colors = np.where(top["결론"] == "개선 우선(A·B)", SER[1], SER[0])
    ypos = np.arange(len(top))
    ax.barh(ypos, top["이용자 영향(하루)"], color=colors, height=0.6)
    bar_values = zip(top["이용자 영향(하루)"], top["비율 중앙값"], top["차이 중앙값(분)"])
    for bar_y, (value, ratio, gap) in enumerate(bar_values):
        ax.text(value + top["이용자 영향(하루)"].max() * 0.015, bar_y, f"{value:.1f}건 · {ratio:.2f}배 · +{gap:.0f}분", va="center", fontsize=9, color=INK2)
    ax.set_yticks(ypos, [f"{sgg} {dong}" for sgg, dong in zip(top["시군구"], top["동"])])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    legend_items = [
        Patch(color=SER[1], label="소요시간 격차 + 추천 경로 밖 이동 (가설 A·B)"),
        Patch(color=SER[0], label="소요시간 격차만 (가설 A)"),
    ]
    ax.legend(handles=legend_items, loc="lower right", frameon=False, fontsize=9.5)
    ax.set_title("개선 우선순위 Top 15", loc="left", fontsize=13, fontweight="bold")
    note = (f"막대 = 이용자 영향: 대중교통 이용자(정류장·역 체류 트립) 중 {SLOW_X}배 이상 느린 하루 트립 수 추정 "
            f"(하루 관측 트립 × 정황 트립 비중 × 지역 평균으로 축소한 느린 비율). 관측 = LG U+ 표본 기준")
    save(fig, "05_priority_top15.png", note)


def overlap():
    """06 가설 B: 실제 이동이 추천 경로 묶음(최대 6개) 안에 드는 비율을 최단 경로 1개 기준·무작위 기준선과 지역별로 비교."""
    overall = read_table(STATS_DIR / "b_overall.csv")
    cols = [
        ("최단 경로 1개와 일치 %", "최단 도착 경로 1개와 일치"),
        ("추천 묶음 안 %", "추천 6개 중 하나와 일치"),
        ("무작위 다른 동이 묶음 안 %", "다른 동 실제 이동 (무작위)"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    xpos = np.arange(len(overall))
    bar_w = 0.26
    for i, (col, lab) in enumerate(cols):
        shift = (i - 1) * bar_w                  # 세 막대를 가운데 기준 왼쪽·가운데·오른쪽에
        ax.bar(xpos + shift, overall[col], bar_w * 0.92, color=SER[i], label=lab)
        for bar_x, value in zip(xpos, overall[col]):
            ax.text(bar_x + shift, value + 1.5, f"{value:.0f}", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(xpos, overall["지역"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("궤적 80% 이상이 추천 경로 1km 안인 트립 (%)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.13))
    ax.set_title("가설 B: 실제 이동은 추천 경로 묶음 안에 있나", loc="left", fontsize=13, fontweight="bold", pad=28)
    total = overall.iloc[0]
    note = (f"출발·도착 2km 제외. 추천 묶음 밖 {total['추천 묶음 밖 %']:.1f}% "
            f"(95% CI {total['묶음 밖 CI 하한 %']:.1f}~{total['묶음 밖 CI 상한 %']:.1f}) · "
            f"다른 동 이동은 {total['무작위 다른 동이 묶음 안 %']:.0f}%만 묶음 안 → 판정 기준이 느슨하지 않음")
    save(fig, "06_route_overlap.png", note)


def access_wait():
    """07 보조 지표: 탑승 전 접근·대기(조회 시각 ~ 첫 탑승) 가중 중앙값, 지역별(왼쪽)·시간대별(오른쪽)."""
    table = read_table(STATS_DIR / "a5_access.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [3, 5]})
    for ax, kind in zip(axes, ["지역", "시간대"]):
        part = table[table["구분"] == kind]
        xpos = np.arange(len(part))
        ax.bar(xpos, part["중앙값(분, 가중)"], color=SER[1], width=0.55)
        for i, (value, over15) in enumerate(zip(part["중앙값(분, 가중)"], part["15분 이상 %"])):
            ax.text(i, value + 0.6, f"{value:.0f}분", ha="center", fontsize=11)
            ax.text(i, 0.8, f"15분+\n{over15:.0f}%", ha="center", fontsize=8, color="white", linespacing=1.1)
        ax.set_xticks(xpos, part["그룹"])
        ax.set_ylim(0, table["중앙값(분, 가중)"].max() * 1.3)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.set_title(f"{kind}별  (Kruskal–Wallis H={part['KW H'].iloc[0]:.0f})", loc="left", fontsize=11)
    total = table[table["구분"] == "전체"].iloc[0]
    fig.suptitle("보조 지표: 대중교통을 타기까지 걸리는 시간 (집 대기 + 도보 + 정류장 대기)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    note = (f"조회 시각(실제 출발과 같은 요일·시각) ~ 첫 탑승. 전체 가중 중앙값 {total['중앙값(분, 가중)']:.0f}분. "
            f"실제 궤적은 이 구간이 잘려 있어 비율에 넣지 않고 따로 표시")
    save(fig, "07_access_wait.png", note)


def time_loss():
    """08 보조 지표: 대중교통 정황 트립 중 실제가 Google 최단 경로보다 느린 비율(막대)과 손실 중앙값(글자)."""
    tbl = read_table(STATS_DIR / "a7_time_loss.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    xpos = np.arange(len(tbl))
    colors = [INK2] + [SER[0]] * (len(tbl) - 1)
    ax.bar(xpos, tbl["실제가 추천보다 느린 %"], color=colors, width=0.55)
    for x, (pct, loss, n) in enumerate(zip(tbl["실제가 추천보다 느린 %"], tbl["손실 중앙값(분, 느린 트립)"], tbl["정황 트립"])):
        ax.text(x, pct + 1.5, f"{pct:.0f}%  (+{loss:.0f}분)", ha="center", fontsize=10, color=INK)
        ax.text(x, 2, f"{n:,}건", ha="center", fontsize=8, color="white")
    ax.set_xticks(xpos, tbl["지역"])
    ax.set_ylim(0, 75)
    ax.set_ylabel("실제가 추천보다 느린 트립 (%)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("보조 지표: 대중교통 이용자는 추천보다 얼마나 더 쓰나", loc="left", fontsize=13, fontweight="bold")
    chi_p = tbl["지역 간 카이제곱 p"].iloc[0]
    chi_text = "p<0.001" if chi_p < 0.001 else f"p={chi_p:.3f}"
    note = (f"대중교통 정황 트립(가장 긴 체류가 정류장·역 근처)만. 괄호 = 느린 트립의 손실 중앙값(실제 − 추천 최단, 첫 탑승 ~ 2km). "
            f"지역 간 카이제곱 {chi_text}")
    save(fig, "08_time_loss.png", note)


def main():
    rep = StepReport("17_report_figures", "보고서 그림")
    OUT.mkdir(parents=True, exist_ok=True)
    funnel()
    dong_map()
    region()
    timeband()
    priority()
    overlap()
    access_wait()
    time_loss()
    # ---- 정량 리포트 ----
    pngs = sorted(OUT.glob("*.png"))
    rep.value("만든 그림 수", len(pngs), "개")
    for png in pngs:
        rep.output(png)
    rep.finish()


if __name__ == "__main__":
    main()
