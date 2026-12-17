"""
[14 stats] 개선 우선순위 (어느 동부터 손봐야 하나)

 동마다
  share          : 대중교통(주 지표: 첫 탑승 ~ 터미널 2km)이 실제보다 SLOW_X(1.5)배 이상 걸린 트립 비율
                   (2배 기준이었으나 주 지표에서는 2배 이상 느린 트립이 9.9%뿐이라 동별 비율이 몇 건에 좌우됨
                    → 1.5배 이상(31%)으로 바꿔 순위를 안정시킴)
  share_lb       : 그 비율의 Wilson 95% 하한 (표본 20건이라 불확실 → 보수적으로 아래쪽 값 사용)
  demand_day     : 11일 관측 트립 수 ÷ 11 (LG U+ 관측 기준, 실제 이용객 수 아님)
  affected_lb    : demand_day × share_lb = '대중교통이 1.5배 이상 느린 하루 트립 수'(자가용·택시 포함, 비교용)
                   = 대중교통이 자가용 수준을 못 따라가는 잠재 수요 (이전 순위 기준)
  n_tr, k_tr     : 표본 중 대중교통 정황 트립(가장 긴 체류가 정류장·역 근처) 수, 그중 SLOW_X 배 이상 느린 수
  tr_share_shr   : (k_tr + SHRINK_N × 지역 평균) / (n_tr + SHRINK_N)
                   = 정황 트립 중 느린 비율을 같은 지역 평균 쪽으로 당긴 값 (순위 대상 동의 정황 트립이 1~17건, 중앙값 8건이라 안정화)
  user_affected  : demand_day × (n_tr / 표본) × tr_share_shr
                   = '대중교통 이용자 중 1.5배 이상 느린 하루 트립 수' 추정  ← 순위 기준 (이용자 영향)
  excess_min_day : demand_day × 차이 중앙값(분) = 하루 추가 소요 시간 총량(참고)
 조건: 가설 A2 에서 '전체보다 유의하게 불리'한 동만 순위를 매김 (나머지는 표에 남기되 순위 없음)
 이용자 영향을 순위 기준으로 둔 이유: 가설 A 결론이 '대중교통 이용자 기준으로도 경기가 불리'이므로,
  자가용과의 차이가 대부분인 동(정황 트립이 적은 동)이 수요만 많아서 위로 오르지 않게 함.
 처방(가설 B)은 순위에 섞지 않고 16단계에서 동마다 붙임 (A: 배차·급행 / A·B: 노선 신설·조정)
 민감도: 축소 강도 5 / 20, 기준 배수 2.0, 경유 의심 제외, 이전 기준(자가용 포함)으로 Top 20 / Top 10 유지 수

 입력: data/csv/metrics/trip_metrics.csv, result/stats/a1_a2_by_dong.csv, data/csv/trips/trip_refined.csv
 출력: result/stats/priority_by_dong.csv, priority_by_sgg.csv, priority_sensitivity.csv
"""
import numpy as np
import pandas as pd

from src.metrics.trip_metrics import MAIN_GAP, MAIN_RATIO
from src.storage import CSV_DIR, RESULT, read_table, write_table
from src.report import StepReport

METRICS_CSV = CSV_DIR / "metrics" / "trip_metrics.csv"
A2 = RESULT / "stats" / "a1_a2_by_dong.csv"
POP = CSV_DIR / "trips" / "trip_refined.csv"
OUT = RESULT / "stats"
DAYS = 11
Z_95 = 1.96       # 95% 신뢰수준
SLOW_X = 1.5      # 이 배수 이상 느린 트립을 '불편 트립'으로 셈
SHRINK_N = 10     # 동별 정황 트립 비율을 지역 평균 쪽으로 당기는 가상 표본 수
TRANSIT_STAY = ["bus_stop", "rail_station"]   # 대중교통 정황 (hypothesis_a 와 같은 정의)


def wilson_lb(n_hit, n_total):
    """Wilson 점수 구간 하한: n 건 중 k 건일 때 '참 비율이 적어도 이 정도'인 값."""
    share = n_hit / n_total
    center = share + Z_95**2 / (2 * n_total)                                          # 구간 중심 (0.5 쪽으로 당긴 비율)
    margin = Z_95 * np.sqrt(share * (1 - share) / n_total + Z_95**2 / (4 * n_total**2))  # 구간 반폭
    denom = 1 + Z_95**2 / n_total
    return (center - margin) / denom


def rank(metrics, a2, thr=SLOW_X, shrink=SHRINK_N, key="user_affected"):
    """동별 지표 계산 후 A2 불리 동만 key(기본: 이용자 영향) 내림차순 순위."""
    pop = read_table(POP, columns=["ori_emd_cd"]).ori_emd_cd.value_counts()
    by_dong = metrics.groupby("ori_emd_cd")

    def count_slow(ratios):
        return int((ratios >= thr).sum())          # 대중교통이 thr 배 이상 느린 트립 수

    table = pd.DataFrame({
        "n_sample": by_dong.size(),
        "n_slow": by_dong[MAIN_RATIO].apply(count_slow),
        "gap_med": by_dong[MAIN_GAP].median(),
        "ratio_med": by_dong[MAIN_RATIO].median(),
    })
    table["share"] = table.n_slow / table.n_sample
    table["share_lb"] = wilson_lb(table.n_slow, table.n_sample)
    table["demand_day"] = table.index.map(pop) / DAYS
    table["affected_lb"] = table.demand_day * table.share_lb
    table["excess_min_day"] = table.demand_day * table.gap_med

    # 이용자 영향: 대중교통 정황 트립만, 동별 비율을 지역 평균 쪽으로 축소
    transit = metrics[metrics.midstay_kind.isin(TRANSIT_STAY)]
    region_rate = (transit[MAIN_RATIO] >= thr).groupby(transit.sido).mean()     # 지역별 정황 트립 중 느린 비율
    by_tr = transit.groupby("ori_emd_cd")
    table["n_tr"] = by_tr.size().reindex(table.index).fillna(0).astype(int)
    table["k_tr"] = by_tr[MAIN_RATIO].apply(count_slow).reindex(table.index).fillna(0).astype(int)
    prior = by_dong.sido.first().map(region_rate).reindex(table.index)
    table["tr_share_shr"] = (table.k_tr + shrink * prior) / (table.n_tr + shrink)
    table["user_affected"] = table.demand_day * table.n_tr / table.n_sample * table.tr_share_shr
    table = table.join(a2.set_index("ori_emd_cd")[["시군구", "동", "지역", "전체보다 유의하게 불리"]])
    elig = table["전체보다 유의하게 불리"]
    table["순위"] = np.nan
    table.loc[elig, "순위"] = table.loc[elig, key].rank(ascending=False, method="first")
    table["이전 기준 순위"] = np.nan
    table.loc[elig, "이전 기준 순위"] = table.loc[elig, "affected_lb"].rank(ascending=False, method="first")
    return table.sort_values(["순위", key], ascending=[True, False])


def main():
    rep = StepReport("14_priority", "개선 우선순위")
    metrics = read_table(METRICS_CSV)
    a2 = read_table(A2)
    metrics["ori_emd_cd"] = metrics.ori_emd_cd.astype(str)
    table = rank(metrics, a2)
    cols = ["순위", "이전 기준 순위", "시군구", "동", "지역", "n_sample", "ratio_med", "gap_med", "share", "share_lb",
            "demand_day", "n_tr", "k_tr", "tr_share_shr", "user_affected", "affected_lb", "excess_min_day"]
    korean_names = {
        "n_sample": "표본",
        "ratio_med": "비율 중앙값",
        "gap_med": "차이 중앙값(분)",
        "share": f"{SLOW_X}배+ 비율",
        "share_lb": f"{SLOW_X}배+ 비율 Wilson 하한",
        "demand_day": "하루 관측 트립",
        "n_tr": "정황 트립",
        "k_tr": f"정황 트립 중 {SLOW_X}배+",
        "tr_share_shr": f"정황 {SLOW_X}배+ 비율(축소)",
        "user_affected": "이용자 영향(하루)",
        "affected_lb": "하루 영향 트립(하한)",
        "excess_min_day": "하루 추가 소요(분)",
    }
    out = table.reset_index()[["ori_emd_cd"] + cols].rename(columns=korean_names)
    write_table(out.round(3), OUT / "priority_by_dong.csv")

    worse = table[table["전체보다 유의하게 불리"]]
    by_sgg = worse.groupby(["지역", "시군구"]).agg(
        불리_동=("동", "size"),
        이용자_영향_하루=("user_affected", "sum"),
        하루_영향_트립_하한=("affected_lb", "sum"),
        하루_추가_소요분=("excess_min_day", "sum"),
        비율_중앙값_평균=("ratio_med", "mean"),
    )
    by_sgg = by_sgg.sort_values("이용자_영향_하루", ascending=False)
    write_table(by_sgg.round(2).reset_index(), OUT / "priority_by_sgg.csv")   # 인덱스(지역, 시군구)를 열로

    # 민감도: 기준 배수·표본을 바꿔도 Top 20 / Top 10 이 얼마나 유지되나
    def top_n(ranked, n):
        return set(ranked[ranked["순위"] <= n].index)

    base20 = top_n(table, 20)
    base10 = top_n(table, 10)
    versions = [
        (f"이용자 영향, {SLOW_X}배, 축소 {SHRINK_N}(주)", metrics, SLOW_X, SHRINK_N, "user_affected"),
        ("축소 5", metrics, SLOW_X, 5, "user_affected"),
        ("축소 20", metrics, SLOW_X, 20, "user_affected"),
        ("기준 2.0배", metrics, 2.0, SHRINK_N, "user_affected"),
        ("경유 의심 제외", metrics[~metrics.flag_detour_stop], SLOW_X, SHRINK_N, "user_affected"),
        ("이전 기준 (자가용 포함 하루 영향 트립)", metrics, SLOW_X, SHRINK_N, "affected_lb"),
    ]
    sens = []
    for name, subset, thr, shrink, key in versions:
        ranked = rank(subset, a2, thr, shrink, key)
        sens.append({
            "버전": name,
            "Top20 겹침(주 대비)": len(top_n(ranked, 20) & base20),
            "Top10 겹침": len(top_n(ranked, 10) & base10),
        })
    write_table(pd.DataFrame(sens), OUT / "priority_sensitivity.csv")

    print(out.head(20).drop(columns="ori_emd_cd").round(2).to_string(index=False))
    print(by_sgg.head(10).round(1).to_string())
    print(pd.DataFrame(sens).to_string(index=False))

    # ---- 정량 리포트 ----
    top1 = out.iloc[0]
    ranked_rows = table["순위"].notna()
    top_sido, top_sgg = by_sgg.index[0]
    top_sgg_affected = by_sgg.iloc[0]["이용자_영향_하루"]
    rep.change("동 수 (전체 → 순위 대상)", len(table), int(ranked_rows.sum()), "개", "A2 '전체보다 유의하게 불리'만")
    rep.value("1위 동", f"{top1['시군구']} {top1['동']}", "", f"이용자 영향 {top1['이용자 영향(하루)']:.1f}건/일")
    rep.value("1위 시군구", f"{top_sido} {top_sgg}", "", f"이용자 영향 합 {top_sgg_affected:.1f}건/일")
    rep.value("순위 대상 동의 이용자 영향 합", round(float(table.loc[ranked_rows, "user_affected"].sum()), 1), "건/일")
    rep.value("순위 대상 동의 하루 영향 트립(하한, 자가용 포함) 합", round(float(table.loc[ranked_rows, "affected_lb"].sum()), 1), "건/일")
    top20 = table[table["순위"] <= 20]
    rep.value("Top 20 지역", " · ".join(f"{k} {v}" for k, v in top20["지역"].value_counts().items()), "개 동")
    for rec in sens[1:]:
        rep.value(f"민감도 Top20 겹침: {rec['버전']}", rec["Top20 겹침(주 대비)"], "/20")
    for fname in ["priority_by_dong.csv", "priority_by_sgg.csv", "priority_sensitivity.csv"]:
        saved = read_table(OUT / fname)
        rep.output(OUT / fname, len(saved), saved.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
