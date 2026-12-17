"""
[13 stats] 가설 A 검정 — "대중교통은 지역·시간대에 따라 유의하게 불리하다"

 주 지표: ratio_best_ride2km = 최단 도착 경로의 '첫 탑승 ~ 터미널 2km 진입' ÷ 실제(새 출발 ~ 2km 진입).
  실제 궤적은 차량에 탄 상태에서 시작하므로 Google 쪽도 탑승 전 대기·도보를 빼고 같은 구간끼리 비교합니다.
  비율은 log 를 취해 대칭으로 만든 뒤 검정합니다. (2배 느림 = log 2, 2배 빠름 = −log 2 → 같은 크기로 취급)

 A1 동별 H0 '차이 없음'           : gap_best_ride2km 의 Wilcoxon 부호순위(양측), BH 보정
 A2 동별 H0 '수도권 전체와 같음'   : log(ratio) − log(전체 가중 중앙값) 의 Wilcoxon, BH 보정
     → '전체보다 유의하게 불리한 동' 식별 (A1 은 거의 다 기각될 것이 예상되므로 A2 가 핵심)
 A3 지역 간 : 서울/인천/경기 log 비율 Kruskal–Wallis + 쌍별 Mann–Whitney(BH),
             효과 크기 = rank-biserial r, 중앙 비율 배수의 '동 단위 클러스터 부트스트랩' 95% CI
 A4 시간대 간: 0-5 / 5-9 / 9-16 / 16-20 / 20-24시 Kruskal–Wallis
 A5 보조 지표 '탑승 전 접근·대기'(조회 시각 ~ 첫 탑승, 분): 실제 쪽에 대응 구간이 없어 비율 대신 분으로,
     지역 간·시간대 간 Kruskal–Wallis
 A6 대중교통 정황 트립(가장 긴 체류가 정류장·역 근처)만으로 지역 비교 다시 계산
     → 실제 이동에 섞인 자가용·택시 때문에 생긴 격차인지, 대중교통 이용자에게도 남는 격차인지 확인
 A7 보조 지표 '추천 대비 시간 손실': 대중교통 정황 트립 중 실제가 Google 최단 경로보다 느린 비율과 손실(분)
     → 사람들이 추천 외 경로·긴 대기 등으로 추천보다 얼마나 더 쓰는지 (실제 − 추천, 같은 구간)
 견고성: 경유 의심 제외, 이전 주 지표(조회~도착, 대기 포함), 1순위 추천 기준,
         최단 추천(탑승 기준)으로 A2·A3 다시 계산 (정황 트립은 동당 약 11건이라 동별 검정 대신 A6 지역 비교로만)

 용어
  - BH 보정(Benjamini–Hochberg): 동 528개를 한꺼번에 검정하면 우연히 유의한 동이 생기므로 p 값을 보정(q 값)
  - 부트스트랩: 표본을 복원 추출로 2,000번 다시 뽑아 중앙값의 불확실성(신뢰구간)을 추정

 입력: data/csv/metrics/trip_metrics.csv, data/csv/trips/sgg_names.csv
 출력: result/stats/a1_a2_by_dong.csv, a3_regions.csv, a4_timebands.csv, a5_access.csv,
       a6_transit_regions.csv, a7_time_loss.csv, robustness.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.metrics.trip_metrics import ACCESS_COL, MAIN_GAP, MAIN_RATIO
from src.storage import CSV_DIR, RESULT, read_table, write_table
from src.report import StepReport

METRICS_CSV = CSV_DIR / "metrics" / "trip_metrics.csv"
SGG = CSV_DIR / "trips" / "sgg_names.csv"
OUT = RESULT / "stats"
ALPHA = 0.05
N_BOOT = 2000                              # 부트스트랩 반복 수
RNG = np.random.default_rng(42)       # 난수 시드 고정 → 매번 같은 신뢰구간
BANDS = [0, 5, 9, 16, 20, 24]
BAND_NAMES = ["0-5시", "5-9시", "9-16시", "16-20시", "20-24시"]
REGIONS = ["서울", "인천", "경기"]
TRANSIT_STAY = ["bus_stop", "rail_station"]   # 대중교통 정황: 가장 긴 체류가 정류장·역 근처 (이용의 간접 증거)


def bh(pvals):
    """Benjamini–Hochberg 보정 q 값."""
    pvals = np.asarray(pvals, float)
    n_tests = len(pvals)
    order = np.argsort(pvals)                                     # p 값 작은 순
    scaled = pvals[order] * n_tests / np.arange(1, n_tests + 1)   # p × (검정 수 / 순위)
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]          # 뒤에서부터 누적 최솟값 → 순위가 올라가도 q 가 줄지 않게
    qvals = np.empty(n_tests)
    qvals[order] = monotone
    return np.minimum(qvals, 1)


def wmedian(values, weights):
    """가중 중앙값."""
    order = np.argsort(values)
    values = np.asarray(values)[order]
    weights = np.asarray(weights)[order]
    cum_w = np.cumsum(weights)
    half_idx = np.searchsorted(cum_w, cum_w[-1] / 2)   # 누적 가중치가 절반에 닿는 위치
    return float(values[half_idx])


def boot_ci_median(values, n_boot=N_BOOT):
    """중앙값의 부트스트랩 95% 신뢰구간."""
    values = np.asarray(values)
    resamples = RNG.choice(values, (n_boot, len(values)))   # 복원 추출 n_boot 번
    boot_medians = np.median(resamples, axis=1)
    return np.percentile(boot_medians, [2.5, 97.5])


def by_dong(metrics, col, ref):
    """동마다 A1·A2 검정."""
    gap_col = col.replace("ratio", "gap")
    rows = []
    for (emd_cd, emd_nm, sido), dong in metrics.groupby(["ori_emd_cd", "ori_emd_nm", "sido"]):
        log_ratio = np.log(dong[col].to_numpy())
        gap = dong[gap_col].to_numpy()
        p_a1 = stats.wilcoxon(gap).pvalue                           # A1: 차이가 0 인가
        p_a2 = stats.wilcoxon(log_ratio - np.log(ref)).pvalue       # A2: 전체 수준과 같은가
        ci_lo, ci_hi = np.exp(boot_ci_median(log_ratio))
        median_log = np.median(log_ratio)
        rows.append({
            "ori_emd_cd": emd_cd,
            "동": emd_nm,
            "지역": sido,
            "표본": len(dong),
            "모집단 트립": int(dong.weight.sum()),
            "비율 중앙값": np.exp(median_log),
            "CI 하한": ci_lo,
            "CI 상한": ci_hi,
            "차이 중앙값(분)": np.median(gap),
            "접근·대기 중앙값(분)": dong[ACCESS_COL].median(),     # 보조 지표
            "1.5배+ 비율": (dong[col] >= 1.5).mean(),
            "p_A1": p_a1,
            "p_A2": p_a2,
            "방향": "불리" if median_log > np.log(ref) else "유리",
        })
    table = pd.DataFrame(rows)
    table["q_A1"] = bh(table.p_A1)
    table["q_A2"] = bh(table.p_A2)
    table["A1 기각"] = table.q_A1 < ALPHA
    table["전체보다 유의하게 불리"] = (table.q_A2 < ALPHA) & (table["방향"] == "불리")
    table["전체보다 유의하게 유리"] = (table.q_A2 < ALPHA) & (table["방향"] == "유리")
    return table


def cluster_boot_diff(groups_a, groups_b):
    """동 단위로 재표집한 두 지역 log 비율 중앙값 차이의 95% CI (비율 배수로 반환).
    같은 동 트립끼리는 비슷하므로(상관) 트립이 아니라 '동'을 단위로 다시 뽑습니다."""
    arrays_a = [vals.to_numpy() for _, vals in groups_a]    # 동별 log 비율 배열
    arrays_b = [vals.to_numpy() for _, vals in groups_b]
    out = []
    for _ in range(N_BOOT):
        pick_a = RNG.integers(0, len(arrays_a), len(arrays_a))   # 동 번호를 복원 추출
        resample_a = np.concatenate([arrays_a[i] for i in pick_a])
        pick_b = RNG.integers(0, len(arrays_b), len(arrays_b))
        resample_b = np.concatenate([arrays_b[i] for i in pick_b])
        out.append(np.median(resample_a) - np.median(resample_b))
    return np.exp(np.percentile(out, [2.5, 97.5]))


def regions(metrics, col):
    """A3: 서울·인천·경기 비교."""
    metrics = metrics.assign(log_ratio=np.log(metrics[col]))
    groups = {region: metrics[metrics.sido == region] for region in ["서울", "인천", "경기"]}
    kw = stats.kruskal(*[grp.log_ratio for grp in groups.values()])
    rows = [{"비교": "3개 지역 Kruskal–Wallis", "H": kw.statistic, "p": kw.pvalue}]
    pairs = [("인천", "서울"), ("경기", "서울"), ("경기", "인천")]
    for region_a, region_b in pairs:
        lr_a = groups[region_a].log_ratio
        lr_b = groups[region_b].log_ratio
        mw = stats.mannwhitneyu(lr_a, lr_b)
        rank_biserial = 1 - 2 * mw.statistic / (len(lr_a) * len(lr_b))   # rank-biserial (양수면 a 가 더 큼)
        dong_groups_a = groups[region_a].groupby("ori_emd_cd").log_ratio
        dong_groups_b = groups[region_b].groupby("ori_emd_cd").log_ratio
        ci_lo, ci_hi = cluster_boot_diff(dong_groups_a, dong_groups_b)
        rows.append({
            "비교": f"{region_a} vs {region_b}",
            "p": mw.pvalue,
            "효과크기 r": -rank_biserial,
            "중앙 비율 배수": np.exp(np.median(lr_a) - np.median(lr_b)),
            "배수 CI 하한": ci_lo,
            "배수 CI 상한": ci_hi,
        })
    table = pd.DataFrame(rows)
    table.loc[1:, "q"] = bh(table.p[1:])
    return table


def exp_median(vals):
    """log 비율의 중앙값을 다시 비율로."""
    return np.exp(np.median(vals))


def timebands(metrics, col):
    """A4: 출발 시간대 비교."""
    band = pd.cut(metrics.dep_hour, BANDS, right=False, labels=BAND_NAMES)
    metrics = metrics.assign(log_ratio=np.log(metrics[col]), band=band)
    by_band = metrics.groupby("band", observed=True)
    kw = stats.kruskal(*[grp.log_ratio for _, grp in by_band])
    table = by_band.agg(트립=("log_ratio", "size"), 비율중앙값=("log_ratio", exp_median))
    table["KW H"] = kw.statistic
    table["KW p"] = kw.pvalue
    return table.reset_index()


def access(metrics):
    """A5 보조 지표: 탑승 전 접근·대기(분)를 지역별·시간대별로 요약하고 Kruskal–Wallis 로 차이를 검정."""
    band = pd.cut(metrics.dep_hour, BANDS, right=False, labels=BAND_NAMES)
    metrics = metrics.assign(band=band)

    def summarize(kind, name, sub):
        return {
            "구분": kind,
            "그룹": name,
            "트립": len(sub),
            "중앙값(분, 가중)": wmedian(sub[ACCESS_COL], sub.weight),
            "중앙값(분)": sub[ACCESS_COL].median(),
            "p90(분)": sub[ACCESS_COL].quantile(0.9),
            "15분 이상 %": (sub[ACCESS_COL] >= 15).mean() * 100,
            "30분 이상 %": (sub[ACCESS_COL] >= 30).mean() * 100,
        }

    rows = [summarize("전체", "전체", metrics)]
    for region in ["서울", "인천", "경기"]:
        rows.append(summarize("지역", region, metrics[metrics.sido == region]))
    for band_name, grp in metrics.groupby("band", observed=True):
        rows.append(summarize("시간대", band_name, grp))
    table = pd.DataFrame(rows)

    kw_region = stats.kruskal(*[metrics[metrics.sido == region][ACCESS_COL] for region in ["서울", "인천", "경기"]])
    kw_band = stats.kruskal(*[grp[ACCESS_COL] for _, grp in metrics.groupby("band", observed=True)])
    table.loc[table["구분"] == "지역", "KW H"] = kw_region.statistic
    table.loc[table["구분"] == "지역", "KW p"] = kw_region.pvalue
    table.loc[table["구분"] == "시간대", "KW H"] = kw_band.statistic
    table.loc[table["구분"] == "시간대", "KW p"] = kw_band.pvalue
    return table


def robustness(metrics, col):
    """견고성: 지표·표본을 바꿔 A2·A3 를 다시 계산하고, 주 지표의 '불리 동'과 얼마나 겹치는지 본다."""
    versions = [
        ("주 지표(경유 포함)", metrics, col),
        ("경유 의심 제외", metrics[~metrics.flag_detour_stop], col),
        ("이전 주 지표(조회~도착, 대기 포함)", metrics, "ratio_best_total"),
        ("1순위 추천 기준", metrics, "ratio_top_ride"),
        ("최단 추천(탑승 기준)", metrics, "ratio_best_ride"),
    ]
    rows, worse_sets = [], []
    for name, subset, ratio_col in versions:
        ref_sub = wmedian(subset[ratio_col], subset.weight)
        dong_sub = by_dong(subset, ratio_col, ref_sub)
        region_sub = regions(subset, ratio_col)
        worse = dong_sub["전체보다 유의하게 불리"]
        rows.append({
            "버전": name,
            "기준 비율(가중 중앙값)": ref_sub,
            "A1 기각 동 %": dong_sub["A1 기각"].mean() * 100,
            "유의하게 불리한 동": int(worse.sum()),
            "유의하게 유리한 동": int(dong_sub["전체보다 유의하게 유리"].sum()),
            "경기/서울 배수": region_sub.loc[2, "중앙 비율 배수"],
            "인천/서울 배수": region_sub.loc[1, "중앙 비율 배수"],
        })
        worse_sets.append(set(dong_sub[worse].ori_emd_cd))

    base = worse_sets[0]                       # 주 지표의 불리 동
    for row, worse_set in zip(rows, worse_sets):
        row["주 지표 불리 동과 겹침 %"] = round(len(worse_set & base) / max(len(base), 1) * 100, 1)
    return pd.DataFrame(rows).round(3)


def transit_regions(metrics, col):
    """A6: 전체 트립과 대중교통 정황 트립의 지역별 비율(가중 중앙값)과 서울 대비 배수(95% CI)."""
    transit = metrics[metrics.midstay_kind.isin(TRANSIT_STAY)]
    rows = []
    for name, sub in [("전체 트립", metrics), ("대중교통 정황 트립", transit)]:
        reg = regions(sub, col)
        vs_seoul = {r["비교"].split(" vs ")[0]: r for _, r in reg.iloc[1:3].iterrows()}   # 인천·경기 vs 서울
        for region in REGIONS:
            d = sub[sub.sido == region]
            row = {
                "대상": name,
                "지역": region,
                "트립": len(d),
                "정황 트립 비중 %": metrics[metrics.sido == region].midstay_kind.isin(TRANSIT_STAY).mean() * 100,
                "비율(가중 중앙값)": wmedian(d[col], d.weight),
            }
            if region in vs_seoul:
                r = vs_seoul[region]
                row.update({"서울 대비 배수": r["중앙 비율 배수"], "배수 CI 하한": r["배수 CI 하한"],
                            "배수 CI 상한": r["배수 CI 상한"], "q": r["q"]})
            rows.append(row)
        kw = reg.iloc[0]
        rows.append({"대상": name, "지역": "Kruskal–Wallis", "트립": len(sub), "비율(가중 중앙값)": kw["H"], "q": kw["p"]})
    return pd.DataFrame(rows)


def time_loss(metrics):
    """A7 보조: 대중교통 정황 트립에서 실제가 Google 최단 경로보다 오래 걸린 비율과 손실(분, 같은 구간)."""
    transit = metrics[metrics.midstay_kind.isin(TRANSIT_STAY)].assign(loss=lambda d: -d[MAIN_GAP])   # 실제 − 추천
    rows = []
    for region in ["전체"] + REGIONS:
        d = transit if region == "전체" else transit[transit.sido == region]
        slower = d.loss > 0
        rows.append({
            "지역": region,
            "정황 트립": len(d),
            "실제가 추천보다 느린 %": slower.mean() * 100,
            "느린 % (가중)": np.average(slower, weights=d.weight) * 100,
            "손실 중앙값(분, 느린 트립)": d.loss[slower].median(),
            "손실 p75(분, 느린 트립)": d.loss[slower].quantile(0.75),
            "실제 − 추천 중앙값(분, 전체)": d.loss.median(),
        })
    table = pd.DataFrame(rows)
    chi = stats.chi2_contingency(pd.crosstab(transit.sido, transit.loss > 0))
    table["지역 간 카이제곱 p"] = chi.pvalue
    return table


def main():
    rep = StepReport("13_hypothesis_a", "가설 A 검정 (소요시간 격차)")
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = read_table(METRICS_CSV)
    col = MAIN_RATIO
    ref = wmedian(metrics[col], metrics.weight)                 # 수도권 전체 기준 비율

    dong_table = by_dong(metrics, col, ref)
    sgg = read_table(SGG)   # 시군구 이름(원본 출발 행 기준 최빈값)
    sgg_name = dict(zip(sgg.ori_sgg, sgg["시군구"]))
    dong_table.insert(1, "시군구", dong_table.ori_emd_cd.str[:5].map(sgg_name))
    dong_sorted = dong_table.sort_values("비율 중앙값", ascending=False)
    write_table(dong_sorted.round(4), OUT / "a1_a2_by_dong.csv")

    region_table = regions(metrics, col)
    write_table(region_table.round(5), OUT / "a3_regions.csv")
    band_table = timebands(metrics, col)
    write_table(band_table.round(5), OUT / "a4_timebands.csv")
    access_table = access(metrics)
    write_table(access_table.round(5), OUT / "a5_access.csv")
    transit_table = transit_regions(metrics, col)
    write_table(transit_table.round(4), OUT / "a6_transit_regions.csv")
    loss_table = time_loss(metrics)
    write_table(loss_table.round(4), OUT / "a7_time_loss.csv")
    rob = robustness(metrics, col)
    write_table(rob, OUT / "robustness.csv")

    n_a1 = int(dong_table["A1 기각"].sum())
    n_worse = int(dong_table["전체보다 유의하게 불리"].sum())
    n_better = int(dong_table["전체보다 유의하게 유리"].sum())
    print(f"기준 비율(전체 가중 중앙값) {ref:.3f} / 동 {len(dong_table)}")
    print("A1 기각 동", n_a1, " A2 불리", n_worse, " A2 유리", n_better)
    print(dong_table.groupby("지역")[["전체보다 유의하게 불리", "전체보다 유의하게 유리"]].sum())
    print(region_table.round(4).to_string(index=False))
    print(band_table.round(3).to_string(index=False))
    print(access_table.round(2).to_string(index=False))
    print(transit_table.round(3).to_string(index=False))
    print(loss_table.round(2).to_string(index=False))
    print(rob.to_string(index=False))
    worst = dong_table[dong_table["전체보다 유의하게 불리"]].sort_values("비율 중앙값", ascending=False).head(15)
    show_cols = ["시군구", "동", "지역", "표본", "비율 중앙값", "CI 하한", "CI 상한", "차이 중앙값(분)", "q_A2"]
    print(worst[show_cols].round(3).to_string(index=False))

    # ---- 정량 리포트 ----
    rep.value("검정한 트립 / 동", f"{len(metrics):,} / {len(dong_table)}", "건/개")
    rep.value("기준 비율 (수도권 전체 가중 중앙값)", round(ref, 3), "배")
    rep.change("동 분류: 전체 → A1 기각(실제와 다름)", len(dong_table), n_a1, "개")
    rep.change("동 분류: 전체 → 전체보다 유의하게 불리", len(dong_table), n_worse, "개")
    rep.change("동 분류: 전체 → 전체보다 유의하게 유리", len(dong_table), n_better, "개")
    for _, row in region_table.iloc[1:].iterrows():
        ratio_text = f"{row['중앙 비율 배수']:.2f} ({row['배수 CI 하한']:.2f}~{row['배수 CI 상한']:.2f})"
        rep.value(f"A3 {row['비교']} 중앙 비율 배수 (95% CI)", ratio_text, "배", f"r={row['효과크기 r']:.2f}")
    kw_h = round(float(region_table.loc[0, "H"]), 1)
    rep.value("A3 Kruskal–Wallis H", kw_h, "", f"p={region_table.loc[0, 'p']:.2g}")
    for _, row in band_table.iterrows():
        rep.value(f"A4 {row['band']} 비율 중앙값", round(float(row["비율중앙값"]), 2), "배", f"트립 {int(row['트립']):,}")
    for _, row in access_table.iterrows():
        rep.value(f"A5 접근·대기 {row['그룹']} 중앙값(가중)", round(float(row["중앙값(분, 가중)"]), 1), "분",
                  f"15분 이상 {row['15분 이상 %']:.1f}%")
    for _, row in transit_table[transit_table["지역"].isin(REGIONS)].iterrows():
        rep.value(f"A6 {row['대상']} {row['지역']} 비율(가중)", round(float(row["비율(가중 중앙값)"]), 3), "배",
                  f"트립 {int(row['트립']):,}")
    for _, row in loss_table.iterrows():
        rep.value(f"A7 {row['지역']} 실제가 추천보다 느린 정황 트립", round(float(row["실제가 추천보다 느린 %"]), 1), "%",
                  f"손실 중앙값 {row['손실 중앙값(분, 느린 트립)']:.1f}분")
    overlap_pct = rob["주 지표 불리 동과 겹침 %"][1:]
    rep.value("견고성: 불리 동 겹침 범위", f"{overlap_pct.min()}~{overlap_pct.max()}", "%")
    for fname in ["a1_a2_by_dong.csv", "a3_regions.csv", "a4_timebands.csv", "a5_access.csv",
                  "a6_transit_regions.csv", "a7_time_loss.csv", "robustness.csv"]:
        saved = read_table(OUT / fname)
        rep.output(OUT / fname, len(saved), saved.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
