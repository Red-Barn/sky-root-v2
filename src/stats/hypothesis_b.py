"""
[16 stats] 가설 B 검정 — "실제 이동 경로가 플랫폼 추천 경로 묶음(최대 6개) 안에 있는가"

 사람들은 최단 경로만 타지 않고, 조금 늦어도 편한 경로(환승 적음, 덜 걸음)를 고르기도 합니다.
 그래서 '최단 경로 하나와 같은가'가 아니라 'Google 이 제시한 후보 경로 중 어느 하나와 맞는가'를 봅니다.
 실제 이동이 어떤 추천과도 맞지 않는 트립이 많은 동 = 노선망이 그 수요를 받아 주지 못하는 동
 → 노선 조정·신설 검토 대상.

 지표(route_overlap.py)
  cov_bestfit   : 후보 경로별 '실제 점 중 1km 안 비율'의 최댓값 (출발·도착 2km 제외)
  추천 묶음 안  : cov_bestfit ≥ IN_SET(0.8)  — 실제 궤적의 80% 이상이 어느 한 추천 경로 1km 안
  기준선 ②     : base_rand_set = 같은 날·같은 시도 '다른 동' 실제 궤적을 이 트립의 추천 묶음과 비교한 값
                  → 묶음이 넓어서 아무 이동이나 '안'으로 판정되는 것은 아닌지 점검

 B1 추천 묶음 밖 비율 (전체·지역별, Wilson 95% CI, 동 가중 버전 포함)
 B2 실제 궤적이 무작위 다른 동 궤적보다 묶음에 더 잘 드는가 (cov_bestfit − base_rand_set, Wilcoxon) → 설계 점검
 B3 동별 H0 '묶음 밖 비율 = 수도권 전체(가중)' : 단측 이항검정(더 많음), BH 보정 → '추천 밖이 유의하게 많은 동'
 B4 지역 간 카이제곱, 가설 A 와의 관계(Spearman: cov_bestfit vs 소요 비율)
 민감도: 기준 70·90%, 반경 500m, 경유 의심 제외, 대중교통 정황 트립(가장 긴 체류가 정류장·역 근처)만
 보조(이전 주 지표): 최단 도착 경로 1개와의 겹침 cov_best, 기준선 ① 추천끼리 base_alt, 기준선 ② base_rand
 가설 A 민감도: 실제와 가장 비슷한 추천 경로(bestfit_idx)의 '첫 탑승 ~ 2km'로 비율을 다시 계산해 A2 반복
 A·B 연결: 대중교통 정황 트립에서 추천 묶음 밖으로 다닌 사람이 안으로 다닌 사람보다 시간을 더 잃는가
           (손실 = 실제 − Google 최단, 같은 구간, Mann–Whitney)
 결론 규칙: 가설 A2 '전체보다 유의하게 불리' & B3 '추천 밖이 유의하게 많음' → '개선 우선(A·B)'

 입력: data/csv/metrics/trip_metrics.csv, data/csv/metrics/route_overlap.csv, data/csv/routes/routes.csv,
       result/stats/priority_by_dong.csv, result/stats/a1_a2_by_dong.csv
 출력: result/stats/b_overall.csv, b_by_dong.csv, b_regions.csv, b_sensitivity.csv,
       a_fit_route_sensitivity.csv, b_transit_loss.csv, final_priority.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.metrics.trip_metrics import MAIN_GAP, MAIN_RATIO
from src.stats.hypothesis_a import TRANSIT_STAY, bh, by_dong, regions, wmedian
from src.storage import CSV_DIR, RESULT, read_table, write_table
from src.report import StepReport

OUT = RESULT / "stats"
METRICS_CSV = CSV_DIR / "metrics" / "trip_metrics.csv"
OVERLAP_CSV = CSV_DIR / "metrics" / "route_overlap.csv"
ROUTES = CSV_DIR / "routes" / "routes.csv"
REGIONS = ["서울", "인천", "경기"]
IN_SET = 0.8                  # 실제 궤적의 이 비율 이상이 어느 한 추천 경로 1km 안이면 '추천 묶음 안'
MIN_DONG_N = 6                # 동별 검정에 필요한 최소 트립 수
ALPHA = 0.05


def wilson(k, n, z=1.96):
    """비율 k/n 의 Wilson 95% 신뢰구간."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half


def out_share(sub, out_col="out_set"):
    """묶음 밖 비율: (표본 그대로, 동 모집단 가중)."""
    out = sub[out_col].to_numpy(bool)
    return out.mean(), np.average(out, weights=sub.weight)


def overall_row(name, sub):
    """전체 또는 한 지역의 B1·B2 요약 + 이전 지표(최단 경로 기준) 한 줄."""
    k, n = int(sub.out_set.sum()), len(sub)
    ci_lo, ci_hi = wilson(k, n)
    share, share_w = out_share(sub)
    with_rand = sub.dropna(subset=["base_rand_set"])          # 기준선 ② 짝이 있는 트립만
    test_b2 = stats.wilcoxon(with_rand.cov_bestfit - with_rand.base_rand_set)
    with_alt = sub.dropna(subset=["base_alt"])
    return {
        "지역": name,
        "트립": n,
        "추천 묶음 안 %": (1 - share) * 100,
        "추천 묶음 밖 %": share * 100,
        "묶음 밖 CI 하한 %": ci_lo * 100,
        "묶음 밖 CI 상한 %": ci_hi * 100,
        "추천 묶음 밖 %(가중)": share_w * 100,
        "실제-가장 비슷한 추천 겹침 중앙값": sub.cov_bestfit.median(),
        "무작위 다른 동이 묶음 안 %": (with_rand.base_rand_set >= IN_SET).mean() * 100,
        "무작위-묶음 겹침 중앙값": with_rand.base_rand_set.median(),
        "B2 p": test_b2.pvalue,
        "최단 경로 1개와 일치 %": (sub.cov_best >= IN_SET).mean() * 100,
        "실제-최단경로 겹침 중앙값": sub.cov_best.median(),
        "추천끼리 겹침(기준선①)": with_alt.base_alt.median(),
        "무작위 겹침(기준선②)": sub.base_rand.median(),
        "실제가 추천끼리보다 덜 겹친 트립 %": (with_alt.cov_best < with_alt.base_alt).mean() * 100,
    }


def dong_test(rows, out_col, p0):
    """B3: 동마다 '묶음 밖' 트립 수를 전체 비율 p0 와 단측 이항검정, BH 보정."""
    out = []
    for emd_cd, dong in rows.groupby("ori_emd_cd"):
        k, n = int(dong[out_col].sum()), len(dong)
        p_b = stats.binomtest(k, n, p0, alternative="greater").pvalue if n >= MIN_DONG_N else np.nan
        out.append({
            "ori_emd_cd": emd_cd,
            "n_B": n,
            "묶음 밖 트립": k,
            "묶음 밖 비율": k / n,
            "가장 비슷한 추천 겹침 중앙값": dong.cov_bestfit.median(),
            "cov_best 중앙값": dong.cov_best.median(),
            "p_B": p_b,
        })
    table = pd.DataFrame(out)
    ok = table.p_B.notna()
    table.loc[ok, "q_B"] = bh(table.loc[ok, "p_B"])
    table["B 유의(추천 밖이 많음)"] = (table.q_B < ALPHA) & (table["묶음 밖 비율"] > p0)
    return table


def sensitivity(valid_rows, main_sig):
    """기준·반경·대상 트립을 바꿔 묶음 밖 비율과 'B 유의 동'이 얼마나 유지되는지."""
    versions = [
        ("주 기준 (80%, 1km)", valid_rows, valid_rows.cov_bestfit < IN_SET),
        ("기준 70%", valid_rows, valid_rows.cov_bestfit < 0.7),
        ("기준 90%", valid_rows, valid_rows.cov_bestfit < 0.9),
        ("반경 500m (80%)", valid_rows, valid_rows.cov_bestfit_500 < IN_SET),
        ("경유 의심 제외", valid_rows[~valid_rows.flag_detour_stop], None),
        ("대중교통 정황 트립만", valid_rows[valid_rows.midstay_kind.isin(TRANSIT_STAY)], None),
    ]
    rows = []
    for name, sub, out_flag in versions:
        sub = sub.assign(out_s=(sub.cov_bestfit < IN_SET) if out_flag is None else out_flag[sub.index])
        share, share_w = out_share(sub, "out_s")
        dong = dong_test(sub, "out_s", share_w)
        sig = set(dong[dong["B 유의(추천 밖이 많음)"]].ori_emd_cd)
        rows.append({
            "버전": name,
            "트립": len(sub),
            "추천 묶음 밖 %": share * 100,
            "추천 묶음 밖 %(가중)": share_w * 100,
            "B 유의 동": len(sig),
            "주 기준 B 유의 동과 겹침 %": round(len(sig & main_sig) / max(len(main_sig), 1) * 100, 1),
        })
    return pd.DataFrame(rows).round(2)


def fit_route_sensitivity(valid_rows, main_worse):
    """가설 A 민감도: 최단 도착 경로 대신 '실제와 가장 비슷한 추천 경로'의 첫 탑승 ~ 2km 로 A2 다시 계산."""
    routes = read_table(ROUTES, columns=["date", "TRIP_NO", "route_idx", "board_time", "enter_2km_time"])
    routes["fit_ride2km"] = (routes.enter_2km_time - routes.board_time) / 60
    rows_fit = valid_rows.merge(routes.rename(columns={"route_idx": "bestfit_idx"}),
                                on=["date", "TRIP_NO", "bestfit_idx"], how="left")
    rows_fit = rows_fit[rows_fit.fit_ride2km > 0].copy()
    rows_fit["ratio_fit_ride2km"] = rows_fit.fit_ride2km / rows_fit.actual_min
    rows_fit["gap_fit_ride2km"] = rows_fit.fit_ride2km - rows_fit.actual_min
    same_as_fastest = (rows_fit.bestfit_is_fastest).mean() * 100

    out = []
    for name, sub, col in [("주 지표 (최단 도착 경로)", rows_fit, MAIN_RATIO),
                           ("실제와 가장 비슷한 추천 경로", rows_fit, "ratio_fit_ride2km")]:
        ref = wmedian(sub[col], sub.weight)
        dong = by_dong(sub, col, ref)
        worse = set(dong[dong["전체보다 유의하게 불리"]].ori_emd_cd)
        reg = regions(sub, col)
        out.append({
            "기준 경로": name,
            "트립": len(sub),
            "기준 비율(가중 중앙값)": ref,
            "1.5배 이상 느린 트립 %": (sub[col] >= 1.5).mean() * 100,
            "유의하게 불리한 동": len(worse),
            "주 지표 불리 동(13단계)과 겹침 %": round(len(worse & main_worse) / max(len(main_worse), 1) * 100, 1),
            "경기/서울 배수": reg.loc[2, "중앙 비율 배수"],
            "인천/서울 배수": reg.loc[1, "중앙 비율 배수"],
            "가장 비슷한 경로 = 최단 도착 경로 %": same_as_fastest,
        })
    return pd.DataFrame(out).round(3)


def transit_loss_by_set(valid_rows):
    """A·B 연결: 대중교통 정황 트립을 추천 묶음 안/밖으로 나눠 시간 손실(실제 − 추천 최단, 분) 비교."""
    transit = valid_rows[valid_rows.midstay_kind.isin(TRANSIT_STAY)].assign(loss=lambda d: -d[MAIN_GAP])
    rows = []
    for region in ["전체", "서울", "인천", "경기"]:
        d = transit if region == "전체" else transit[transit.sido == region]
        inside, outside = d[~d.out_set], d[d.out_set]
        test = stats.mannwhitneyu(outside.loss, inside.loss)
        for name, grp in [("추천 묶음 안", inside), ("추천 묶음 밖", outside)]:
            rows.append({
                "지역": region,
                "그룹": name,
                "정황 트립": len(grp),
                "실제 − 추천 중앙값(분)": grp.loss.median(),
                "실제가 추천보다 느린 %": (grp.loss > 0).mean() * 100,
                "손실 중앙값(분, 느린 트립)": grp.loss[grp.loss > 0].median(),
                "안/밖 Mann–Whitney p": test.pvalue,
            })
    return pd.DataFrame(rows)


def main():
    rep = StepReport("16_hypothesis_b", "가설 B 검정 (추천 묶음 밖 이동) + 최종 결론")
    merged = read_table(METRICS_CSV).merge(read_table(OVERLAP_CSV), on=["date", "TRIP_NO"])
    merged["ori_emd_cd"] = merged.ori_emd_cd.astype(str)
    valid_rows = merged.dropna(subset=["cov_bestfit"]).copy()        # 중간 점이 충분해 겹침을 계산한 트립
    valid_rows["bestfit_idx"] = valid_rows.bestfit_idx.astype(int)
    valid_rows["out_set"] = valid_rows.cov_bestfit < IN_SET           # True = 어떤 추천과도 맞지 않음

    # B1·B2: 전체 + 지역별
    overall = pd.DataFrame([overall_row("전체", valid_rows)] +
                           [overall_row(region, valid_rows[valid_rows.sido == region]) for region in REGIONS])
    write_table(overall.round(4), OUT / "b_overall.csv")
    p0 = overall.iloc[0]["추천 묶음 밖 %(가중)"] / 100                 # 동별 검정 기준 = 수도권 전체(가중)

    # B4: 지역 간 차이, 가설 A 와의 관계
    crosstab = pd.crosstab(valid_rows.sido, valid_rows.out_set)
    chi = stats.chi2_contingency(crosstab)
    rho_fit = stats.spearmanr(valid_rows.cov_bestfit, valid_rows[MAIN_RATIO])
    rho_best = stats.spearmanr(valid_rows.cov_best, valid_rows[MAIN_RATIO])
    b4 = pd.DataFrame([
        {"검정": "지역 간 묶음 밖 비율 카이제곱", "통계량": chi.statistic, "p": chi.pvalue},
        {"검정": "Spearman cov_bestfit vs 소요 비율", "통계량": rho_fit.statistic, "p": rho_fit.pvalue},
        {"검정": "Spearman cov_best vs 소요 비율 (이전 지표)", "통계량": rho_best.statistic, "p": rho_best.pvalue},
    ])
    write_table(b4.round(5), OUT / "b_regions.csv")

    # B3: 동별
    dong_table = dong_test(valid_rows, "out_set", p0)
    write_table(dong_table.round(4), OUT / "b_by_dong.csv")
    main_sig = set(dong_table[dong_table["B 유의(추천 밖이 많음)"]].ori_emd_cd)

    # 민감도 (가설 B), 가설 A 민감도 (가장 비슷한 추천 경로 기준)
    sens = sensitivity(valid_rows, main_sig)
    write_table(sens, OUT / "b_sensitivity.csv")
    a2 = read_table(OUT / "a1_a2_by_dong.csv")
    a2["ori_emd_cd"] = a2.ori_emd_cd.astype(str)
    main_worse = set(a2[a2["전체보다 유의하게 불리"]].ori_emd_cd)
    valid_rows = valid_rows.merge(fastest_idx(), on=["date", "TRIP_NO"], how="left")
    valid_rows["bestfit_is_fastest"] = valid_rows.bestfit_idx == valid_rows.fastest_idx
    a_fit = fit_route_sensitivity(valid_rows, main_worse)
    write_table(a_fit, OUT / "a_fit_route_sensitivity.csv")
    loss_set = transit_loss_by_set(valid_rows)
    write_table(loss_set.round(4), OUT / "b_transit_loss.csv")

    # 최종 결론: 가설 A(소요시간) × 가설 B(추천 묶음 밖)
    pr = read_table(OUT / "priority_by_dong.csv")
    pr["ori_emd_cd"] = pr.ori_emd_cd.astype(str)
    final = pr.merge(a2[["ori_emd_cd", "전체보다 유의하게 불리"]], on="ori_emd_cd").merge(dong_table, on="ori_emd_cd", how="left")
    final["A 불리"] = final["전체보다 유의하게 불리"]
    final["B 유의"] = final["B 유의(추천 밖이 많음)"].fillna(False).astype(bool)
    a_worse, b_sig = final["A 불리"], final["B 유의"]
    final["결론"] = np.select(
        [a_worse & b_sig, a_worse, b_sig],
        ["개선 우선(A·B)", "소요시간 격차(A)", "경로 불일치(B)"],
        "해당 없음",
    )
    final = final.sort_values(["결론", "이용자 영향(하루)"], ascending=[True, False])
    write_table(final.round(3), OUT / "final_priority.csv")

    n_b_sig = len(main_sig)
    n_testable = int(dong_table.p_B.notna().sum())
    print(overall.round(3).T.to_string())
    print(f"동별 기준 p0(가중) = {p0:.3f} / 카이제곱 p={chi.pvalue:.2g} / "
          f"Spearman bestfit rho={rho_fit.statistic:.3f} p={rho_fit.pvalue:.2g}")
    print("동별 B 유의", n_b_sig, "/", n_testable)
    print(sens.to_string(index=False))
    print(a_fit.T.to_string())
    print(loss_set.round(2).to_string(index=False))
    print(final["결론"].value_counts().to_string())
    show_cols = ["시군구", "동", "지역", "비율 중앙값", "차이 중앙값(분)", "묶음 밖 비율", "이용자 영향(하루)"]
    print(final[final["결론"] == "개선 우선(A·B)"].head(15)[show_cols].round(2).to_string(index=False))

    # ---- 정량 리포트 ----
    total = overall.iloc[0]                           # '전체' 줄
    rep.change("트립 수 (지표 × 겹침 → 겹침 계산 가능)", len(merged), len(valid_rows), "건")
    rep.value("추천 묶음(최대 6개) 밖 트립", round(total["추천 묶음 밖 %"], 1), "%",
              f"95% CI {total['묶음 밖 CI 하한 %']:.1f}~{total['묶음 밖 CI 상한 %']:.1f}, 가중 {total['추천 묶음 밖 %(가중)']:.1f}%")
    rep.value("무작위 다른 동 궤적이 묶음 안", round(total["무작위 다른 동이 묶음 안 %"], 1), "%",
              f"실제 {total['추천 묶음 안 %']:.1f}%, B2 p={total['B2 p']:.2g}")
    rep.value("최단 경로 1개와 일치 (이전 기준)", round(total["최단 경로 1개와 일치 %"], 1), "%")
    rep.value("Spearman ρ (cov_bestfit vs 소요 비율)", round(float(rho_fit.statistic), 3), "", f"p={rho_fit.pvalue:.2g}")
    total_loss = loss_set[loss_set["지역"] == "전체"].set_index("그룹")
    rep.value("정황 트립 실제 − 추천 중앙값: 묶음 안 / 밖",
              f"{total_loss.loc['추천 묶음 안', '실제 − 추천 중앙값(분)']:.1f} / {total_loss.loc['추천 묶음 밖', '실제 − 추천 중앙값(분)']:.1f}",
              "분", f"Mann–Whitney p={total_loss['안/밖 Mann–Whitney p'].iloc[0]:.2g}")
    rep.change("동 수 (B 검정 가능 → 추천 밖이 유의하게 많음)", n_testable, n_b_sig, "개")
    for verdict, n_dong in final["결론"].value_counts().items():
        rep.value(f"최종 결론: {verdict}", int(n_dong), "개 동")
    for fname in ["b_overall.csv", "b_by_dong.csv", "b_regions.csv", "b_sensitivity.csv",
                  "a_fit_route_sensitivity.csv", "b_transit_loss.csv", "final_priority.csv"]:
        saved = read_table(OUT / fname)
        rep.output(OUT / fname, len(saved), saved.shape[1])
    rep.finish()


def fastest_idx():
    """트립별 최단 도착 경로 번호 (route_overlap 과 같은 정의: 조회 시각 ~ 도착이 가장 짧은 경로)."""
    routes = read_table(ROUTES, columns=["date", "TRIP_NO", "route_idx", "arr_time", "query_departure_kst"])
    query_ts = pd.to_datetime(routes.query_departure_kst).map(lambda ts: int(ts.timestamp()))
    routes["total"] = routes.arr_time - query_ts
    best = routes.loc[routes.groupby(["date", "TRIP_NO"]).total.idxmin(), ["date", "TRIP_NO", "route_idx"]]
    return best.rename(columns={"route_idx": "fastest_idx"})


if __name__ == "__main__":
    main()
