"""
[12 metrics] 트립별 소요시간 지표 (가설 A 의 입력)

 실제 소요: actual_min = 새 출발 ~ 터미널 2km 첫 진입
  - 새 출발은 '도착 전 마지막 체류가 끝난 점'이라, 집 근처 도보·정류장 대기는 이미 잘려 있습니다.
    (표본의 94.7% 가 첫 점부터 '차량' 상태)
  → Google 쪽도 같은 구간(차량에 탄 순간 ~ 터미널 2km 첫 진입)으로 맞춰 비교합니다.

 Google 추천 소요 (트립당 후보 경로 최대 6개, '최단 도착' = 조회 시각 기준 가장 빨리 도착하는 경로)
  google_best_ride2km : 최단 도착 경로의 첫 탑승 ~ 터미널 2km 첫 진입                ★ 주 지표
  google_best_access  : 최단 도착 경로의 조회 시각 ~ 첫 탑승 (출발 대기 + 도보 + 정류장 대기)  ★ 보조 지표
  google_best_total   : 최단 도착 경로의 조회 시각 ~ 터미널 도착 (이전 주 지표, 견고성 버전으로 유지)
                        = access + ride2km + after2km(2km 진입 ~ 터미널 도착)
  google_top_ride     : Google 1순위 추천 경로의 탑승 기준 소요 (첫 출발 ~ 도착, 앱에 보이는 시간)
  google_best_ride    : 후보 중 가장 짧은 탑승 기준 소요

 지표: ratio_* = 추천 ÷ 실제,  gap_* = 추천 − 실제(분)   → 1(0)보다 크면 대중교통이 더 느림
       보조 지표(접근·대기)는 실제 쪽에 대응하는 구간이 없으므로 비율을 만들지 않고 분 단위로 따로 봅니다.
 가중치: weight = 동 모집단 트립 수 ÷ 동 표본 수  (동마다 20건씩만 뽑은 것을 합산할 때 보정)

 입력: data/csv/sample/api_sample.csv, data/csv/trips/trip_refined.csv, data/csv/routes/routes.csv
 출력: data/csv/metrics/trip_metrics.csv, result/metrics/metrics_summary.csv
"""
import numpy as np
import pandas as pd

from src.storage import CSV_DIR, RESULT, read_table, write_table
from src.report import StepReport

SAMPLE = CSV_DIR / "sample" / "api_sample.csv"
REFINED = CSV_DIR / "trips" / "trip_refined.csv"
ROUTES = CSV_DIR / "routes" / "routes.csv"
OUT = CSV_DIR / "metrics" / "trip_metrics.csv"
SUMMARY = RESULT / "metrics" / "metrics_summary.csv"
SIDO = {"11": "서울", "28": "인천", "41": "경기"}     # 법정동 코드 앞 2자리 → 시도

MAIN_METRIC = "google_best_ride2km"     # 주 지표 (13~17 단계가 모두 이 이름을 가져다 씀)
MAIN_RATIO = "ratio_best_ride2km"
MAIN_GAP = "gap_best_ride2km"
ACCESS_COL = "google_best_access"       # 보조 지표: 탑승 전 접근·대기(분)
METRICS = {                              # 비율·차이를 만드는 지표 (주 지표가 맨 앞)
    "google_best_ride2km": "최단 도착 경로: 첫 탑승~터미널 2km (주)",
    "google_best_total": "최단 도착 경로: 조회~도착, 대기 포함 (이전 주 지표)",
    "google_top_ride": "1순위 추천(탑승 기준)",
    "google_best_ride": "최단 추천(탑승 기준)",
}


def wmedian(values, weights):
    """가중 중앙값: 값을 정렬했을 때 누적 가중치가 절반을 넘는 첫 값."""
    order = np.argsort(values)
    values = np.asarray(values)[order]
    weights = np.asarray(weights)[order]
    cum_w = np.cumsum(weights)
    half_idx = np.searchsorted(cum_w, cum_w[-1] / 2)
    return float(values[half_idx])


def route_features(routes: pd.DataFrame) -> pd.DataFrame:
    """후보 경로 표 → 트립 1행 (1순위 / 최단 탑승 / 최단 도착 경로의 특징)."""
    query_ts = pd.to_datetime(routes.query_departure_kst).map(lambda ts: int(ts.timestamp()))   # 조회 시각(유닉스 초)
    routes = routes.assign(
        ride_min=routes.duration_s / 60,                          # 탑승 기준 소요
        total_min=(routes.arr_time - query_ts) / 60,              # 조회 시각 ~ 도착
        wait_min=(routes.dep_time - query_ts) / 60,               # 조회 시각 ~ 집 출발 (대기)
        access_min=(routes.board_time - query_ts) / 60,           # 조회 시각 ~ 첫 탑승 (대기 + 도보 + 정류장 대기)
        ride2km_min=(routes.enter_2km_time - routes.board_time) / 60,   # 첫 탑승 ~ 터미널 2km 진입
        after2km_min=(routes.arr_time - routes.enter_2km_time) / 60,    # 2km 진입 ~ 터미널 도착
    )
    keys = ["date", "TRIP_NO"]
    per_trip = routes.groupby(keys)
    top = routes[routes.route_idx == 0].set_index(keys)                     # Google 1순위
    best_ride = routes.loc[per_trip.ride_min.idxmin()].set_index(keys)      # 탑승 기준 최단
    best_total = routes.loc[per_trip.total_min.idxmin()].set_index(keys)    # 가장 빨리 도착
    return pd.DataFrame({
        "google_top_ride": top.ride_min,
        "google_top_transfers": top.n_transfers,
        "google_top_rail": top.uses_rail,
        "google_top_vehicles": top.vehicle_types,
        "google_top_walk_min": top.walk_s / 60,
        "google_best_ride": best_ride.ride_min,
        "google_best_ride_rail": best_ride.uses_rail,
        "google_best_total": best_total.total_min,
        "google_best_total_wait": best_total.wait_min,
        "google_best_total_rail": best_total.uses_rail,
        "google_best_total_transfers": best_total.n_transfers,
        "google_best_ride2km": best_total.ride2km_min,
        "google_best_access": best_total.access_min,
        "google_best_after2km": best_total.after2km_min,
        "google_any_rail": per_trip.uses_rail.any(),
        "google_n_routes": per_trip.size(),
        "google_ride_spread": per_trip.ride_min.max() - per_trip.ride_min.min(),   # 후보 경로끼리 소요 차이
    }).reset_index()


def main():
    rep = StepReport("12_trip_metrics", "트립별 소요시간 지표")
    sample = read_table(SAMPLE)
    pop = read_table(REFINED, columns=["ori_emd_cd"]).ori_emd_cd.value_counts()   # 동별 모집단 트립 수
    features = route_features(read_table(ROUTES))
    metrics = sample.merge(features, on=["date", "TRIP_NO"], how="inner")
    metrics = metrics.rename(columns={"duration_min": "actual_min"})
    for metric in METRICS:
        short = metric.removeprefix("google_")            # 예: google_best_ride2km → best_ride2km
        metrics[f"ratio_{short}"] = metrics[metric] / metrics.actual_min
        metrics[f"gap_{short}"] = metrics[metric] - metrics.actual_min
    n_sample = metrics.ori_emd_cd.map(metrics.ori_emd_cd.value_counts())   # 동별 표본 수
    metrics["weight"] = metrics.ori_emd_cd.map(pop) / n_sample
    metrics["sido"] = metrics.ori_sido.map(SIDO)
    dep = pd.to_datetime(metrics.dep_t)
    metrics["dep_hour"] = dep.dt.hour
    metrics["daytype"] = np.where(dep.dt.dayofweek >= 5, "주말", "평일")
    write_table(metrics, OUT)

    rows = []
    for excl in (False, True):                       # 경유 의심 포함 / 제외 두 버전
        rows_all = metrics[~metrics.flag_detour_stop] if excl else metrics
        for region in ["전체", "서울", "인천", "경기"]:
            rows_region = rows_all if region == "전체" else rows_all[rows_all.sido == region]
            for metric, name in METRICS.items():
                short = metric.removeprefix("google_")
                ratio = rows_region[f"ratio_{short}"]
                gap = rows_region[f"gap_{short}"]
                rows.append({
                    "경유 의심": "제외" if excl else "포함",
                    "지역": region,
                    "추천 기준": name,
                    "트립 수": len(rows_region),
                    "비율 중앙값": round(ratio.median(), 2),
                    "비율 중앙값(가중)": round(wmedian(ratio, rows_region.weight), 2),
                    "차이 중앙값(분)": round(gap.median(), 1),
                    "차이 중앙값(분, 가중)": round(wmedian(gap, rows_region.weight), 1),
                    "대중교통이 더 느린 비율 %": round((ratio > 1).mean() * 100, 1),
                    "1.5배 이상 느린 비율 %": round((ratio >= 1.5).mean() * 100, 1),
                    "2배 이상 느린 비율 %": round((ratio >= 2).mean() * 100, 1),
                    "탑승 전 접근·대기 중앙값(분, 가중)": round(wmedian(rows_region[ACCESS_COL], rows_region.weight), 1),
                })
    out = pd.DataFrame(rows)
    write_table(out, SUMMARY)
    print(f"트립 {len(metrics):,} / 동 {metrics.ori_emd_cd.nunique()}")
    print(out[out["경유 의심"] == "포함"].drop(columns="경유 의심").to_string(index=False))

    # ---- 정량 리포트 ----
    is_main = (out["경유 의심"] == "포함") & (out["지역"] == "전체") & (out["추천 기준"] == METRICS[MAIN_METRIC])
    main_row = out[is_main].iloc[0]                    # 주 지표: 전체·경유 포함
    n_feature = features.shape[1] - 2                  # date, TRIP_NO 제외
    rep.change("표본 트립 → 경로가 있는 트립", len(sample), len(metrics), "건")
    rep.change("열 수 (표본 → 지표 추가)", sample.shape[1], metrics.shape[1], "개",
               f"Google 특징 {n_feature} + 비율·차이 {len(METRICS) * 2} + 기타 4")
    rep.change("소요시간 중앙값 (실제 → 첫 탑승~2km 추천)", round(float(metrics.actual_min.median()), 1),
               round(float(metrics[MAIN_METRIC].median()), 1), "분")
    rep.value("주 지표: 첫 탑승~2km ÷ 실제 (가중 중앙값)", main_row["비율 중앙값(가중)"], "배")
    rep.value("주 지표: 첫 탑승~2km − 실제 (가중 중앙값)", main_row["차이 중앙값(분, 가중)"], "분")
    rep.value("주 지표: 1.5배 이상 느린 트립 비율", main_row["1.5배 이상 느린 비율 %"], "%")
    rep.value("보조 지표: 탑승 전 접근·대기 (가중 중앙값)", main_row["탑승 전 접근·대기 중앙값(분, 가중)"], "분")
    legacy = out[(out["경유 의심"] == "포함") & (out["지역"] == "전체") & (out["추천 기준"] == METRICS["google_best_total"])].iloc[0]
    rep.value("이전 주 지표: 조회~도착 ÷ 실제 (가중 중앙값)", legacy["비율 중앙값(가중)"], "배")
    rep.output(OUT, len(metrics), metrics.shape[1])
    rep.output(SUMMARY, len(out), out.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
