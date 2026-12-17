"""
[09 viz] 표본 트립(정제 2단계 기준)의 품질 지표 — 육안 검토 지도를 만들기 위한 준비 단계

 트립마다
  n_points        : 정제 2단계 후 점 수 (새 출발 ~ 터미널 2km 첫 진입)
  n_vee_removed   : 그 구간에서 V자 이탈로 제거된 점 수 (1단계 점 수 − 2단계 점 수)
  n_head / n_tail : 잘라낸 출발 전 체류 점 수 / 잘라낸 공항 내 기록 점 수
  path_km, max_kmh(최대 1분 속도), max_gap_min(최대 기록 공백), max_kmh_5min(최대 5분 평균 속도),
  detour(우회율 = 경로 길이 / 직선거리)

 입력: data/csv/sample/api_sample.csv, data/csv/clean/{날짜}.csv, data/csv/refined/{날짜}.csv
 출력: data/csv/sample/sample_quality.csv, result/viz/sample_quality_summary.csv
"""
import numpy as np
import pandas as pd

from src.geo import haversine_m
from src.storage import CSV_DIR, RESULT, read_table, write_table
from src.report import StepReport

SAMPLE = CSV_DIR / "sample" / "api_sample.csv"
CLEAN_DIR = CSV_DIR / "clean"
REF_DIR = CSV_DIR / "refined"
OUT = CSV_DIR / "sample" / "sample_quality.csv"
SUMMARY = RESULT / "viz" / "sample_quality_summary.csv"


def window_speed(lat, lon, times, window_s: float = 300.0) -> float:
    """각 점에서 5분 뒤 점까지의 '경로 거리 / 시간' 중 최대값(km/h)."""
    step_m = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    cum = np.r_[0, np.cumsum(step_m)]                     # 누적 경로 길이
    ahead = np.searchsorted(times, times + window_s)      # 각 점에서 5분 이상 지난 첫 점
    starts = np.where(ahead < len(times))[0]              # 5분 뒤 점이 있는 시작점만
    ends = ahead[starts]
    path_m = cum[ends] - cum[starts]
    dt_s = times[ends] - times[starts]
    return float(np.max(path_m / dt_s * 3.6))


def metrics(trip_pts: pd.DataFrame) -> dict:
    """정제 2단계 궤적 하나의 품질 지표."""
    lat = trip_pts.lat.to_numpy()
    lon = trip_pts.lon.to_numpy()
    times = trip_pts.time.to_numpy().astype("datetime64[s]").astype(np.int64).astype(float)   # 초
    dist = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt = np.diff(times)
    return {
        "path_km": dist.sum() / 1000,
        "max_kmh": float(np.max(dist / dt * 3.6)),
        "max_gap_min": float(dt.max() / 60),
        "max_kmh_5min": window_speed(lat, lon, times),
    }


def main():
    rep = StepReport("09_sample_quality", "표본 품질 지표")
    sample = read_table(SAMPLE)
    rows = []
    for date, day_rows in sample.groupby("date"):
        ids = set(day_rows.TRIP_NO)
        clean_pts = read_table(CLEAN_DIR / f"{date}.csv")          # 1단계 궤적
        clean_pts = clean_pts[clean_pts.TRIP_NO.isin(ids)]
        ref_pts = read_table(REF_DIR / f"{date}.csv")              # 2단계 궤적
        ref_pts = ref_pts[ref_pts.TRIP_NO.isin(ids)]
        clean_by_trip = dict(tuple(clean_pts.groupby("TRIP_NO")))
        for trip_no, trip_pts in ref_pts.groupby("TRIP_NO"):
            trip_pts = trip_pts.sort_values("time")
            row = day_rows[day_rows.TRIP_NO == trip_no].iloc[0]
            clean_trip = clean_by_trip[trip_no]
            inside = clean_trip[(clean_trip.time >= row.dep_t) & (clean_trip.time <= row.arr_t)]
            rows.append({
                "date": date,
                "TRIP_NO": trip_no,
                **metrics(trip_pts),
                "n_vee_removed": len(inside) - len(trip_pts),          # 구간 안에서 V자로 빠진 점
                "n_head": int((clean_trip.time < row.dep_t).sum()),    # 새 출발 전 잘라낸 점
                "n_tail": int((clean_trip.time > row.arr_t).sum()),    # 도착 후 잘라낸 점
            })
    quality = sample.drop(columns=["path_km"], errors="ignore").merge(pd.DataFrame(rows), on=["date", "TRIP_NO"])
    quality["detour"] = quality.path_km / quality.straight_km
    write_table(quality, OUT)

    def pct(mask):
        return f"{int(mask.sum()):,}건 ({mask.mean()*100:.1f}%)"

    def pcts_text(values, pctls=(10, 50, 90)):
        return " / ".join(f"{np.percentile(values, pctl):.0f}" for pctl in pctls)

    avg_kmh = quality.straight_km / (quality.duration_min / 60)
    summary = pd.DataFrame([
        ("표본 트립", f"{len(quality):,}건"),
        ("V자 이탈점이 제거된 트립", pct(quality.n_vee_removed > 0)),
        ("출발 전 체류를 잘라낸 트립", pct(quality.stay_trimmed_min > 0)),
        ("공항 내 기록을 30분 이상 잘라낸 트립", pct(quality.tail_cut_min >= 30)),
        ("5분 이상 기록 공백이 있는 트립", pct(quality.max_gap_min >= 5)),
        ("5분 평균 속도 150km/h 초과 트립", pct(quality.max_kmh_5min > 150)),
        ("우회율 2.5배 이상", pct(quality.detour >= 2.5)),
        ("소요시간 p10 / p50 / p90 (분)", pcts_text(quality.duration_min)),
        ("점 수 p10 / p50 / p90", pcts_text(quality.n_points)),
        ("트립 평균속도(직선/소요) p50 / p99 (km/h)", pcts_text(avg_kmh, (50, 99))),
    ], columns=["항목", "값"])
    write_table(summary, SUMMARY)
    print(summary.to_string(index=False))

    # ---- 정량 리포트 ----
    rep.change("열 수 (표본 → 품질 지표 추가)", sample.shape[1], quality.shape[1], "개")
    n_after = quality.n_points.sum()
    n_before = n_after + quality.n_vee_removed.sum() + quality.n_head.sum() + quality.n_tail.sum()
    rep.change("1단계 → 2단계 점 수 (표본 합)", int(n_before), int(n_after), "점", "V자 제거 + 출발 전 + 도착 후 잘라냄")
    rep.value("V자 이탈 제거 트립 비율", round(float((quality.n_vee_removed > 0).mean() * 100), 1), "%")
    rep.value("출발 전 체류 잘라낸 트립 비율", round(float((quality.stay_trimmed_min > 0).mean() * 100), 1), "%")
    rep.value("우회율 2.5배 이상 트립 비율", round(float((quality.detour >= 2.5).mean() * 100), 1), "%")
    rep.output(OUT, len(quality), quality.shape[1])
    rep.output(SUMMARY, len(summary), summary.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
