"""
[04 clean] 정제 1단계 — 유효 트립의 궤적(1분 단위 점)에서 '튀는 점' 제거

 규칙
  1) 출발지 시각 ~ 도착지 시각 구간의 점만 남김
  2) 같은 시각에 중복된 행 제거
  3) 스파이크 제거: (앞 점→이 점) 속도와 (이 점→다음 점) 속도가 둘 다 MAX_KMH 초과인데
     (앞 점→다음 점) 속도는 MAX_KMH 이하인 점 = '튀었다가 제자리로 돌아온 점' → 제거
     출발·도착 점은 지우지 않음. 한 번 지우면 새로 생긴 스파이크가 있을 수 있어 최대 3회 반복
  4) 정제 후 점이 MIN_POINTS(10)개 미만이면 트립을 분석에서 제외

 입력: data/raw/{날짜}.csv, data/csv/trips/trip_summary.csv
 출력: data/csv/clean/{날짜}.csv            (점 단위: date, TRIP_NO, time, lat, lon, kd)
       result/clean/clean_summary.csv       (규칙별 제거 건수)
       trip_summary.csv 에 n_points, valid_clean 열 추가
"""
import numpy as np
import pandas as pd

from src.geo import haversine_m
from src.storage import CSV_DIR, RESULT, raw_files, read_raw, read_table, write_table
from src.report import StepReport

OUT_DIR = CSV_DIR / "clean"
TRIPS = CSV_DIR / "trips" / "trip_summary.csv"
SUMMARY = RESULT / "clean" / "clean_summary.csv"

MAX_KMH = 150.0      # 공항철도·고속도로 최대 속도 110km/h를 심하게 넘는 이동은 비현실적 점프로 봄
MAX_PASSES = 3
MIN_POINTS = 10


def speeds_kmh(lat, lon, times):
    """연속한 점 사이 속도(km/h)."""
    dist = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt = np.diff(times).astype("timedelta64[s]").astype(float)
    return dist / dt * 3.6


def clean_trip(trip_pts: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """트립 하나의 스파이크 점을 지우고 (남은 점, 지운 점 수)를 돌려준다."""
    removed = 0

    for _ in range(MAX_PASSES):
        lat = trip_pts.lat.to_numpy()
        lon = trip_pts.lon.to_numpy()
        times = trip_pts.time.to_numpy()

        speed = speeds_kmh(lat, lon, times)
        speed_in = speed[:-1]                     # 가운데 점(1..n-2) 기준 들어오는 속도
        speed_out = speed[1:]                     # 가운데 점(1..n-2) 기준 나가는 속도

        dist_skip = haversine_m(lat[:-2], lon[:-2], lat[2:], lon[2:])     # 가운데 점을 건너뛴 거리
        dt_skip = (times[2:] - times[:-2]).astype("timedelta64[s]").astype(float)

        speed_skip = dist_skip / dt_skip * 3.6
        spike = (speed_in > MAX_KMH) & (speed_out > MAX_KMH) & (speed_skip <= MAX_KMH)

        if not spike.any():
            break

        keep = np.ones(len(trip_pts), bool)
        keep[1:-1] = ~spike                              # 첫 점·끝 점은 항상 유지
        removed += int((~keep).sum())
        trip_pts = trip_pts[keep]

    return trip_pts, removed


def main():
    rep = StepReport("04_clean_trajectories", "정제 1단계 (스파이크 제거)")
    trips = read_table(TRIPS)

    # 재실행 오류 방지용
    n_cols_before = trips.drop(columns=["n_points", "valid_clean"], errors="ignore").shape[1]

    valid_trips = trips[trips.valid]
    stats = {"원본_행": 0, "구간밖_제거": 0, "중복시각_제거": 0, "스파이크_제거": 0, "스파이크_트립": 0}
    npts = {}
    total_out_rows = 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for raw_path in raw_files():
        date = raw_path.stem
        valid_today = valid_trips[valid_trips.date == date].set_index("TRIP_NO")
        pts = read_raw(raw_path, ["TRIP_NO", "DPR_MT1_UNIT_TM", "DPR_CELL_YCRD", "DPR_CELL_XCRD", "DYNA_DYN_KD_CD"])
        pts = pts[pts.TRIP_NO.isin(valid_today.index)].rename(columns={
            "DPR_MT1_UNIT_TM": "time",
            "DPR_CELL_YCRD": "lat",
            "DPR_CELL_XCRD": "lon",
            "DYNA_DYN_KD_CD": "kd"
            })

        stats["원본_행"] += len(pts)

        # 규칙 1) 출발~도착 시각 안의 점만
        ori_time = pts.TRIP_NO.map(valid_today.ORI_MT1_UNIT_TM)
        des_time = pts.TRIP_NO.map(valid_today.DES_MT1_UNIT_TM)

        inside = (pts.time >= ori_time) & (pts.time <= des_time)
        stats["구간밖_제거"] += int((~inside).sum())
        pts = pts[inside].sort_values(["TRIP_NO", "time"])

        # 규칙 2) 같은 시각 중복 제거
        before = len(pts)
        pts = pts.drop_duplicates(["TRIP_NO", "time"])
        stats["중복시각_제거"] += before - len(pts)

        # 규칙 3) 트립마다 스파이크 제거
        out = []
        for trip_no, trip_pts in pts.groupby("TRIP_NO", sort=False):
            cleaned, n_removed = clean_trip(trip_pts)

            stats["스파이크_제거"] += n_removed
            stats["스파이크_트립"] += int(n_removed > 0)
            npts[(date, trip_no)] = len(cleaned)
            out.append(cleaned)

        res = pd.concat(out, ignore_index=True)
        res.insert(0, "date", date)
        write_table(res, OUT_DIR / f"{date}.csv")

        total_out_rows += len(res)
        print(date, len(res), flush=True)

    # 규칙 4) 점 수 기준 → valid_clean
    trip_keys = zip(trips.date, trips.TRIP_NO)
    trips["n_points"] = [npts.get(key, 0) for key in trip_keys]       # 정제 대상이 아니던 트립은 0
    trips["valid_clean"] = trips.valid & (trips.n_points >= MIN_POINTS)
    write_table(trips, TRIPS)

    n_valid = int(trips.valid.sum())
    n_clean = int(trips.valid_clean.sum())
    # 점 10개 미만으로 제외된 트립의 점: 점 단위 CSV에는 남지만 다음 단계부터 쓰지 않으므로 리포트에서 뺌
    dropped_pts = int(trips.loc[trips.valid & ~trips.valid_clean, "n_points"].sum())
    summary = pd.DataFrame([
        {"항목": "정제 대상 트립", "값": n_valid},
        {"항목": "정제 대상 행", "값": stats["원본_행"]},
        {"항목": "출발~도착 구간 밖 행 제거", "값": stats["구간밖_제거"]},
        {"항목": "같은 시각 중복 행 제거", "값": stats["중복시각_제거"]},
        {"항목": f"스파이크 행 제거 (>{MAX_KMH:.0f}km/h 튀었다 복귀)", "값": stats["스파이크_제거"]},
        {"항목": "스파이크가 1개 이상 있던 트립", "값": stats["스파이크_트립"]},
        {"항목": f"점 {MIN_POINTS}개 미만으로 제외된 트립", "값": n_valid - n_clean},
        {"항목": "정제 후 유효 트립", "값": n_clean},
    ])
    write_table(summary, SUMMARY)
    print(summary.to_string(index=False))

    # ---- 정량 리포트 ----
    rep.change("궤적 점(행) 수", stats["원본_행"], total_out_rows - dropped_pts, "행",
               "유효 트립(valid_clean)의 점 기준")
    rep.value("  └ 구간 밖 제거", stats["구간밖_제거"], "행")
    rep.value("  └ 중복 시각 제거", stats["중복시각_제거"], "행")
    rep.value("  └ 스파이크 제거", stats["스파이크_제거"], "행")
    rep.value(f"  └ 점 {MIN_POINTS}개 미만 트립 제외", dropped_pts, "행",
              f"{n_valid - n_clean}건, 점 단위 CSV에는 남고 valid_clean=False로 표시")
    rep.change("유효 트립 수", n_valid, n_clean, "건")
    rep.value("스파이크가 있던 트립 비율", round(stats["스파이크_트립"] / n_valid * 100, 2), "%")
    rep.change("trip_summary 열 수 (n_points, valid_clean 추가)", n_cols_before, trips.shape[1], "개")
    rep.output(TRIPS, len(trips), trips.shape[1])
    rep.output(SUMMARY, len(summary), summary.shape[1])
    rep.value("점 단위 CSV 파일", len(raw_files()), "개", f"{OUT_DIR}/{{날짜}}.csv")
    rep.finish()


if __name__ == "__main__":
    main()
