"""
[07 routes] Google Directions 호출 전 비용 견적

정제 2단계 후 트립(54,055건, 표본을 뽑는 바로 그 트립)을 '사실상 같은 요청'끼리 묶으면 실제로 몇 번 호출해야 하는지 계산합니다.
 캐시 키 = (출발점 스냅 격자, 도착점 기준, 평일/주말, 출발 시각(1시간 단위))
  - 출발점: 정제 2단계에서 다시 잡은 새 출발점 (Google 요청에 실제로 넣는 좌표)
  - 출발점 스냅: 50m(원본 격자) / 250m / 500m / 1km
  - 도착점 기준: 실제 도착 격자(터미널 2km 첫 진입 점, 50m) / 가까운 터미널(T1·T2)
 → 이 견적을 보고 '동별 20건 표본'(약 1만 건) 방식으로 결정했습니다.
 처음에는 정제 전 트립(58,721건)으로 견적을 냈으나, 표본과 같은 모집단으로 비교하도록 07단계(경유 의심 표시 다음)로 옮겼습니다.

 입력: data/csv/trips/trip_refined.csv
 출력: result/routes/api_call_estimate.csv
"""
import numpy as np
import pandas as pd

from src.storage import CSV_DIR, RESULT, read_table, write_table
from src.report import StepReport

TRIPS = CSV_DIR / "trips" / "trip_refined.csv"
OUT = RESULT / "routes" / "api_call_estimate.csv"

FREE_PER_MONTH = 10_000      # Directions(legacy) Essentials 월 무료 한도
USD_PER_1000 = 5.0           # 10,001~100,000건 구간 단가
LAT_M = 111_000.0            # 위도 1도 ≈ 111km


def snap(lat, lon, size_m):
    """위경도를 size_m 크기 격자 칸 번호('행_열' 문자열)로 바꾼다."""
    lat_step = size_m / LAT_M
    lon_step = size_m / (LAT_M * np.cos(np.radians(37.5)))     # 경도 1도 길이는 위도에 따라 줄어듦
    row = np.floor(lat / lat_step).astype(int).astype(str)
    col = np.floor(lon / lon_step).astype(int).astype(str)
    return row + "_" + col


def cost_usd(calls: int) -> float:
    """월 1회 실행 기준 비용 (무료 한도 초과분만 과금)."""
    return max(calls - FREE_PER_MONTH, 0) / 1000 * USD_PER_1000


def main():
    rep = StepReport("07_estimate_api_calls", "Google API 호출 수·비용 견적")
    trips = read_table(TRIPS)                           # 정제 2단계 후 트립은 모두 유효 트립
    dep = pd.to_datetime(trips.dep_t)
    trips["daytype"] = np.where(dep.dt.dayofweek >= 5, "주말", "평일")
    trips["hour"] = dep.dt.hour

    dest_options = [
        ("실제 도착 격자", snap(trips.arr_lat.to_numpy(), trips.arr_lon.to_numpy(), 50)),
        ("가까운 터미널", trips.terminal.to_numpy()),
    ]
    daytype = trips.daytype.to_numpy()
    hour = trips.hour.astype(str).to_numpy()
    rows = []
    for snap_m in [50, 250, 500, 1000]:
        ori_key = snap(trips.ori_lat.to_numpy(), trips.ori_lon.to_numpy(), snap_m)
        for dest_name, des_key in dest_options:
            key = pd.Series(ori_key) + "|" + des_key + "|" + daytype + "|" + hour   # 캐시 키
            calls = key.nunique()                              # 서로 다른 요청 수 = 필요한 호출 수
            rows.append({
                "출발점_스냅": f"{snap_m}m",
                "도착점_기준": dest_name,
                "호출_수": calls,
                "트립_대비_%": round(calls / len(trips) * 100, 1),
                "비용_USD(월 1회 실행)": round(cost_usd(calls), 1),
            })
    est = pd.DataFrame(rows)

    write_table(est, OUT)
    print(f"정제 2단계 후 트립 {len(trips):,}건")
    print(est.to_string(index=False))

    # ---- 정량 리포트 ----
    worst = est.iloc[0]                              # 50m 스냅 + 실제 도착 격자 (가장 덜 묶임)
    best = est.loc[est["호출_수"].idxmin()]           # 호출 수가 가장 적은 조합
    rep.change("호출 수 (트립마다 호출 → 가장 많이 묶었을 때)", len(trips), int(best["호출_수"]), "회",
               f"{best['출발점_스냅']} 스냅 + {best['도착점_기준']}")
    rep.change("비용 (50m·실제 격자 → 최소 조합)", worst["비용_USD(월 1회 실행)"], best["비용_USD(월 1회 실행)"], "USD")
    rep.output(OUT, len(est), est.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
