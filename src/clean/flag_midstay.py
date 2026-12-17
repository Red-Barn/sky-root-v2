"""
[06 clean] 경유지 의심 표시 (지우지 않고 '표시'만 → 분석에서 포함/제외 결과를 둘 다 냄)

트립(정제 2단계 결과)마다 '반경 500m 안에 가장 오래 머문 구간'을 찾고, 그 위치를 분류합니다.
 - 30분 이상 체류는 정제 2단계의 출발 재정의로 이미 잘렸으므로 실제로는 10~29분 체류가 대상
 분류 (체류 중심점 기준)
   terminal_near : 터미널 3km 안 (공항 주차장·진입로 정체 등)
   bus_stop      : 버스 정류장 150m 안 (환승·대기 가능성)
   rail_station  : 지하철·철도역 300m 안 (환승·열차 대기 가능성)
   moving_slow   : 체류 구간 점의 절반 이상이 '차량' 상태 (정체 가능성)
   other         : 그 밖 (중간에 다른 곳에 들렀을 가능성이 가장 높음)
 추가 열
   midstay_min / midstay_kind / midstay_lat / midstay_lon
   flag_midstay20   : 가장 긴 체류가 20분 이상
   flag_detour_stop : 20분 이상 & other  ← '경유 의심' 핵심 플래그

 입력: data/csv/trips/trip_refined.csv, data/csv/refined/{날짜}.csv, data/open/*정류소정보.csv,
       data/open/수도권_역사정보_서울경기인천.csv (역 위도·경도)
 출력: trip_refined.csv 에 열 추가, result/clean/midstay_summary.csv
"""
import numpy as np
import pandas as pd

from src.geo import haversine_m
from src.clean.refine_trips import TERMINALS
from src.storage import CSV_DIR, OPEN_DIR, RESULT, read_table, write_table
from src.report import StepReport

REF = CSV_DIR / "trips" / "trip_refined.csv"
REF_DIR = CSV_DIR / "refined"
STOPS = [OPEN_DIR / "도시버스노선별정류소정보.csv", OPEN_DIR / "인천공항버스노선별정류소정보.csv"]
STATIONS = OPEN_DIR / "수도권_역사정보_서울경기인천.csv"
SUMMARY = RESULT / "clean" / "midstay_summary.csv"
STAY_R = 500      # 체류 반경(m)
STOP_R = 150      # 정류장 근처 판정 반경(m)
STATION_R = 300   # 역 근처 판정 반경(m). 역 좌표는 역사 중심 한 점이라 출입구·승강장 끝까지 고려해 정류장보다 넓게
TERM_R = 3000     # 터미널 근처 판정 반경(m)
CELL = 0.002      # 정류장 격자 색인 칸 크기(도) ≈ 200m
NEW_COLS = ["midstay_min", "midstay_kind", "midstay_lat", "midstay_lon", "flag_midstay20", "flag_detour_stop"]


def stop_index():
    """정류장 좌표를 200m 격자 칸별로 묶은 사전 → 근처 정류장 검색을 빠르게."""
    stops = pd.concat([pd.read_csv(path, usecols=["X좌표", "Y좌표"]) for path in STOPS]).drop_duplicates()
    stops = stops.rename(columns={"X좌표": "lon", "Y좌표": "lat"}).dropna()   # 좌표 없는 정류장 제외
    row_cell = (stops.lat // CELL).astype(int)
    col_cell = (stops.lon // CELL).astype(int)
    stops["cell"] = list(zip(row_cell, col_cell))
    return {cell: cell_stops[["lat", "lon"]].to_numpy() for cell, cell_stops in stops.groupby("cell")}


def near_stop(idx, lat, lon):
    """(la, lo) 150m 안에 정류장이 있는가. 자기 칸과 주변 8칸만 검사."""
    row_cell = int(lat // CELL)
    col_cell = int(lon // CELL)
    for drow in (-1, 0, 1):
        for dcol in (-1, 0, 1):
            stops_in_cell = idx.get((row_cell + drow, col_cell + dcol))
            if stops_in_cell is None:
                continue
            dist = haversine_m(lat, lon, stops_in_cell[:, 0], stops_in_cell[:, 1])
            if (dist <= STOP_R).any():
                return True
    return False


def station_coords():
    """수도권 지하철·철도역 좌표 (위도, 경도) 배열. 환승역처럼 같은 좌표가 여러 노선에 있으면 하나만."""
    stations = pd.read_csv(STATIONS, encoding="utf-8-sig")
    stations.columns = [col.lstrip("\ufeff") for col in stations.columns]   # 첫 열 이름에 BOM 이 한 번 더 붙어 있음
    coords = stations[["역위도", "역경도"]].dropna().drop_duplicates()
    return coords.to_numpy()


def near_station(stations, lat, lon):
    """(lat, lon) 300m 안에 역이 있는가. 역은 765개뿐이라 전부와 거리를 잰다."""
    dist = haversine_m(lat, lon, stations[:, 0], stations[:, 1])
    return dist.min() <= STATION_R


def longest_stay(lat, lon, times):
    """반경 500m 안에 머문 가장 긴 구간 (머문 초, 시작 인덱스, 끝 인덱스)."""
    best = (0.0, 0, 0)
    i = 0
    n_pts = len(times)
    while i < n_pts:
        j = i
        while j + 1 < n_pts and haversine_m(lat[i], lon[i], lat[j + 1], lon[j + 1]) <= STAY_R:
            j += 1
        if times[j] - times[i] > best[0]:
            best = (times[j] - times[i], i, j)
        i = j + 1
    return best


def main():
    rep = StepReport("06_flag_midstay", "경유 의심 표시")
    trips = read_table(REF)
    old_cols = [col for col in NEW_COLS if col in trips.columns]       # 이전 실행에서 붙인 열 (다시 실행할 때)
    n_cols_before = trips.drop(columns=old_cols).shape[1]
    idx = stop_index()
    stations = station_coords()
    out = []
    for date in sorted(trips.date.unique()):
        pts_day = read_table(REF_DIR / f"{date}.csv")
        for trip_no, trip_pts in pts_day.groupby("TRIP_NO"):
            trip_pts = trip_pts.sort_values("time")
            lat = trip_pts.lat.to_numpy()
            lon = trip_pts.lon.to_numpy()
            kd = trip_pts.kd.to_numpy()
            times = trip_pts.time.to_numpy().astype("datetime64[s]").astype(np.int64)
            dur, i, j = longest_stay(lat, lon, times)

            # 체류 구간 중심점
            center_lat = lat[i:j + 1].mean()
            center_lon = lon[i:j + 1].mean()
            term_dist = min(haversine_m(center_lat, center_lon, term_lat, term_lon)
                            for term_lat, term_lon in TERMINALS.values())       # 가까운 터미널까지 거리
            vehicle_share = (kd[i:j + 1] == 3).mean()                          # 체류 구간 중 '차량' 상태 비율

            if term_dist <= TERM_R:
                kind = "terminal_near"
            elif near_stop(idx, center_lat, center_lon):
                kind = "bus_stop"
            elif near_station(stations, center_lat, center_lon):
                kind = "rail_station"
            elif vehicle_share >= 0.5:
                kind = "moving_slow"
            else:
                kind = "other"
            out.append({
                "date": date,
                "TRIP_NO": trip_no,
                "midstay_min": dur / 60,
                "midstay_kind": kind,
                "midstay_lat": center_lat,
                "midstay_lon": center_lon,
            })
        print(date, "ok", flush=True)
    midstay = pd.DataFrame(out)
    # 다시 실행해도 열이 중복되지 않도록 예전 열을 지우고 붙임
    trips = trips.drop(columns=old_cols)
    trips = trips.merge(midstay, on=["date", "TRIP_NO"], how="left")
    trips["flag_midstay20"] = trips.midstay_min >= 20
    trips["flag_detour_stop"] = trips.flag_midstay20 & (trips.midstay_kind == "other")
    write_table(trips, REF)

    long = trips[trips.flag_midstay20]
    rows = [
        ("전체 트립", len(trips)),
        ("가장 긴 체류 10분 이상", int((trips.midstay_min >= 10).sum())),
        ("가장 긴 체류 20분 이상", len(long)),
    ]
    for kind_name, count in long.midstay_kind.value_counts().items():
        rows.append((f"  └ 20분+ 위치: {kind_name}", int(count)))
    detour_med = trips[trips.flag_detour_stop].duration_min.median()
    other_med = trips[~trips.flag_detour_stop].duration_min.median()
    rows.append(("경유 의심 (20분+ & other)", int(trips.flag_detour_stop.sum())))
    rows.append(("소요 중앙값: 경유 의심 / 나머지 (분)", f"{detour_med:.0f} / {other_med:.0f}"))
    out = pd.DataFrame(rows, columns=["항목", "값"])
    write_table(out, SUMMARY)
    print(out.to_string(index=False))

    # ---- 정량 리포트 ----
    rep.change("trip_refined 열 수", n_cols_before, trips.shape[1], "개", "체류 정보 6열 추가 (행은 그대로)")
    rep.change("트립 수 (삭제 없음)", len(trips), len(trips), "건")
    rep.value("가장 긴 체류 20분 이상 트립", len(long), "건", f"{len(long)/len(trips)*100:.1f}%")
    rep.value("경유 의심 트립 (flag_detour_stop)", int(trips.flag_detour_stop.sum()), "건",
              f"{trips.flag_detour_stop.mean()*100:.2f}%")
    rep.value("가장 긴 체류 중앙값", round(float(trips.midstay_min.median()), 1), "분")
    rep.output(REF, len(trips), trips.shape[1])
    rep.output(SUMMARY, len(out), out.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
