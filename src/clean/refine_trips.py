"""
[05 clean] 정제 2단계 — 출발·도착을 다시 정의하고 이상 트립을 걸러냄
(표본 296건을 AI 및 육안으로 검토한 결과를 반영해 정한 규칙)

 왜 필요한가?
  - 원본의 마지막 점은 '비행기 이륙 직전 활주로·탑승동'인 경우가 많아 공항 안 대기시간이 소요에 섞임
  - 원본의 첫 점은 '집·식당에 오래 머문 시간'이 포함된 경우가 많음
  → 실제 '공항까지 이동한 시간'만 남기도록 출발·도착 시점을 다시 잡습니다.

 규칙 (적용 순서대로)
  R2 V자 이탈 제거 : 점 1~3개가 수 km 밖으로 튀었다 돌아오는데 속도 기준(150km/h)에는 안 걸리는 경우
                     → 구간 a..c 의 경로 길이 > 직선 a-c × 3, 그리고 6km 이상 더 길고,
                       사이 점이 모두 a·c 에서 2km 이상 떨어져 있으면 사이 점 제거 (최대 3회 반복)
  R1 도착 재정의   : 터미널(T1·T2) 2km 안에 '처음' 들어온 시각 = 도착, 그 뒤 점은 자름.
  R3 출발 재정의   : 반경 500m 안에 30분 이상 머문 구간 중 도착 전 마지막 구간이 끝난 점 = 새 출발
  R5 출발지 배회   : 출발 후 5km 이상 움직였는데도 아직 출발점 2km 안이면 '배회'
                     → 출발 범위를 마지막으로 벗어나는 점을 새 출발로
  R6 긴 공백 제외  : 트립 안에 30분 이상 기록이 없는 구간이 있으면 제외
  R7 평균속도 하한 : 직선거리/소요 < 5km/h 이면 제외
  R4 사후 조건     : 새 출발이 영종도·섬이 아니며, 소요 ≥ 20분, 직선 ≥ 10km, 평균속도 ≤ 100km/h, 점 ≥ 10개
  출발 지역은 새 출발점 좌표로 읍면동 경계(emd_WGS84.json)에서 다시 찾음 (공간 검색: shapely STRtree)

 입력: data/csv/trips/trip_summary.csv, data/csv/clean/{날짜}.csv, data/open/emd_WGS84.json
 출력: data/csv/refined/{날짜}.csv           점 단위 (date, TRIP_NO, time, lat, lon, kd)
       data/csv/trips/trip_refined.csv       트립 단위 (새 출발·도착, 소요, 출발 법정동 등)
       data/csv/trips/sgg_names.csv          시군구 코드 → 이름 (가설 A 표에 사용)
       result/clean/refine_summary.csv       규칙별 제외·변경 건수
"""
import json
import numpy as np
import pandas as pd
from shapely.geometry import shape, Point
from shapely.strtree import STRtree

from src.geo import haversine_m
from src.storage import CSV_DIR, OPEN_DIR, RESULT, read_table, write_table
from src.report import StepReport

TRIPS = CSV_DIR / "trips" / "trip_summary.csv"
CLEAN_DIR = CSV_DIR / "clean"
OUT_DIR = CSV_DIR / "refined"
OUT_TRIPS = CSV_DIR / "trips" / "trip_refined.csv"
SGG_NAMES = CSV_DIR / "trips" / "sgg_names.csv"
SUMMARY = RESULT / "clean" / "refine_summary.csv"
EMD = OPEN_DIR / "emd_WGS84.json"

# T2 는 Google 대중교통 경로 종점(37.4699,126.4316)과 기존 근사값의 중간으로 보정
TERMINALS = {"T1": (37.4490, 126.4505), "T2": (37.4692, 126.4330)}
ARRIVE_RADIUS_M = 2000      # 터미널 도착 판정 반경 (1km 미도달 트립의 67%가 2km 안 공항 시설에서 끝나 상향)
VEE_FAR_M = 2000            # V자: 사이 점이 양 끝점 a·c 모두에서 이보다 멀리 떨어져야 이탈로 봄
VEE_DETOUR_RATIO = 3        # V자: a→c 경로 길이가 직선 거리의 이 배수를 넘어야 함
VEE_DETOUR_M = 6000         # V자: 경로 길이 - 직선 거리(돌아간 거리)가 이보다 커야 함
STAY_RADIUS_M = 500         # '머무름' 판정 반경
STAY_MIN_S = 30 * 60        # 30분 이상 머물면 '체류'
MIN_DURATION_MIN = 20       # 경로 소요시간 20분 이상
MIN_STRAIGHT_KM = 10        # 직선 거리 최소 10km
MAX_AVG_KMH = 100           # 평균 속도 100km/h 이하 (버스, 공항철도의 최대 속도 110km/h)
MIN_POINTS = 10             # 최소 점 개수 10개
ORIGIN_RADIUS_M = 2000      # 출발지 범위
LOITER_MIN_PATH_M = 5000    # 이만큼 움직였는데도 출발지 범위 안이면 '배회'
MANUAL_EXCLUDE = {          # 육안 검토(11/17)에서 사람이 직접 이상치로 판정한 2건 (AI 1차 판정은 '확인 필요', docs/ai_log.md 2-2)
    ("2024-08-22", "TRIP_509335"): "239분·평균 16km/h, 비정상적으로 느린 이동",
    ("2024-08-25", "TRIP_579797"): "출발 직후 바다 건너 직선 점프 + 28분 공백",
}
MAX_GAP_MIN = 30            # 30분 이상 기록이 없는 구간이 있으면 제외
MIN_AVG_KMH = 5             # 직선거리 / 시간이 5km/h 이하면 제외
ISLAND_EMD = {f"28110{code}" for code in range(145, 153)}   # 영종도 법정동(중산·운남·운서·운북·을왕·남북·덕교·무의)
ISLAND_SGG = {"28710", "28720"}                             # 강화군·옹진군

def remove_vee(lat, lon, keep):
    """R2: V자 이탈점을 keep 배열에서 False 로 바꾸고, 지운 점 수를 돌려준다."""
    removed = 0
    for _ in range(3):
        changed = False

        # 사이에 낀 점 개수 1~3
        for n_mid in (1, 2, 3):
            idx = np.where(keep)[0]          # 아직 남아 있는 점의 원래 번호
            n_kept = len(idx)
            if n_kept < n_mid + 2:           # 양 끝 2개 + 사이 n_mid 개가 안 되면 판정 불가
                continue

            kept_lat = lat[idx]
            kept_lon = lon[idx]
            step_m = haversine_m(kept_lat[:-1], kept_lon[:-1], kept_lat[1:], kept_lon[1:])
            cum = np.r_[0, np.cumsum(step_m)]                    # 누적 경로 길이

            start_idx = np.arange(n_kept - n_mid - 1)            # 시작 점 a
            end_idx = start_idx + n_mid + 1                      # 마지막 점 c
            path = cum[end_idx] - cum[start_idx]                 # a→c 경로 길이
            dist_ac = haversine_m(kept_lat[start_idx], kept_lon[start_idx],
                                  kept_lat[end_idx], kept_lon[end_idx])   # a→c 직선 거리

            # 사이 점이 모두 a·c 에서 VEE_FAR_M 넘게 떨어져 있는가
            far = np.ones(len(start_idx), bool)
            for offset in range(1, n_mid + 1):
                mid_idx = start_idx + offset
                dist_to_a = haversine_m(kept_lat[mid_idx], kept_lon[mid_idx], kept_lat[start_idx], kept_lon[start_idx])
                dist_to_c = haversine_m(kept_lat[mid_idx], kept_lon[mid_idx], kept_lat[end_idx], kept_lon[end_idx])
                far &= np.minimum(dist_to_a, dist_to_c) > VEE_FAR_M

            long_ratio = path > VEE_DETOUR_RATIO * dist_ac       # 경로가 직선의 3배 넘게 길고
            long_detour = path - dist_ac > VEE_DETOUR_M          # 6km 넘게 돌아갔고
            flag = np.where(long_ratio & long_detour & far)[0]   # 사이 점이 모두 멀리 있음

            last_end = -1
            for start in flag:                       # 겹치지 않게 앞에서부터 처리
                if start < last_end:
                    continue
                mid_points = idx[start + 1:start + n_mid + 1]
                keep[mid_points] = False
                removed += n_mid
                changed = True
                last_end = start + n_mid + 1

        if not changed:
            break

    return removed


def arrival_index(lat, lon):
    """R1: 터미널 2km 안에 처음 들어온 점의 인덱스와 그 터미널 이름."""
    dist_t1 = haversine_m(lat, lon, *TERMINALS["T1"])      # 점마다 T1까지 거리
    dist_t2 = haversine_m(lat, lon, *TERMINALS["T2"])      # 점마다 T2까지 거리
    dist_term = np.minimum(dist_t1, dist_t2)               # 둘 중 가까운 터미널까지 거리

    hit = np.where(dist_term <= ARRIVE_RADIUS_M)[0]        # 반경 안에 든 점들의 번호
    if len(hit) == 0:
        return None, None

    first = hit[0]                                         # 처음 들어온 점
    terminal = "T1" if dist_t1[first] <= dist_t2[first] else "T2"
    return int(first), terminal


def departure_index(lat, lon, times, end):
    """R3: 도착 전 마지막 '체류'(반경 500m 안 30분 이상)가 끝난 점의 인덱스."""
    start, i = 0, 0
    while i < end:
        j = i
        
        while j + 1 <= end and haversine_m(lat[i], lon[i], lat[j + 1], lon[j + 1]) <= STAY_RADIUS_M:
            j += 1  # i 에서 500m 안에 있는 동안 계속 늘림
            
        if times[j] - times[i] >= STAY_MIN_S:
            start = j
            
        i = j + 1
    return start


def build_sgg_names(summary: pd.DataFrame, refined: pd.DataFrame) -> pd.DataFrame:
    """시군구 코드(ori_sgg, 5자리) → 이름. 원본 출발 행의 시군구 이름(ORI_CCW_NM) 중 가장 많이 나온 값."""
    keys = ["date", "TRIP_NO"]
    merged = refined[keys + ["ori_sgg"]].merge(summary[keys + ["ORI_CCW_NM"]], on=keys)

    def most_common(ccw_names):
        return ccw_names.value_counts().index[0]

    names = merged.groupby("ori_sgg").ORI_CCW_NM.agg(most_common)
    names = names.rename("시군구").reset_index()
    return names.sort_values("ori_sgg").reset_index(drop=True)


def median_text(vals):
    """중앙값을 소수점 없이 문자열로 (요약표용)."""
    return f"{np.median(vals):.0f}"


def path_length_m(lat, lon):
    """연속한 점 사이 거리를 모두 더한 경로 길이(m)."""
    return haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:]).sum()


def main():
    rep = StepReport("05_refine_trips", "정제 2단계 (출발·도착 재정의)")
    trips = read_table(TRIPS)
    base = trips[trips.valid_clean]
    
    # 읍면동 경계 다각형을 읽고 공간 색인(STRtree)을 만듦 → 점이 어느 동 안에 있는지 빠르게 찾음
    geojson = json.loads(EMD.read_text(encoding="utf-8"))
    feats = [feat for feat in geojson["features"] if feat.get("geometry")]
    geoms = [shape(feat["geometry"]) for feat in feats]
    tree = STRtree(geoms)

    def emd_of(lat, lon):
        pt = Point(lon, lat)
        for cand in tree.query(pt):                  # 경계 상자가 겹치는 후보만 정밀 검사
            if geoms[cand].contains(pt):
                props = feats[cand]["properties"]
                return props["EMD_CD"], props["EMD_KOR_NM"]
        return None, None

    cnt = {
        "vee_points": 0, "vee_trips": 0,
        "no_terminal": 0, "tail_cut_trips": 0, "tail_cut_min": [],
        "stay_trimmed": 0, "stay_trim_min": [],
        "wander_trimmed": 0, "wander_trim_min": [],
        "manual": 0, "long_gap": 0,
        "no_emd": 0, "island_origin": 0, "short_dur": 0, "short_dist": 0,
        "too_fast": 0, "few_points": 0, "detour": 0,
    }
    
    out_rows = []
    pts_before, pts_after = 0, 0
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    for csv_path in sorted(CLEAN_DIR.glob("*.csv")):
        date = csv_path.stem
        pts_day = read_table(csv_path)
        trip_nos_today = set(base[base.date == date].TRIP_NO)
        pts_day = pts_day[pts_day.TRIP_NO.isin(trip_nos_today)]
        pts_before += len(pts_day)
        kept_pts = []
        
        for trip_no, trip_pts in pts_day.groupby("TRIP_NO", sort=False):
            trip_pts = trip_pts.sort_values("time")
            lat = trip_pts.lat.to_numpy()
            lon = trip_pts.lon.to_numpy()
            times = trip_pts.time.to_numpy().astype("datetime64[s]").astype(np.int64)   # 초 단위 정수 시각

            # R2 V자 이탈 제거
            keep = np.ones(len(trip_pts), bool)
            n_vee = remove_vee(lat, lon, keep)
            
            cnt["vee_points"] += n_vee
            cnt["vee_trips"] += int(n_vee > 0)
            
            trip_pts = trip_pts[keep]
            lat = lat[keep]
            lon = lon[keep]
            times = times[keep]

            # R1 도착 재정의
            arr_idx, term = arrival_index(lat, lon)
            
            if arr_idx is None:
                cnt["no_terminal"] += 1
                continue
            
            if arr_idx < len(lat) - 1:
                cnt["tail_cut_trips"] += 1
                cnt["tail_cut_min"].append((times[-1] - times[arr_idx]) / 60)

            # R3 출발 재정의
            dep_idx = departure_index(lat, lon, times, arr_idx)
            if dep_idx > 0:
                cnt["stay_trimmed"] += 1
                cnt["stay_trim_min"].append((times[dep_idx] - times[0]) / 60)

            # R5 배회: 출발점 2km 안에서 5km 이상 움직였으면 → 출발 범위를 마지막으로 벗어나는 점을 새 출발로
            dist_from_dep = haversine_m(lat[dep_idx:arr_idx + 1], lon[dep_idx:arr_idx + 1], lat[dep_idx], lon[dep_idx])
            inside = np.where(dist_from_dep <= ORIGIN_RADIUS_M)[0]
            far = dep_idx + int(inside[-1])           # 출발 범위 안에 있던 마지막 점
            wander_path = path_length_m(lat[dep_idx:far + 1], lon[dep_idx:far + 1])
            
            if far > dep_idx and wander_path >= LOITER_MIN_PATH_M:
                cnt["wander_trimmed"] += 1
                cnt["wander_trim_min"].append((times[far] - times[dep_idx]) / 60)
                dep_idx = far

            # 육안 검토 이상치
            if (date, trip_no) in MANUAL_EXCLUDE:
                cnt["manual"] += 1
                continue

            # R6 긴 공백
            if arr_idx - dep_idx >= 1:
                max_gap_s = np.diff(times[dep_idx:arr_idx + 1]).max()
                if max_gap_s >= MAX_GAP_MIN * 60:
                    cnt["long_gap"] += 1
                    continue

            # 새 출발 ~ 새 도착 구간의 지표
            seg = trip_pts.iloc[dep_idx:arr_idx + 1]
            path = path_length_m(lat[dep_idx:arr_idx + 1], lon[dep_idx:arr_idx + 1])
            dur = (times[arr_idx] - times[dep_idx]) / 60
            straight = haversine_m(lat[dep_idx], lon[dep_idx], lat[arr_idx], lon[arr_idx]) / 1000
            avg_kmh = straight / (dur / 60)
            emd_cd, emd_nm = emd_of(lat[dep_idx], lon[dep_idx])        # 새 출발점의 법정동

            # R4 사후 조건 + R7
            if emd_cd is None:
                cnt["no_emd"] += 1
                continue
            if emd_cd in ISLAND_EMD or emd_cd[:5] in ISLAND_SGG:
                cnt["island_origin"] += 1
                continue
            if dur < MIN_DURATION_MIN:
                cnt["short_dur"] += 1
                continue
            if straight < MIN_STRAIGHT_KM:
                cnt["short_dist"] += 1
                continue
            if avg_kmh > MAX_AVG_KMH:
                cnt["too_fast"] += 1
                continue
            if len(seg) < MIN_POINTS:
                cnt["few_points"] += 1
                continue
            if avg_kmh < MIN_AVG_KMH:
                cnt["detour"] += 1
                continue

            kept_pts.append(seg.assign(date=date))
            out_rows.append({
                "date": date,
                "TRIP_NO": trip_no,
                "terminal": term,
                "dep_t": seg.time.iloc[0],
                "arr_t": seg.time.iloc[-1],
                "duration_min": dur,
                "ori_lat": lat[dep_idx],
                "ori_lon": lon[dep_idx],
                "arr_lat": lat[arr_idx],
                "arr_lon": lon[arr_idx],
                "straight_km": straight,
                "n_points": len(seg),
                "ori_emd_cd": emd_cd,
                "ori_emd_nm": emd_nm,
                "ori_sido": emd_cd[:2],
                "ori_sgg": emd_cd[:5],
                "stay_trimmed_min": (times[dep_idx] - times[0]) / 60,
                "tail_cut_min": (times[-1] - times[arr_idx]) / 60,
                "path_km": path / 1000,
            })

        if kept_pts:
            pts = pd.concat(kept_pts, ignore_index=True)
            pts = pts[["date", "TRIP_NO", "time", "lat", "lon", "kd"]]
            write_table(pts, OUT_DIR / f"{date}.csv")
            pts_after += len(pts)
        print(date, "ok", flush=True)

    res = pd.DataFrame(out_rows)
    write_table(res, OUT_TRIPS)
    sgg = build_sgg_names(trips, res)
    write_table(sgg, SGG_NAMES)

    n_before = len(base)
    dur_pcts = [f"{np.percentile(res.duration_min, pct):.0f}" for pct in (10, 50, 90)]
    rows = [
        ("정제 1단계 후 트립", n_before),
        ("V자 이탈점 제거 (점 / 트립)", f"{cnt['vee_points']:,} / {cnt['vee_trips']:,}"),
        (f"터미널 {ARRIVE_RADIUS_M // 1000}km 미도달 → 제외", cnt["no_terminal"]),
        ("터미널 도달 후 기록 잘라냄 (트립 / 잘린 시간 중앙값 분)",
         f"{cnt['tail_cut_trips']:,} / {median_text(cnt['tail_cut_min'])}"),
        ("출발 전 체류 잘라냄 (트립 / 잘린 시간 중앙값 분)",
         f"{cnt['stay_trimmed']:,} / {median_text(cnt['stay_trim_min'])}"),
        ("육안 검토 이상치 → 제외", cnt["manual"]),
        ("출발지 2km 안 배회 잘라냄 (트립 / 잘린 시간 중앙값 분)",
         f"{cnt['wander_trimmed']:,} / {median_text(cnt['wander_trim_min'])}"),
        (f"{MAX_GAP_MIN}분 이상 기록 공백 → 제외", cnt["long_gap"]),
        ("새 출발이 영종도·섬 → 제외", cnt["island_origin"]),
        ("새 출발 위치가 경계 밖 → 제외", cnt["no_emd"]),
        (f"소요 {MIN_DURATION_MIN}분 미만 → 제외", cnt["short_dur"]),
        (f"직선거리 {MIN_STRAIGHT_KM}km 미만 → 제외", cnt["short_dist"]),
        (f"평균속도 {MAX_AVG_KMH}km/h 초과 → 제외", cnt["too_fast"]),
        (f"점 {MIN_POINTS}개 미만 → 제외", cnt["few_points"]),
        (f"평균속도 {MIN_AVG_KMH}km/h 미만 → 제외", cnt["detour"]),
        ("최종 트립", len(res)),
        ("최종 / 1단계 %", round(len(res) / n_before * 100, 1)),
        ("소요시간 p10 / p50 / p90 (분)", " / ".join(dur_pcts)),
        ("출발 법정동 수", res.ori_emd_cd.nunique()),
    ]
    out = pd.DataFrame(rows, columns=["항목", "값"])
    write_table(out, SUMMARY)
    print(out.to_string(index=False))

    # ---- 정량 리포트 ----
    old_dur = base[["date", "TRIP_NO", "duration_min"]].rename(columns={"duration_min": "old_min"})
    kept = res.merge(old_dur, on=["date", "TRIP_NO"])
    rep.change("트립 수", n_before, len(res), "건")
    rep.change("궤적 점 수", pts_before, pts_after, "행", "V자 제거 + 출발 전·도착 후 잘라냄 + 트립 제외")
    rep.change("소요시간 중앙값 (1단계 전체 → 2단계 최종)",
               round(float(base.duration_min.median()), 1),
               round(float(res.duration_min.median()), 1), "분")
    rep.change("소요시간 중앙값 (남은 트립만, 재정의 전 → 후)",
               round(float(kept.old_min.median()), 1),
               round(float(kept.duration_min.median()), 1), "분", "같은 트립에서 줄어든 시간")
    rep.value("V자 이탈 제거 점 / 트립", f"{cnt['vee_points']} / {cnt['vee_trips']}", "점/건")
    rep.value("터미널 2km 미도달 제외", cnt["no_terminal"], "건")
    rep.value("출발 전 체류 잘라낸 트립", cnt["stay_trimmed"], "건")
    rep.value("배회 잘라낸 트립", cnt["wander_trimmed"], "건")
    rep.value("출발 법정동 수", int(res.ori_emd_cd.nunique()), "개")
    rep.output(OUT_TRIPS, len(res), res.shape[1])
    rep.output(SGG_NAMES, len(sgg), sgg.shape[1])
    rep.output(SUMMARY, len(out), out.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
