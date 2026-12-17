"""
[15 stats] 가설 B 입력 — 실제 이동 궤적이 Google 추천 경로 묶음(최대 6개) 안에 있나

 트립마다 (정제 2단계 궤적, Google 후보 경로 overview polyline 최대 6개)를 비교합니다.
 사람마다 조금 늦더라도 편한 경로를 고르므로, '최단 경로 하나'가 아니라 '추천 묶음 중 어느 하나'와 맞는지를 봅니다.
  cov_bestfit   : 후보 경로 각각의 1km 안 비율 중 최댓값 (실제와 가장 비슷한 추천 경로)  ★ 가설 B 주 지표
  bestfit_idx   : 그 경로의 route_idx (가설 A 민감도: 이 경로의 탑승 시간으로 비율 재계산)
  cov_bestfit_500 : 같은 값의 반경 500m 버전 (민감도)
  base_rand_set : 기준선 ② (묶음 버전) 다른 동 실제 궤적을 이 트립의 추천 묶음과 비교한 최댓값
                  = "아무 이동이나 대도 묶음 안에 드는 정도" → 묶음이 너무 넓어 뭐든 맞는 것은 아닌지 점검
  cov_best      : 실제 점 중 '최단 도착 경로' 1km 안에 있는 비율 (보조: 이전 주 지표)
  cov_any       : 실제 점 중 '후보 중 하나라도' 1km 안에 있는 비율 (점마다 다른 경로여도 됨, 참고)
  dist_med_best : 실제 점 → 최단 도착 경로 거리 중앙값(m)
  base_alt      : 기준선 ① 같은 트립의 '다른 후보 경로'가 최단 도착 경로 1km 안에 있는 비율의 중앙값
                  = "추천 경로끼리도 이 정도는 다르다" (정상 범위)
  base_rand     : 기준선 ② 같은 날짜·같은 시도·'다른 동' 트립의 실제 궤적을 이 트립의 최단 도착 경로와 비교
                  = "아무 경로나 대도 이 정도는 겹친다" (공항 근처 공통 구간 효과)
  cov_*_500     : 반경 500m 버전 (민감도)
 경로 앞뒤 2km(출발 근처·터미널 진입)는 모든 경로가 겹치므로 빼고 계산합니다.

 실행
  python -m src.stats.route_overlap               # 아직 계산 안 한 날짜를 모두 계산
  python -m src.stats.route_overlap 2024-08-19    # 지정한 날짜만 (다시) 계산
  → 날짜별 결과를 data/csv/metrics/route_overlap_parts/ 에 저장하고, 11일이 모두 모이면 하나로 합칩니다.

 입력: data/csv/metrics/trip_metrics.csv, data/csv/routes/routes.csv, data/csv/refined/{날짜}.csv
 출력: data/csv/metrics/route_overlap.csv
"""
import sys
import numpy as np
import pandas as pd

from src.geo import decode_polyline, haversine_m
from src.storage import CSV_DIR, read_table, write_table
from src.report import StepReport

METRICS_CSV = CSV_DIR / "metrics" / "trip_metrics.csv"
ROUTES = CSV_DIR / "routes" / "routes.csv"
REF_DIR = CSV_DIR / "refined"
PARTS = CSV_DIR / "metrics" / "route_overlap_parts"
OUT = CSV_DIR / "metrics" / "route_overlap.csv"
COVER_R_M = 1000              # 겹침 판정 반경(m): 주 지표
COVER_R_SMALL_M = 500         # 겹침 판정 반경(m): 민감도
TRIM_M = 2000                 # 출발·도착 주변 제외 반경
MIN_MID_PTS = 5               # 비교할 중간 점이 이보다 적으면 지표 없음(NaN)
PARTNER_TRIES = 20            # 기준선 ② 짝을 찾을 때 무작위로 뽑아 보는 횟수
RNG = np.random.default_rng(7)


def to_xy(lat, lon, lat0):
    """위경도 → 평면 좌표(m). 수도권 정도 범위에서는 이 근사로 충분하고 거리 계산이 빨라짐."""
    m_per_deg = 111_320.0
    x = np.asarray(lon) * m_per_deg * np.cos(np.radians(lat0))
    y = np.asarray(lat) * m_per_deg
    return np.c_[x, y]


def dist_to_polyline(pts, line):
    """점 pts(n,2) 각각에서 꺾은선 line(m,2)까지의 최단거리(m). 모든 선분에 수선을 내려 가장 가까운 값."""
    seg_start = line[:-1]                                  # 선분 시작점 (m-1, 2)
    seg_vec = line[1:] - line[:-1]                         # 선분 방향 벡터 (m-1, 2)
    start_to_pt = pts[:, None, :] - seg_start[None, :, :]  # 선분 시작점 → 점 (n, m-1, 2)
    frac = (start_to_pt * seg_vec).sum(2) / (seg_vec**2).sum(1)
    frac = np.clip(frac, 0, 1)                             # 선분 위 투영 위치(0~1), 선분 밖이면 끝점
    proj = seg_start[None] + frac[..., None] * seg_vec[None]
    dist = np.sqrt(((pts[:, None, :] - proj) ** 2).sum(2))  # 점마다 선분마다 거리 (n, m-1)
    return dist.min(1)


def trim_ends(lat, lon, ori, arr):
    """출발·도착 2km 안의 점 제외 (모든 경로가 공유하는 구간)."""
    dist_to_ori = haversine_m(lat, lon, *ori)
    dist_to_arr = haversine_m(lat, lon, *arr)
    keep = (dist_to_ori > TRIM_M) & (dist_to_arr > TRIM_M)
    return lat[keep], lon[keep]


def densify(pts, step=200):
    """폴리라인 꼭짓점 사이를 200m 간격 점으로 채움 (경로끼리 비교할 때 사용)."""
    out = [pts[0]]
    for cur, nxt in zip(pts[:-1], pts[1:]):
        seg_len = haversine_m(cur[0], cur[1], nxt[0], nxt[1])
        n_fill = int(seg_len // step)                      # 사이에 채울 점 개수
        for i in range(1, n_fill + 1):
            fill_lat = cur[0] + (nxt[0] - cur[0]) * i / (n_fill + 1)
            fill_lon = cur[1] + (nxt[1] - cur[1]) * i / (n_fill + 1)
            out.append((fill_lat, fill_lon))
        out.append(nxt)
    return np.array(out)


def cover_ratio(lat, lon, lat0, best_line_xy):
    """점들 중 최단 도착 경로 1km 안에 있는 비율."""
    dist = dist_to_polyline(to_xy(lat, lon, lat0), best_line_xy)
    return (dist <= COVER_R_M).mean()


def load_routes():
    """트립별 최단 도착 경로 번호와 후보 경로 폴리라인 목록."""
    cols = ["date", "TRIP_NO", "route_idx", "dep_time", "arr_time", "query_departure_kst", "overview_polyline"]
    routes = read_table(ROUTES, columns=cols)
    query_ts = pd.to_datetime(routes.query_departure_kst).map(lambda ts: int(ts.timestamp()))
    routes["total"] = routes.arr_time - query_ts            # 조회 시각부터 도착까지(초)

    by_trip = routes.groupby(["date", "TRIP_NO"])
    best = routes.loc[by_trip.total.idxmin(), ["date", "TRIP_NO", "route_idx"]]
    best_idx = dict(zip(zip(best.date, best.TRIP_NO), best.route_idx))   # 트립 → 최단 도착 경로 번호
    poly = {trip_key: grp.sort_values("route_idx").overview_polyline.tolist() for trip_key, grp in by_trip}
    return best_idx, poly


def pick_partners(metrics):
    """기준선 ②용: 같은 날짜·같은 시도의 '다른 동' 트립을 하나 무작위로 짝지음.
    시드 고정 + 전체 트립을 항상 같은 순서로 돌기 때문에, 날짜를 나눠 돌려도 같은 짝이 나옴."""
    partner = {}
    for _, grp in metrics.groupby(["date", "sido"]):
        keys = list(zip(grp.date, grp.TRIP_NO))
        dongs = grp.ori_emd_cd.to_numpy()
        for i, trip_key in enumerate(keys):
            for _ in range(PARTNER_TRIES):
                j = RNG.integers(len(keys))
                if dongs[j] != dongs[i]:
                    partner[trip_key] = keys[j]
                    break
    return partner


def main(dates=None):
    rep = StepReport("15_route_overlap", "실제 궤적 ↔ 추천 경로 겹침")
    PARTS.mkdir(parents=True, exist_ok=True)
    metrics = read_table(METRICS_CSV)
    best_idx, poly = load_routes()

    # 계산할 날짜: 인자로 받은 날짜, 없으면 아직 결과 파일이 없는 날짜
    all_days = sorted(metrics.date.unique())
    if dates:
        todo = [day for day in all_days if day in dates]
    else:
        todo = [day for day in all_days if not (PARTS / f"{day}.csv").exists()]

    # 실제 궤적 미리 읽기
    traj = {}
    for date in todo:
        pts_day = read_table(REF_DIR / f"{date}.csv")
        trip_nos = set(metrics[metrics.date == date].TRIP_NO)
        pts_day = pts_day[pts_day.TRIP_NO.isin(trip_nos)]
        for trip_no, trip_pts in pts_day.groupby("TRIP_NO"):
            trip_pts = trip_pts.sort_values("time")
            traj[(date, trip_no)] = (trip_pts.lat.to_numpy(), trip_pts.lon.to_numpy())

    metrics = metrics.reset_index(drop=True)
    partner = pick_partners(metrics)

    n_calc = 0
    for date in todo:
        rows = []
        for row in metrics[metrics.date == date].itertuples(index=False):
            trip_key = (row.date, row.TRIP_NO)
            ori = (row.ori_lat, row.ori_lon)
            arr = (row.arr_lat, row.arr_lon)
            lat, lon = trim_ends(*traj[trip_key], ori, arr)
            if len(lat) < MIN_MID_PTS:
                rows.append({"date": date, "TRIP_NO": row.TRIP_NO, "n_mid_pts": len(lat)})
                continue

            lat0 = lat.mean()                                    # 평면 좌표 기준 위도
            pts_xy = to_xy(lat, lon, lat0)
            lines = [np.array(decode_polyline(enc)) for enc in poly[trip_key]]
            lines_xy = [to_xy(line[:, 0], line[:, 1], lat0) for line in lines]
            best_i = best_idx[trip_key]
            best_line_xy = lines_xy[best_i]
            dist_all = np.stack([dist_to_polyline(pts_xy, line) for line in lines_xy])   # (경로 수, 점 수)
            dist_best = dist_all[best_i]

            # 기준선 ①: 다른 후보 경로(끝 2km 제외, 200m 간격 점)가 최단 도착 경로 근처에 있는 비율
            alt = []
            for j, line in enumerate(lines):
                if j == best_i:
                    continue
                dense = densify(line)
                alt_lat, alt_lon = trim_ends(dense[:, 0], dense[:, 1], ori, arr)
                if len(alt_lat) >= MIN_MID_PTS:
                    alt.append(cover_ratio(alt_lat, alt_lon, lat0, best_line_xy))
            base_alt = float(np.median(alt)) if alt else np.nan

            # 기준선 ②: 다른 동 실제 궤적 vs 이 트립의 최단 도착 경로
            base_rand = base_rand_set = np.nan
            partner_key = partner.get(trip_key)
            if partner_key in traj:
                partner_lat, partner_lon = trim_ends(*traj[partner_key], ori, arr)
                if len(partner_lat) >= MIN_MID_PTS:
                    base_rand = cover_ratio(partner_lat, partner_lon, lat0, best_line_xy)
                    partner_xy = to_xy(partner_lat, partner_lon, lat0)
                    base_rand_set = max((dist_to_polyline(partner_xy, line) <= COVER_R_M).mean() for line in lines_xy)

            near_1km = dist_all <= COVER_R_M          # (경로 수, 점 수) 1km 안 여부
            near_500m = dist_all <= COVER_R_SMALL_M
            cov_by_route = near_1km.mean(1)           # 경로별 1km 안 비율
            rows.append({
                "date": date,
                "TRIP_NO": row.TRIP_NO,
                "n_mid_pts": len(lat),
                "cov_best": (dist_best <= COVER_R_M).mean(),
                "cov_any": near_1km.any(0).mean(),                       # 점마다 '어느 경로든' 1km 안
                "cov_bestfit": float(cov_by_route.max()),                   # 경로별 비율 중 최댓값
                "bestfit_idx": int(np.argmax(cov_by_route)),                 # 같은 값이면 앞 번호(Google 순서)
                "cov_bestfit_500": float(near_500m.mean(1).max()),
                "cov_best_500": (dist_best <= COVER_R_SMALL_M).mean(),
                "cov_any_500": near_500m.any(0).mean(),
                "dist_med_best": float(np.median(dist_best)),
                "base_alt": base_alt,
                "base_rand": base_rand,
                "base_rand_set": base_rand_set,
            })
        write_table(pd.DataFrame(rows), PARTS / f"{date}.csv")
        n_calc += len(rows)
        print(date, len(rows), flush=True)

    rep.value("이번 실행에서 계산한 날짜 / 트립", f"{len(todo)} / {n_calc:,}", "일/건")
    parts = sorted(PARTS.glob("*.csv"))
    if len(parts) == metrics.date.nunique():                          # 11일이 모두 모였으면 하나로 합침
        overlap = pd.concat([read_table(part) for part in parts])
        write_table(overlap, OUT)
        print("saved", OUT)
        rep.change("트립 수 (지표 입력 → 겹침 지표 계산 가능)", len(metrics), int(overlap.cov_best.notna().sum()), "건",
                   "중간 점 5개 미만은 NaN")
        rep.value("cov_bestfit 중앙값 (실제 ↔ 가장 비슷한 추천 경로)", round(float(overlap.cov_bestfit.median()), 3), "")
        rep.value("base_rand_set 중앙값 (무작위 다른 동 ↔ 추천 묶음)", round(float(overlap.base_rand_set.median()), 3), "")
        rep.value("cov_best 중앙값 (실제 ↔ 최단 도착 경로)", round(float(overlap.cov_best.median()), 3), "")
        rep.value("base_alt 중앙값 (추천끼리)", round(float(overlap.base_alt.median()), 3), "")
        rep.value("base_rand 중앙값 (무작위 다른 동)", round(float(overlap.base_rand.median()), 3), "")
        rep.value("실제 점 → 최단 도착 경로 거리 중앙값", round(float(overlap.dist_med_best.median()), 1), "m")
        rep.output(OUT, len(overlap), overlap.shape[1])
    rep.finish()


if __name__ == "__main__":
    main(sys.argv[1:] or None)
