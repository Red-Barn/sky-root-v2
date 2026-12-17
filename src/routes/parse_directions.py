"""
[11 routes] directions_raw.jsonl(원본 응답) → 분석용 표 2개

 data/csv/routes/routes.csv   : 트립 × 후보 경로 1행 (소요시간, 거리, 환승 수, 수단 구성, 전체 경로 polyline)
 data/csv/routes/steps.csv    : 경로 × 구간(step) 1행 (도보/버스/지하철/철도, 노선명, 구간 polyline)
 result/routes/fetch_summary.csv : 응답 상태별 건수, 경로 수 분포

 Google 응답 구조:  routes[] → legs[0] → steps[] (WALKING / TRANSIT ...)

 실제 궤적과 같은 구간을 비교하기 위한 시각 (모두 유닉스 초)
  board_time     : 첫 대중교통 탑승(출발) 시각
  alight_time    : 마지막 대중교통 하차(도착) 시각
  enter_2km_time : 대중교통을 타고 도착 터미널 2km 안에 처음 들어간 시각
                   (실제 궤적의 도착 = 터미널 2km 첫 진입과 같은 기준)
"""
import json
import numpy as np
import pandas as pd

from src.geo import decode_polyline, haversine_m
from src.clean.refine_trips import ARRIVE_RADIUS_M
from src.storage import API_DIR, CSV_DIR, RESULT, write_table
from src.report import StepReport

RAW = API_DIR / "directions_raw.jsonl"
OUT_DIR = CSV_DIR / "routes"
SUMMARY = RESULT / "routes" / "fetch_summary.csv"
RAIL = {"SUBWAY", "HEAVY_RAIL", "COMMUTER_TRAIN", "RAIL", "HIGH_SPEED_TRAIN", "METRO_RAIL"}
BUS = {"BUS", "INTERCITY_BUS", "TROLLEYBUS"}


def enter_radius_time(transit_steps, term_lat, term_lon):
    """대중교통 구간을 차례로 따라가며 터미널 반경(2km) 안에 처음 들어간 시각(유닉스 초).
    한 구간 안에서는 polyline 위 이동 거리에 비례해 출발~도착 시각을 나눈다 (구간 안 속도는 일정하다고 봄).
    끝까지 반경에 들어가지 않으면 마지막 하차 시각."""
    for step in transit_steps:
        dep_t = step["transit_details"]["departure_time"]["value"]
        arr_t = step["transit_details"]["arrival_time"]["value"]
        pts = np.array(decode_polyline(step["polyline"]["points"]))
        dist_term = haversine_m(pts[:, 0], pts[:, 1], term_lat, term_lon)
        inside = np.where(dist_term <= ARRIVE_RADIUS_M)[0]
        if not len(inside):
            continue
        step_m = haversine_m(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1])
        cum = np.r_[0, np.cumsum(step_m)]                 # 구간 시작부터 누적 거리
        frac = cum[inside[0]] / cum[-1] if cum[-1] > 0 else 0.0   # 처음 들어간 점까지 간 비율
        return dep_t + frac * (arr_t - dep_t)
    return transit_steps[-1]["transit_details"]["arrival_time"]["value"]


def parse_record(rec: dict) -> tuple[list, list]:
    """응답 1개 → (경로 행 목록, 구간 행 목록)."""
    routes, steps = [], []
    term_lat, term_lon = map(float, rec["destination"].split(","))   # 요청한 도착 터미널 좌표
    for route_no, route in enumerate(rec["response"].get("routes", [])):   # route_no=0 이 Google 1순위 추천
        leg = route["legs"][0]
        transit_steps = [step for step in leg["steps"] if step["travel_mode"] == "TRANSIT"]
        walk_steps = [step for step in leg["steps"] if step["travel_mode"] == "WALKING"]
        vehicles = [step["transit_details"]["line"]["vehicle"]["type"] for step in transit_steps]
        routes.append({
            "date": rec["date"],
            "TRIP_NO": rec["TRIP_NO"],
            "route_idx": route_no,
            "query_departure_kst": rec["query_departure_kst"],
            "duration_s": leg["duration"]["value"],
            "distance_m": leg["distance"]["value"],
            "dep_time": leg["departure_time"]["value"],    # 첫 탑승 출발 시각(유닉스 초)
            "arr_time": leg["arrival_time"]["value"],      # 도착 시각(유닉스 초)
            "board_time": transit_steps[0]["transit_details"]["departure_time"]["value"],
            "alight_time": transit_steps[-1]["transit_details"]["arrival_time"]["value"],
            "enter_2km_time": enter_radius_time(transit_steps, term_lat, term_lon),
            "n_transit_legs": len(transit_steps),
            "n_transfers": max(len(transit_steps) - 1, 0),
            "walk_s": sum(step["duration"]["value"] for step in walk_steps),
            "vehicle_types": "|".join(vehicles),
            "uses_rail": any(vehicle in RAIL for vehicle in vehicles),
            "uses_bus": any(vehicle in BUS for vehicle in vehicles),
            "overview_polyline": route["overview_polyline"]["points"],
        })
        for step_no, step in enumerate(leg["steps"]):
            td = step.get("transit_details", {})         # 도보 구간에는 없음 → 빈 사전
            line = td.get("line", {})
            steps.append({
                "date": rec["date"],
                "TRIP_NO": rec["TRIP_NO"],
                "route_idx": route_no,
                "step_idx": step_no,
                "travel_mode": step["travel_mode"],
                "vehicle_type": line.get("vehicle", {}).get("type"),
                "line_name": line.get("short_name") or line.get("name"),
                "num_stops": td.get("num_stops"),
                "dep_stop": td.get("departure_stop", {}).get("name"),
                "arr_stop": td.get("arrival_stop", {}).get("name"),
                "duration_s": step["duration"]["value"],
                "distance_m": step["distance"]["value"],
                "polyline": step["polyline"]["points"],
            })
    return routes, steps


def main():
    rep = StepReport("11_parse_directions", "API 응답 → 경로·구간 표")
    latest = {}
    n_lines = 0
    with RAW.open(encoding="utf-8") as fh:
        for line in fh:
            n_lines += 1
            rec = json.loads(line)
            latest[(rec["date"], rec["TRIP_NO"])] = rec   # 같은 트립이 여러 번 있으면 마지막 응답 사용
    routes, steps = [], []
    for rec in latest.values():
        if rec["status"] == "OK":
            rec_routes, rec_steps = parse_record(rec)
            routes += rec_routes
            steps += rec_steps
    routes_df = pd.DataFrame(routes)
    steps_df = pd.DataFrame(steps)
    write_table(routes_df, OUT_DIR / "routes.csv")
    write_table(steps_df, OUT_DIR / "steps.csv")

    status = pd.Series([resp["status"] for resp in latest.values()]).value_counts()
    rows = [{"항목": f"응답 {status_name}", "값": int(count)} for status_name, count in status.items()]
    routes_per_trip = routes_df.groupby(["date", "TRIP_NO"]).size()
    rows.append({"항목": "트립당 후보 경로 수 평균", "값": round(routes_per_trip.mean(), 2)})
    rows.append({"항목": "철도 포함 경로 비율 %", "값": round(routes_df.uses_rail.mean() * 100, 1)})
    rows.append({"항목": "버스 포함 경로 비율 %", "값": round(routes_df.uses_bus.mean() * 100, 1)})
    write_table(pd.DataFrame(rows), SUMMARY)
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- 정량 리포트 ----
    rep.change("jsonl 줄 → 트립별 최신 응답", n_lines, len(latest), "건", "같은 트립 중복 호출은 마지막만 사용")
    rep.change("OK 응답 트립 → 후보 경로", int(status.get("OK", 0)), len(routes_df), "행")
    rep.change("후보 경로 → 구간(step)", len(routes_df), len(steps_df), "행")
    rep.value("트립당 후보 경로 수 평균", round(float(routes_per_trip.mean()), 2), "개")
    rep.value("철도 포함 경로 비율", round(float(routes_df.uses_rail.mean() * 100), 1), "%")
    rep.output(RAW, note="입력")
    rep.output(OUT_DIR / "routes.csv", len(routes_df), routes_df.shape[1])
    rep.output(OUT_DIR / "steps.csv", len(steps_df), steps_df.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
