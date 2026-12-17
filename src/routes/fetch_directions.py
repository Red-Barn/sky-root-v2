"""
[10 routes] Google Directions API 호출 (대중교통: 버스 + 지하철 + 철도 전체)

 - 표본  : data/csv/sample/api_sample.csv (10,560건)
 - 요청  : 새 출발점(정제 2단계) → 도착 터미널(T1/T2) 좌표, mode=transit, alternatives=true
           (대안 경로는 같은 1회 호출 안에 포함되어 추가 비용 없음)
 - 출발 시각: 과거 날짜는 조회할 수 없으므로, 원래 트립과 '같은 요일·같은 시:분'인 가장 가까운 미래 시각
 - 저장  : 원본 응답 JSON 을 한 줄씩 data/api/directions_raw.jsonl 에 추가 (다시 호출하지 않고 재파싱 가능)
 - 이어하기: 이미 OK/ZERO_RESULTS 로 저장된 트립은 건너뜀
           → jsonl 에 표본 10,560건의 응답이 모두 저장되어 있으므로, 다시 실행하면 호출 0건(비용 0)
 - 안전장치: --limit 로 이번 실행 호출 수 상한, REQUEST_DENIED(키 문제) 시 즉시 중단

 실행 (프로젝트 루트, .env 에 GOOGLE_MAPS_API_KEY 필요 — .env 는 이 저장소에 포함하지 않음)
   python -m src.routes.fetch_directions --limit 10     # 시험 호출
   python -m src.routes.fetch_directions                # 전체
"""
import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.clean.refine_trips import TERMINALS
from src.storage import API_DIR, CSV_DIR, read_table
from src.report import StepReport

SAMPLE = CSV_DIR / "sample" / "api_sample.csv"
RAW_OUT = API_DIR / "directions_raw.jsonl"
URL = "https://maps.googleapis.com/maps/api/directions/json"
KST = timezone(timedelta(hours=9))
DONE_STATUS = {"OK", "ZERO_RESULTS"}                 # 다시 부를 필요 없는 응답
RETRY_STATUS = {"OVER_QUERY_LIMIT", "UNKNOWN_ERROR"}  # 잠시 후 재시도할 응답


def next_same_weekday(trip_dep: pd.Timestamp, now: datetime) -> datetime:
    """원래 트립과 같은 요일·시:분인 가장 가까운 미래 시각(KST). 최소 2시간 뒤."""
    target = datetime(now.year, now.month, now.day, trip_dep.hour, trip_dep.minute, tzinfo=KST)
    target += timedelta(days=(trip_dep.dayofweek - target.weekday()) % 7)
    while target <= now + timedelta(hours=2):
        target += timedelta(days=7)
    return target


def load_done() -> set:
    """이미 응답을 받은 (date, TRIP_NO) 집합."""
    done = set()
    if RAW_OUT.exists():
        with RAW_OUT.open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("status") in DONE_STATUS and "origin" in rec:   # 출발·목적지 기록이 없는 옛 요청은 무시
                    done.add((rec["date"], rec["TRIP_NO"]))
    return done


def call(params: dict, max_retry: int = 3) -> dict:
    """API 1회 호출 (실패하면 1·2·4초 쉬고 최대 3번 시도)."""
    import requests
    for attempt in range(max_retry):
        try:
            resp = requests.get(URL, params=params, timeout=20)
            body = resp.json()
            if body.get("status") not in RETRY_STATUS:
                return body
        except (requests.RequestException, ValueError) as err:
            body = {"status": "CLIENT_ERROR", "error_message": str(err)}
        time.sleep(2 ** attempt)
    return body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="이번 실행에서 보낼 최대 호출 수")
    ap.add_argument("--sleep", type=float, default=0.1, help="호출 간 대기(초)")
    args = ap.parse_args()
    rep = StepReport("10_fetch_directions", "Google Directions API 호출")

    sample = read_table(SAMPLE)
    done = load_done()
    keys = list(zip(sample.date, sample.TRIP_NO))
    not_done = [trip_key not in done for trip_key in keys]
    todo = sample[not_done]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"표본 {len(sample):,}건 / 완료 {len(done):,}건 / 이번 실행 {len(todo):,}건")

    counts = {}
    if len(todo):                                    # 호출할 것이 있을 때만 API 키 확인
        from dotenv import load_dotenv
        load_dotenv()
        key = os.getenv("GOOGLE_MAPS_API_KEY")
        if not key:
            raise SystemExit(".env 에 GOOGLE_MAPS_API_KEY 가 없습니다.")
        RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with RAW_OUT.open("a", encoding="utf-8") as fh:
            for i, row in enumerate(todo.itertuples(index=False), 1):
                dep = next_same_weekday(pd.Timestamp(row.dep_t), datetime.now(KST))
                term_lat, term_lon = TERMINALS[row.terminal]
                params = {
                    "origin": f"{row.ori_lat},{row.ori_lon}",
                    "destination": f"{term_lat},{term_lon}",
                    "mode": "transit",
                    "alternatives": "true",
                    "departure_time": int(dep.timestamp()),
                    "language": "ko",
                    "region": "kr",
                    "key": key,
                }
                body = call(params)
                status = body.get("status")
                counts[status] = counts.get(status, 0) + 1
                rec = {
                    "date": row.date,
                    "TRIP_NO": row.TRIP_NO,
                    "status": status,
                    "origin": params["origin"],
                    "destination": params["destination"],
                    "query_departure_kst": dep.isoformat(),
                    "requested_at": datetime.now(KST).isoformat(),
                    "response": body,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if status == "REQUEST_DENIED":
                    print("REQUEST_DENIED:", body.get("error_message"))
                    break
                if i % 100 == 0 or i == len(todo):
                    elapsed = time.perf_counter() - t0
                    print(f"{i:,}/{len(todo):,}  {counts}  {elapsed/60:.1f}분 경과", flush=True)
                time.sleep(args.sleep)
    print("상태별 건수:", counts)

    # ---- 정량 리포트 ----
    done_after = load_done() if counts else done          # 파일을 한 번만 다시 읽음 (호출이 없었으면 그대로)
    n_saved_before = sum(trip_key in done for trip_key in keys)
    n_saved_after = sum(trip_key in done_after for trip_key in keys)
    rep.change("응답이 저장된 표본 트립", n_saved_before, n_saved_after, "건")
    call_note = str(counts) if counts else "캐시로 모두 처리"
    rep.value("이번 실행 호출 수", sum(counts.values()), "회", call_note)
    rep.output(RAW_OUT)
    rep.finish()


if __name__ == "__main__":
    main()
