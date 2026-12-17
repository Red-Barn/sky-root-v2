"""
[03 trips] 트립 정의와 단계별 funnel(깔때기) 표

'트립' = 한 사람이 출발지에서 도착지까지 이동한 기록 묶음 (같은 TRIP_NO 의 1분 단위 행들).
분석 대상은 '수도권 육지에서 출발해 인천공항으로 가는 트립'이므로 아래 규칙을 차례로 적용합니다.

 규칙
  1) 출발지·도착지 행이 각각 정확히 1개씩 있는 트립         (구조가 온전한 트립만)
  2) 도착지가 공항 권역 행정동(중구 운서동·용유동)
  3) 출발지가 영종도·섬 밖(육지)                            (공항 안·영종도 안 이동 제외)
  4) 출발→도착 소요시간 10분 이상

 입력: data/raw/{날짜}.csv
 출력: data/csv/trips/trip_summary.csv  (트립 1개 = 1행, 키 = date + TRIP_NO)
       result/trips/funnel.csv          (규칙마다 남은 트립 수)
"""
import numpy as np
import pandas as pd

from src.geo import haversine_m
from src.storage import CSV_DIR, RESULT, raw_files, read_raw, write_table
from src.report import StepReport

OUT_TRIPS = CSV_DIR / "trips" / "trip_summary.csv"
OUT_FUNNEL = RESULT / "trips" / "funnel.csv"

AIRPORT_DONG = {("중구", "운서동"), ("중구", "용유동")}     # 인천공항이 있는 행정동
ISLAND_DONG_PREFIX = ("영종", "운서", "용유")               # 인천 중구 영종도 행정동 이름 앞부분
ISLAND_GU = {"옹진군", "강화군"}                            # 섬 지역은 육로 접근 분석에서 제외
TERMINALS = {"T1": (37.4490, 126.4505), "T2": (37.4670, 126.4335)}  # 터미널 근사 좌표(1단계용)
MIN_DURATION_MIN = 10

# 트립 요약에 필요한 원본 열만 읽어서 메모리·시간 절약
COLS = ["TRIP_NO", "MVMT_DIVS_NO", "DPR_MT1_UNIT_TM", "DPR_CELL_ID", "DPR_CELL_YCRD", "DPR_CELL_XCRD",
        "DPR_MEGA_NM", "DPR_CCW_NM", "DPR_ADNG_NM", "DPR_CELL_STAY_PLC_DIVS_NM"]


def summarize_day(path) -> pd.DataFrame:
    """하루치 원본 → 트립 1행 요약 (출발/도착 시각·좌표·지역, 소요시간, 가까운 터미널)."""
    df = read_raw(path, COLS)
    df = df.sort_values(["TRIP_NO", "DPR_MT1_UNIT_TM"])

    # 파일 이름 = 날짜
    df["date"] = path.stem

    is_origin = df["MVMT_DIVS_NO"].eq("출발지")
    is_destination = df["MVMT_DIVS_NO"].eq("도착지")
    group = df.groupby("TRIP_NO", sort=False)

    def count_origin(kinds):
        return (kinds == "출발지").sum()

    def count_dest(kinds):
        return (kinds == "도착지").sum()

    # 트립마다 행 수, 출발지 행 수, 도착지 행 수
    base = group.agg(
        date=("date", "first"),
        n_rows=("TRIP_NO", "size"),
        n_origin=("MVMT_DIVS_NO", count_origin),
        n_dest=("MVMT_DIVS_NO", count_dest),
    )

    # 출발지 행 / 도착지 행
    origin = df[is_origin].drop_duplicates("TRIP_NO").set_index("TRIP_NO")
    destination = df[is_destination].drop_duplicates("TRIP_NO").set_index("TRIP_NO")

    # 열 이름 정리: DPR_CELL_YCRD → ORI_YCRD (출발), DES_YCRD (도착)
    def short_name(raw_col):
        return raw_col.replace("DPR_", "").replace("CELL_", "")

    origin_cols = ["DPR_MT1_UNIT_TM", "DPR_CELL_ID", "DPR_CELL_YCRD", "DPR_CELL_XCRD",
                   "DPR_MEGA_NM", "DPR_CCW_NM", "DPR_ADNG_NM", "DPR_CELL_STAY_PLC_DIVS_NM"]
    dest_cols = ["DPR_MT1_UNIT_TM", "DPR_CELL_ID", "DPR_CELL_YCRD", "DPR_CELL_XCRD", "DPR_CCW_NM", "DPR_ADNG_NM"]
    origin_part = origin[origin_cols].rename(columns=lambda raw_col: "ORI_" + short_name(raw_col))
    dest_part = destination[dest_cols].rename(columns=lambda raw_col: "DES_" + short_name(raw_col))
    summary = base.join(origin_part)
    summary = summary.join(dest_part)

    summary["duration_min"] = (summary["DES_MT1_UNIT_TM"] - summary["ORI_MT1_UNIT_TM"]).dt.total_seconds() / 60

    # 도착점에서 각 터미널까지 거리 → 가까운 터미널
    for name, (lat, lon) in TERMINALS.items():
        summary[f"dist_{name}_m"] = haversine_m(summary["DES_YCRD"], summary["DES_XCRD"], lat, lon)
    summary["terminal"] = np.where(summary["dist_T1_m"] <= summary["dist_T2_m"], "T1", "T2")
    summary["dist_terminal_m"] = summary[["dist_T1_m", "dist_T2_m"]].min(axis=1)

    for col in ["ORI_MEGA_NM", "ORI_CCW_NM", "ORI_ADNG_NM", "ORI_STAY_PLC_DIVS_NM", "DES_CCW_NM", "DES_ADNG_NM"]:
        summary[col] = summary[col].astype("string")

    return summary.reset_index()


def main():
    rep = StepReport("03_define_trips", "트립 정의 (수도권 육지 → 인천공항)")
    parts = []
    for raw_path in raw_files():
        parts.append(summarize_day(raw_path))
        print(raw_path.stem, "요약 완료", flush=True)
    trips = pd.concat(parts, ignore_index=True)

    # ---- 규칙 1~4 를 누적(AND)으로 적용 ----
    rule1 = (trips.n_origin == 1) & (trips.n_dest == 1)

    dest_dong = zip(trips.DES_CCW_NM, trips.DES_ADNG_NM)
    to_airport = pd.Series([(ccw, adng) in AIRPORT_DONG for ccw, adng in dest_dong], index=trips.index)
    rule2 = rule1 & to_airport

    yeongjong = (trips.ORI_CCW_NM == "중구") & trips.ORI_ADNG_NM.fillna("").str.startswith(ISLAND_DONG_PREFIX)
    island = trips.ORI_CCW_NM.isin(ISLAND_GU) | yeongjong
    rule3 = rule2 & ~island
    rule4 = rule3 & (trips.duration_min >= MIN_DURATION_MIN)

    # 이후 단계는 valid == True 인 트립만 사용
    trips["valid"] = rule4

    # ---- funnel 표: 규칙마다 몇 건이 남고 몇 건이 빠졌는지 ----
    steps = [("전체 트립 (11일)", np.ones(len(trips), bool)),
             ("출발지·도착지 각 1개", rule1),
             ("도착지 = 공항 권역(운서동·용유동)", rule2),
             ("출발지 = 영종도·섬 밖(육지)", rule3),
             (f"소요시간 ≥ {MIN_DURATION_MIN}분", rule4)]

    rows, prev = [], None
    for name, mask in steps:
        n = int(np.sum(mask))
        rows.append({
            "단계": name,
            "트립_수": n,
            "전체_대비_%": round(n / len(trips) * 100, 2),
            "직전_대비_제거": None if prev is None else prev - n,
        })
        prev = n
    funnel = pd.DataFrame(rows)

    valid_trips = trips[trips.valid]

    def pcts_text(values):
        """p10 / p50 / p90 을 'a / b / c' 문자열로."""
        return " / ".join(f"{np.percentile(values, pct):.0f}" for pct in (10, 50, 90))

    n_home = int((valid_trips.ORI_STAY_PLC_DIVS_NM == "거주지").sum())
    mega_counts = [str(int((valid_trips.ORI_MEGA_NM == mega).sum())) for mega in ["서울특별시", "인천광역시", "경기도"]]
    extra = pd.DataFrame([
        {"단계": "(참고) 유효 중 거주지 출발", "트립_수": n_home},
        {"단계": "(참고) 유효 중 서울/인천/경기 출발", "트립_수": " / ".join(mega_counts)},
        {"단계": "(참고) 도착점-터미널 거리 p10/p50/p90 (m)", "트립_수": pcts_text(valid_trips.dist_terminal_m)},
        {"단계": "(참고) 소요시간 p10/p50/p90 (분)", "트립_수": pcts_text(valid_trips.duration_min)},
    ])
    funnel = pd.concat([funnel, extra], ignore_index=True)

    write_table(trips, OUT_TRIPS)
    write_table(funnel, OUT_FUNNEL)
    print(funnel.to_string(index=False))
    sgg_label = valid_trips.ORI_MEGA_NM + " " + valid_trips.ORI_CCW_NM
    print("\n출발 시군구 Top10\n", sgg_label.value_counts().head(10).to_string())

    # ---- 정량 리포트 ----
    rep.value("원본 행 수(요약 전)", int(trips.n_rows.sum()), "행")
    rep.change("행 → 트립 요약 (1트립 = 1행)", int(trips.n_rows.sum()), len(trips), "행")
    for name, mask in steps[1:]:
        rep.change(f"규칙 적용: {name}", len(trips), int(np.sum(mask)), "건")
    rep.change("유효 트립 (전체 → 최종)", len(trips), len(valid_trips), "건")
    rep.value("유효 트립 소요시간 중앙값", round(float(valid_trips.duration_min.median()), 1), "분")
    rep.value("유효 트립 서울/인천/경기", funnel.iloc[6]["트립_수"], "건")
    rep.output(OUT_TRIPS, len(trips), trips.shape[1])
    rep.output(OUT_FUNNEL, len(funnel), funnel.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
