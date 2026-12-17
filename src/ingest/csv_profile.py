"""
[01 ingest] 원본 CSV 점검

원본 유동인구 CSV 11개(하루 1개)를 정해진 자료형(src/storage.py 의 RAW_DTYPES)으로 읽어 보고
  - 문제없이 읽히는지 (결측 칸 수, 시간 범위)
  - 날짜별 행 수, 트립 수, 파일 크기, 읽기 시간, 메모리 사용량
을 측정해 기록합니다. 이후 모든 단계는 storage.read_raw() 로 같은 방식으로 원본을 읽습니다.

입력: data/raw/{날짜}.csv
출력: result/ingest/raw_csv_profile.csv
"""
import time
import pandas as pd

from src.storage import RAW_DTYPES, RESULT, raw_files, read_raw, write_table
from src.report import StepReport

OUT = RESULT / "ingest" / "raw_csv_profile.csv"


def profile(path) -> dict:
    """원본 CSV 한 개를 읽고 크기·시간·메모리를 잰다."""
    t0 = time.perf_counter()
    df = read_raw(path)                                       # 자료형을 지정해 전체 열을 읽음
    read_s = time.perf_counter() - t0
    return {
        "date": path.stem,
        "rows": len(df),
        "trips": df["TRIP_NO"].nunique(),
        "cols": df.shape[1],
        "csv_mb": round(path.stat().st_size / 2**20, 1),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 2**20, 1),   # 읽은 뒤 메모리에서 차지하는 크기
        "csv_read_s": round(read_s, 2),
        "null_cells": int(df.isna().sum().sum()),
        "first_time": df["DPR_MT1_UNIT_TM"].min(),
        "last_time": df["DPR_MT1_UNIT_TM"].max(),
    }


def main():
    rep = StepReport("01_ingest_csv_profile", "원본 CSV 점검")
    rows = []
    for raw_path in raw_files():
        prof = profile(raw_path)
        rows.append(prof)
        print(prof["date"], f"{prof['rows']:,}행", f"{prof['csv_read_s']}s", flush=True)
    out = pd.DataFrame(rows)
    write_table(out, OUT)
    print(out.to_string(index=False))

    # ---- 정량 리포트 ----
    rep.value("원본 CSV 파일 수", len(out), "개")
    rep.value("원본 총 행 수", int(out.rows.sum()), "행")
    rep.value("원본 총 트립 수(날짜별 합)", int(out.trips.sum()), "건")
    rep.change("용량 (파일 → 자료형 지정 후 메모리)", round(out.csv_mb.sum(), 1), round(out.memory_mb.sum(), 1), "MB",
               "범주형(category) 자료형으로 문자열 중복을 줄임")
    rep.value("원본 전체 읽기 시간 합", round(out.csv_read_s.sum(), 1), "초")
    rep.value("결측 칸 수", int(out.null_cells.sum()), "칸")
    rep.value("자료형 지정 열 수", len(RAW_DTYPES), "개")
    rep.output(OUT, len(out), out.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
