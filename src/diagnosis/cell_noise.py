"""
[02 diagnosis] 위치 좌표의 측위 노이즈(정밀도) 진단 — 원본 CSV 만 사용

 아이디어
  같은 트립에서 연속한 두 행(60초 간격)이 모두 '보행'(DYNA_DYN_KD_CD=2)이면 실제 이동은 1분에 수십 m 수준.
  그런데 좌표 간 거리가 그보다 훨씬 크면 그 차이는 측위 노이즈입니다.
  '정지'(=1) 연속 구간에서 좌표가 바뀌는 경우, '차량'(=3) 연속 구간의 이동 거리도 같은 방식으로 봅니다.
  → 정제 1단계의 속도 기준(150km/h)을 정하는 근거가 됩니다.

 입력: data/raw/{날짜}.csv
 출력: result/diagnosis/cell_noise_summary.csv
"""
import time
import numpy as np
import pandas as pd

from src.geo import haversine_m
from src.storage import RESULT, read_raw, raw_files, write_table
from src.report import StepReport

OUT = RESULT / "diagnosis" / "cell_noise_summary.csv"
COLS = ["TRIP_NO", "DYNA_DYN_KD_CD", "DPR_MT1_UNIT_TM", "DPR_CELL_XCRD", "DPR_CELL_YCRD", "DYNA_MVMT_SPED"]
QS = [0, 5, 10, 25, 50, 75, 90, 95, 100]   # 보고할 백분위수


def step_table(df: pd.DataFrame) -> pd.DataFrame:
    """연속한 두 행(같은 트립, 정확히 60초 간격)의 (앞 상태, 뒤 상태, 거리, 시간차) 표."""
    df = df.sort_values(["TRIP_NO", "DPR_MT1_UNIT_TM"])
    same = df["TRIP_NO"].to_numpy()[1:] == df["TRIP_NO"].to_numpy()[:-1]   # 같은 트립 안의 연속 쌍만
    kd = df["DYNA_DYN_KD_CD"].to_numpy()
    lat = df["DPR_CELL_YCRD"].to_numpy()
    lon = df["DPR_CELL_XCRD"].to_numpy()

    dist = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    times = pd.to_datetime(df["DPR_MT1_UNIT_TM"]).to_numpy()
    dt = (times[1:] - times[:-1]).astype("timedelta64[s]").astype(float)
    pairs = pd.DataFrame({"kd_prev": kd[:-1], "kd_next": kd[1:], "dist_m": dist, "dt_s": dt})
    return pairs[same & (dt == 60)]


def main():
    rep = StepReport("02_diagnosis_cell_noise", "위치 정밀도 진단")
    t0 = time.perf_counter()
    parts = []
    n_rows = 0
    for raw_path in raw_files():
        raw = read_raw(raw_path, COLS)
        n_rows += len(raw)
        parts.append(step_table(raw))
        print(raw_path.name, "done", flush=True)
    steps = pd.concat(parts, ignore_index=True)

    kinds = {"정지→정지": 1, "보행→보행": 2, "차량→차량": 3}      # 앞·뒤 상태가 같은 연속 쌍
    rows = []
    for name, kd_code in kinds.items():
        mask = (steps.kd_prev == kd_code) & (steps.kd_next == kd_code)
        dist = steps.loc[mask, "dist_m"]
        moved = dist[dist > 0]                                      # 좌표가 바뀐 쌍
        row = {"구간": name, "연속쌍_수": len(dist), "좌표변화_비율": round(len(moved) / len(dist), 4)}
        for pct in QS:
            row[f"전체_p{pct}_m"] = round(np.percentile(dist, pct), 1)
        for pct in QS:
            row[f"좌표변화시_p{pct}_m"] = round(np.percentile(moved, pct), 1) if len(moved) else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    elapsed_s = time.perf_counter() - t0
    out["측정조건"] = f"data/raw 11일치, 같은 트립 내 60초 간격 연속 행, 실행 {elapsed_s:.0f}s"
    write_table(out, OUT)
    print(out.drop(columns="측정조건").to_string(index=False))

    # ---- 정량 리포트 ----
    rep.change("원본 행 → 분석한 60초 연속 쌍", n_rows, len(steps), "개")
    for row in rows:
        pcts = f"{row['전체_p10_m']} / {row['전체_p50_m']} / {row['전체_p90_m']}"
        note = f"쌍 {row['연속쌍_수']:,}개, 좌표 변화 {row['좌표변화_비율']*100:.1f}%"
        rep.value(f"{row['구간']} 1분 이동 p10 / p50 / p90", pcts, "m", note)

    car = out[out["구간"] == "차량→차량"].iloc[0]
    rep.value("차량 1분 이동 p95 → 환산 속도", round(car["전체_p95_m"] * 60 / 1000, 1), "km/h",
              "150km/h 정제 기준의 근거")
    rep.output(OUT, len(out), out.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
