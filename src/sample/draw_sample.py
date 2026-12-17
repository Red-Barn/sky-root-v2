"""
[08 sample] Google 경로 조회용 층화 표본 (동마다 같은 수를 뽑음)

 층(strata) = 출발 법정동 (정제 2단계에서 새 출발점 좌표로 찾은 EMD_CD)
  - 정제 2단계 후 트립이 MIN_PER_DONG(20)건 이상인 동만 포함 → 동별 검정에 필요한 최소 표본
  - 동마다 최대 CAP_PER_DONG(20)건 단순 무작위 추출, 시드 42 고정 → 누가 돌려도 같은 표본
  - 동당 20건으로 정한 이유: Google API 비용 최소화 (10,560건, 약 $3)

 입력: data/csv/trips/trip_refined.csv
 출력: data/csv/sample/api_sample.csv, result/sample/sample_summary.csv
"""
import pandas as pd

from src.storage import CSV_DIR, RESULT, read_table, write_table
from src.report import StepReport

TRIPS = CSV_DIR / "trips" / "trip_refined.csv"
OUT = CSV_DIR / "sample" / "api_sample.csv"
SUMMARY = RESULT / "sample" / "sample_summary.csv"

MIN_PER_DONG = 20
CAP_PER_DONG = 20
SEED = 42


def main():
    rep = StepReport("08_draw_sample", "동별 층화 표본 추출")
    trips = read_table(TRIPS)
    trips["dong_key"] = trips.ori_emd_cd
    size = trips.dong_key.map(trips.dong_key.value_counts())          # 각 트립이 속한 동의 트립 수
    pool = trips[size >= MIN_PER_DONG]                             # 표본 대상(모집단)
    # 동마다 무작위로 최대 20건 (g.sample 은 행 순서에 따라 결과가 정해지므로 CSV 도 행 순서를 그대로 유지)
    def pick(dong_trips):
        n_pick = min(len(dong_trips), CAP_PER_DONG)
        return dong_trips.sample(n_pick, random_state=SEED)

    sample = pool.groupby("dong_key", group_keys=False).apply(pick)
    sample = sample.reset_index(drop=True)
    write_table(sample, OUT)

    dep = pd.to_datetime(sample.dep_t)
    pool_dep = pd.to_datetime(pool.dep_t)
    weekend_pct = (dep.dt.dayofweek >= 5).mean() * 100
    pool_weekend_pct = (pool_dep.dt.dayofweek >= 5).mean() * 100
    sido_counts = [str(int((sample.ori_sido == sido_cd).sum())) for sido_cd in ["11", "28", "41"]]
    n_t1 = int((sample.terminal == "T1").sum())
    n_t2 = int((sample.terminal == "T2").sum())
    rows = [
        ("정제 2단계 후 트립", len(trips)),
        (f"표본 대상 동 (트립 {MIN_PER_DONG}건 이상)", pool.dong_key.nunique()),
        ("표본 대상 동의 트립 (모집단)", len(pool)),
        ("모집단 / 전체 유효 트립 %", round(len(pool) / len(trips) * 100, 1)),
        ("표본 트립 = 호출 수", len(sample)),
        ("표본 주말 비율 % / 모집단 주말 비율 %", f"{weekend_pct:.1f} / {pool_weekend_pct:.1f}"),
        ("표본 소요시간 중앙값 / 모집단 (분)", f"{sample.duration_min.median():.0f} / {pool.duration_min.median():.0f}"),
        ("표본 서울/인천/경기", " / ".join(sido_counts)),
        ("표본 T1 / T2 도착", f"{n_t1} / {n_t2}"),
    ]
    out = pd.DataFrame(rows, columns=["항목", "값"])
    write_table(out, SUMMARY)
    print(out.to_string(index=False))

    # ---- 정량 리포트 ----
    rep.change("출발 법정동 수 (전체 → 표본 대상)", trips.ori_emd_cd.nunique(), pool.dong_key.nunique(), "개")
    rep.change("트립 수 (정제 2단계 → 모집단)", len(trips), len(pool), "건")
    rep.change("트립 수 (모집단 → 표본)", len(pool), len(sample), "건")
    rep.change("주말 비율 (모집단 → 표본)", round(pool_weekend_pct, 2), round(weekend_pct, 2), "%p",
               "작을수록 표본 편향이 작음")
    rep.change("소요시간 중앙값 (모집단 → 표본)", round(float(pool.duration_min.median()), 1),
               round(float(sample.duration_min.median()), 1), "분")
    rep.output(OUT, len(sample), sample.shape[1])
    rep.output(SUMMARY, len(out), out.shape[1])
    rep.finish()


if __name__ == "__main__":
    main()
