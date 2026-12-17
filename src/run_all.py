"""
전체 파이프라인을 순서대로 실행하는 스크립트.

  python -m src.run_all                 # 01~17 분석 단계 전체
  python -m src.run_all --from 12       # 12단계부터
  python -m src.run_all --only 13 14    # 지정한 단계만
  python -m src.run_all --review        # 분석 단계 뒤에 육안 검토 도구(R1~R4)까지

각 단계는 별도 프로세스(python -m ...)로 실행합니다.
→ 스크립트를 하나씩 따로 실행할 때와 같은 조건(난수 시드 초기 상태 등)이 되어 언제 돌려도 같은 결과가 나옵니다.
각 단계가 끝나면 result/changes/{단계}.csv 에 변경 사항 리포트가 남고, 전체는 result/changes/all_steps.csv 에 모입니다.
"""
import argparse
import subprocess
import sys
import time

# (번호, 모듈, 설명) — README 의 '실행 흐름'과 같은 순서
STEPS = [
    ("01", "src.ingest.csv_profile", "원본 CSV 점검"),
    ("02", "src.diagnosis.cell_noise", "위치 정밀도 진단"),
    ("03", "src.trips.define_trips", "트립 정의"),
    ("04", "src.clean.clean_trajectories", "정제 1단계"),
    ("05", "src.clean.refine_trips", "정제 2단계"),
    ("06", "src.clean.flag_midstay", "경유 의심 표시"),
    ("07", "src.routes.estimate_api_calls", "API 호출 견적"),     # 표본과 같은 정제 후 트립으로 견적
    ("08", "src.sample.draw_sample", "층화 표본"),
    ("09", "src.viz.sample_quality", "표본 품질 지표"),
    ("10", "src.routes.fetch_directions", "Google API 호출(캐시)"),
    ("11", "src.routes.parse_directions", "API 응답 파싱"),
    ("12", "src.metrics.trip_metrics", "소요시간 지표"),
    ("13", "src.stats.hypothesis_a", "가설 A 검정"),
    ("14", "src.stats.priority", "개선 우선순위"),
    ("15", "src.stats.route_overlap", "경로 겹침 계산"),
    ("16", "src.stats.hypothesis_b", "가설 B 검정"),
    ("17", "src.viz.report_figures", "보고서 그림"),
]
REVIEW = [
    ("R1", "src.viz.build_sample_map", "표본 확인 지도"),
    ("R2", "src.viz.build_final_sheets", "최종 검토 시트"),
    ("R3", "src.viz.build_refined_sheets", "전·후 비교 시트"),
    ("R4", "src.viz.build_rule_sheets", "규칙 검토 시트"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="01", help="이 번호부터 실행")
    ap.add_argument("--only", nargs="*", help="지정한 번호만 실행")
    ap.add_argument("--review", action="store_true", help="검토 도구까지 실행")
    args = ap.parse_args()
    steps = STEPS + (REVIEW if args.review else [])
    if args.only:
        steps = [step for step in steps if step[0] in args.only]
    else:
        steps = [step for step in steps if step[0] >= args.start or step[0].startswith("R")]
    t_start = time.perf_counter()
    for no, mod, desc in steps:
        print(f"\n######## [{no}] {desc}  (python -m {mod})", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-u", "-m", mod])   # -u: 진행 메시지를 바로바로 출력
        elapsed_s = time.perf_counter() - t0
        print(f"######## [{no}] 종료 코드 {proc.returncode}, {elapsed_s:.0f}초", flush=True)
        if proc.returncode != 0:
            sys.exit(f"[{no}] {mod} 실패 → 중단")
    total_min = (time.perf_counter() - t_start) / 60
    print(f"\n전체 완료: {total_min:.1f}분")


if __name__ == "__main__":
    main()
