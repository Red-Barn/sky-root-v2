"""
[R4 검토 도구] 특정 정제 규칙(배회 잘라냄, 우회율 제외)에 걸린 트립을 그린 시트.
 날짜별 궤적 CSV 는 크므로 한 번만 읽도록 캐시(lru_cache)를 씁니다.

정제 규칙 검토용 시트: 특정 규칙에 걸린 트립을 정제 1단계 전체 궤적 위에 표시.
 A) 새 배회 규칙으로 출발을 잘라낸 트립 25건 (연회색 = 잘린 부분)
 B) 우회율 2.5배 이상으로 제외된 트립 25건 (전체 궤적만)
출력: result/viz/rule_sheets/*.png
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.storage import read_table
from src.report import StepReport
from src.geo import haversine_m
from src.viz.build_final_sheets import draw, emd_polys, PT_KEPT, PT_HEAD, PT_TAIL

OUT = Path("result/viz/rule_sheets")
REF = Path("data/csv/trips/trip_refined.csv")
SUM = Path("data/csv/trips/trip_summary.csv")


@lru_cache(maxsize=None)
def clean_day(date):
    """하루치 정제 1단계 궤적 CSV (한 번 읽으면 메모리에 보관)."""
    return read_table(f"data/csv/clean/{date}.csv")


def pts_for(date, trip_no, dep=None, arr=None):
    """트립 하나의 점 목록 [위도, 경도, 출발 후 분, 상태코드, 표시(0 유지/2 출발 전/3 도착 후)]."""
    day_pts = clean_day(date)
    trip_pts = day_pts[day_pts.TRIP_NO == trip_no].sort_values("time")
    pts = []
    for lat, lon, ts, kd_code in zip(trip_pts.lat, trip_pts.lon, trip_pts.time, trip_pts.kd):
        if dep is None:                                   # 출발·도착 정보 없음 → 시각 0, 모두 '남은 점'
            pts.append([lat, lon, 0, kd_code, PT_KEPT])
            continue
        minutes = (ts - dep).total_seconds() // 60
        if ts < dep:
            state = PT_HEAD
        elif ts > arr:
            state = PT_TAIL
        else:
            state = PT_KEPT
        pts.append([lat, lon, minutes, kd_code, state])
    return pts


def sheet(name, items, polys):
    """(점 목록, 제목 정보) 최대 25건을 5×5 시트 한 장으로 저장."""
    fig, axes = plt.subplots(5, 5, figsize=(16, 16), dpi=80)
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, (pts, meta)) in enumerate(zip(axes.flat, items), 1):
        ax.axis("on")
        draw(ax, {"pts": pts, "meta": meta}, polys, i)
    fig.suptitle(name, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def main():
    polys = emd_polys()
    refined = read_table(REF)
    loiter = refined[refined.stay_trimmed_min > 0].sample(25, random_state=5)
    items = []
    for row in loiter.itertuples():
        pts = pts_for(row.date, row.TRIP_NO, row.dep_t, row.arr_t)
        meta = {
            "소요(분)": round(row.duration_min),
            "잘라낸 출발 전 체류·배회(분)": round(row.stay_trimmed_min),
            "잘라낸 공항 내 기록(분)": round(row.tail_cut_min),
            "V자 제거 점": 0,
            "최대 공백(분)": 0,
            "직선 km": row.straight_km,
        }
        items.append((pts, meta))
    sheet("A_loiter_trimmed", items, polys)

    summary = read_table(SUM)
    summary = summary[summary.valid_clean]
    gone = summary.merge(refined[["date", "TRIP_NO"]], how="left", indicator=True)
    gone = gone[gone._merge == "left_only"].sample(80, random_state=5)     # 2단계에서 빠진 트립
    items = []
    for row in gone.itertuples():
        pts = pts_for(row.date, row.TRIP_NO)
        arr = np.array(pts)
        path = haversine_m(arr[:-1, 0], arr[:-1, 1], arr[1:, 0], arr[1:, 1]).sum() / 1000
        straight = haversine_m(arr[0, 0], arr[0, 1], arr[-1, 0], arr[-1, 1]) / 1000
        if path / max(straight, .5) < 2.5:                # 우회율 2.5배 미만은 건너뜀
            continue
        meta = {
            "소요(분)": round(row.duration_min),
            "잘라낸 출발 전 체류·배회(분)": 0,
            "잘라낸 공항 내 기록(분)": 0,
            "V자 제거 점": 0,
            "최대 공백(분)": 0,
            "직선 km": straight,
        }
        items.append((pts, meta))
        if len(items) == 25:
            break
    sheet("B_excluded_high_detour_raw", items, polys)


def run():
    """main() 을 실행하고 만든 파일 수를 정량 리포트로 남김."""
    rep = StepReport("R4_build_rule_sheets", "정제 규칙 검토 시트")
    out = OUT if OUT.suffix == "" else OUT.parent
    before = {}                                   # 실행 전 파일별 수정 시각
    if out.exists():
        before = {fp.name: fp.stat().st_mtime for fp in out.glob("*")}
    main()
    files = sorted(fp for fp in out.glob("*") if fp.is_file())
    new = [fp for fp in files if before.get(fp.name) != fp.stat().st_mtime]
    rep.change("폴더 파일 수 (실행 전 → 후)", len(before), len(files), "개")
    rep.value("이번 실행에서 새로 쓴 파일", len(new), "개")
    for fp in new:
        rep.output(fp)
    rep.finish()


if __name__ == "__main__":
    run()
