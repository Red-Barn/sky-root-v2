"""
[R3 검토 도구] 정제 전(회색)·후(색) 비교 시트.

정제 2단계 검증 시트: 연한 회색 = 1단계 궤적 전체, 진한 색 = 2단계 후 남은 궤적,
초록 원 = 새 출발, 검정 = 새 도착(터미널 1km 첫 진입), 보라 사각 = 터미널.
제목: 번호 | 새 소요(분) | 잘린 출발 체류(분) | 잘린 공항 내 기록(분) | 평균속도 | 판정용 칸

대상: 정제 후 트립 무작위 100건 (A_random100)
출력: result/viz/refined_sheets/*.png, index.csv
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.storage import read_table, write_table
from src.report import StepReport
from src.viz.build_final_sheets import emd_polys, setup_map, KD_C
from src.clean.refine_trips import TERMINALS

REF = Path("data/csv/trips/trip_refined.csv")
CLEAN_DIR = Path("data/csv/clean")
REF_DIR = Path("data/csv/refined")
OUT = Path("result/viz/refined_sheets")


def load_pts(keys):
    """'날짜|TRIP_NO' 키 목록 → (1단계 궤적, 2단계 궤적) 사전. 2단계에서 빠진 트립은 두 번째 사전에 없음."""
    keys = pd.DataFrame([key.split("|") for key in keys], columns=["date", "TRIP_NO"])
    full, ref = {}, {}
    for date, day_keys in keys.groupby("date"):
        ids = set(day_keys.TRIP_NO)
        clean_day = read_table(CLEAN_DIR / f"{date}.csv")
        clean_day = clean_day[clean_day.TRIP_NO.isin(ids)]
        ref_day = read_table(REF_DIR / f"{date}.csv")
        ref_day = ref_day[ref_day.TRIP_NO.isin(ids)]
        for trip_no, trip_pts in clean_day.groupby("TRIP_NO"):
            full[f"{date}|{trip_no}"] = trip_pts.sort_values("time")
        for trip_no, trip_pts in ref_day.groupby("TRIP_NO"):
            ref[f"{date}|{trip_no}"] = trip_pts.sort_values("time")
    return full, ref


def draw(ax, before, after, meta, idx, polys):
    """칸 하나: 1단계 궤적(연회색) 위에 2단계 궤적(색). after 가 None 이면 2단계에서 제외된 트립."""
    pts = before if after is None else pd.concat([before, after])
    setup_map(ax, pts.lat, pts.lon, polys)
    ax.plot(before.lon, before.lat, color="#cbd5e1", lw=1.6, zorder=2)
    ax.scatter(before.lon, before.lat, s=5, c="#cbd5e1", zorder=2, linewidths=0)
    for term_lat, term_lon in TERMINALS.values():
        ax.scatter([term_lon], [term_lat], s=22, marker="s", c="#7c3aed", zorder=5)
    if after is None:
        ax.set_title(f"#{idx}  EXCLUDED: {meta}", fontsize=7.5, pad=2, color="#b91c1c")
    else:
        ax.plot(after.lon, after.lat, color="#334155", lw=0.9, zorder=3)
        kd_colors = [KD_C.get(int(kd_code), "k") for kd_code in after.kd]
        ax.scatter(after.lon, after.lat, s=6, c=kd_colors, zorder=4, linewidths=0)
        ax.scatter([after.lon.iloc[0]], [after.lat.iloc[0]], s=45, facecolors="white", edgecolors="#16a34a", linewidths=1.8, zorder=6)
        ax.scatter([after.lon.iloc[-1]], [after.lat.iloc[-1]], s=30, c="black", zorder=6)
        row = meta
        avg_kmh = row.straight_km / (row.duration_min / 60)
        title = (f"#{idx}  {row.duration_min:.0f}m  "
                 f"stay-{row.stay_trimmed_min:.0f}  "
                 f"tail-{row.tail_cut_min:.0f}  "
                 f"avg{avg_kmh:.0f}")
        ax.set_title(title, fontsize=7.5, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])


def sheets(name, keys, refined, polys, rows):
    """키 목록을 25건씩 5×5 시트로 저장하고, 시트 목록 행을 rows 에 추가."""
    full, ref = load_pts(keys)
    for sheet_no, start in enumerate(range(0, len(keys), 25), 1):
        chunk = keys[start:start + 25]
        fig, axes = plt.subplots(5, 5, figsize=(16, 16), dpi=80)
        for ax in axes.flat:
            ax.axis("off")
        for j, trip_key in enumerate(chunk):
            ax = axes.flat[j]
            ax.axis("on")
            idx = start + j + 1
            meta = refined.get(trip_key)
            if meta is None:                              # 2단계에서 제외된 트립
                meta_or_reason = "terminal/conditions"
            else:
                meta_or_reason = meta
            draw(ax, full[trip_key], ref.get(trip_key), meta_or_reason, idx, polys)
            rows.append({"set": name, "no": idx, "key": trip_key, "excluded": meta is None})
        fig.suptitle(f"{name}  ({start+1}-{start+len(chunk)} / {len(keys)})   gray = before, color = after refine",
                     fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(OUT / f"{name}_{sheet_no}.png")
        plt.close(fig)
        print(name, sheet_no, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = read_table(REF)
    res["key"] = res.date + "|" + res.TRIP_NO
    refined = {trip_key: row for trip_key, row in zip(res.key, res.itertuples(index=False))}
    polys = emd_polys()
    rows = []
    prev_idx = OUT / "index.csv"
    if prev_idx.exists():   # 같은 트립으로 전·후 비교하기 위해 이전 무작위 100건 재사용(없어진 트립은 새로 보충)
        old = read_table(prev_idx)
        random_keys = list(old[old.set == "A_random100"].key)
    else:
        random_keys = list(res.key.sample(100, random_state=11))
    sheets("A_random100", random_keys, refined, polys, rows)
    write_table(pd.DataFrame(rows), OUT / "index.csv")


def run():
    """main() 을 실행하고 만든 파일 수를 정량 리포트로 남김."""
    rep = StepReport("R3_build_refined_sheets", "정제 2단계 전·후 비교 시트")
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
