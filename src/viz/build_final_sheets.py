"""
[R2 검토 도구] 정제 2단계 최종 육안 검토 시트. check_trips.json(R1 build_sample_map 이 생성)을 사용합니다.

유형별 최대 50건을 25건씩 한 장(5×5)에 그립니다 (sample_check_map.html 과 같은 트립).
연회색 점선 = 잘라낸 출발 전 체류·공항 내 기록, 빨강 X = V자 제거점, 주황 점선 = 1분 150km/h 초과,
초록 원 = 새 출발, 검정 = 도착(터미널 2km 첫 진입), 보라 = 터미널, 보라 점선 원 = 2km 반경.
제목: 번호 | 소요 | 잘린 체류 | 잘린 공항내 | V자 제거 | 최대 공백 | 평균속도
출력: result/viz/final_sheets/*.png, index.csv
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from src.storage import write_table
from src.report import StepReport
from src.geo import haversine_m
from src.clean.refine_trips import TERMINALS, ARRIVE_RADIUS_M

CHECK = Path("data/csv/sample/check_trips.json")
EMD = Path("data/open/emd_WGS84.json")
KD_C = {1: "#4b5563", 2: "#15803d", 3: "#1d4ed8"}     # 점 색: 1 정지(회색) / 2 보행(초록) / 3 차량(파랑)
OUT = Path("result/viz/final_sheets")
CODE = {                                              # 유형 이름 → 파일 이름 앞부분
    "무작위": "f1_random",
    "V자 이탈 제거됨": "f2_vee",
    "출발 전 체류·배회 잘라냄": "f3_stay",
    "공항 내 기록 30분+ 잘라냄": "f4_tail",
    "5분 이상 기록 공백": "f5_gap",
    "5분 평균 150km/h 초과": "f6_fast",
    "공백 10~29분": "f7_gap10",
    "우회율 2.5배 이상(보존됨)": "f8_detour_kept",
    "경유 의심(20분+ 체류, 정류장·역·터미널 아님)": "f9_detour_stop",
    "정류장 근처 20분+ 체류": "f10_stop_wait",
}
PT_KEPT, PT_VEE, PT_HEAD, PT_TAIL = 0, 1, 2, 3   # 점 상태: 남은 점 / V자로 제거 / 출발 전 잘라냄 / 도착 후 잘라냄
FAST_KMH = 150                                    # 이보다 빠른 1분 구간은 주황 점선
PER_SHEET = 25                                    # 한 장에 5×5 칸


def emd_polys():
    """읍면동 경계 다각형 목록 (배경 지도용, 좌표 순서 = 경도·위도)."""
    geojson = json.loads(EMD.read_text(encoding="utf-8"))
    polys = []
    for feat in geojson["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        if geom["type"] == "Polygon":
            rings = [geom["coordinates"]]
        else:                                     # MultiPolygon
            rings = geom["coordinates"]
        for poly in rings:
            polys.append(np.array(poly[0])[:, :2])   # 바깥 테두리만
    return polys


def setup_map(ax, lat, lon, polys):
    """트립 점과 두 터미널을 모두 담는 정사각형 범위로 축을 맞추고 읍면동 배경을 깐다. 경도 축척을 돌려줌."""
    lat_min, lat_max = lat.min(), lat.max()
    lon_min, lon_max = lon.min(), lon.max()
    for term_lat, term_lon in TERMINALS.values():
        lat_min = min(lat_min, term_lat)
        lat_max = max(lat_max, term_lat)
        lon_min = min(lon_min, term_lon)
        lon_max = max(lon_max, term_lon)
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    lon_scale = np.cos(np.radians(center_lat))           # 경도 1도의 길이 = 위도 1도 × cos(위도)
    span = max(lat_max - lat_min, (lon_max - lon_min) * lon_scale) * 0.55 + 0.01   # 반폭(위도 단위) + 여백
    ax.set_xlim(center_lon - span / lon_scale, center_lon + span / lon_scale)
    ax.set_ylim(center_lat - span, center_lat + span)
    ax.set_aspect(1 / lon_scale)
    ax.set_facecolor("#dbeafe")                           # 바다
    ax.add_collection(PolyCollection(polys, facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.3))
    return lon_scale


def draw(ax, trip, polys, idx):
    """트립 하나를 칸 하나에 그림. trip["pts"] = [위도, 경도, 출발 후 분, 상태코드, 표시(0 유지/1 V자 제거/2 출발 전/3 도착 후)]."""
    pts = np.array(trip["pts"], float)
    lat, lon, state = pts[:, 0], pts[:, 1], pts[:, 4]
    kept = pts[state == PT_KEPT]

    lon_scale = setup_map(ax, lat, lon, polys)

    # 터미널과 도착 판정 반경 원
    theta = np.linspace(0, 2 * np.pi, 60)
    radius_deg = ARRIVE_RADIUS_M / 111000                # m → 위도 도 (1도 ≈ 111km)
    for term_lat, term_lon in TERMINALS.values():
        circle_lon = term_lon + radius_deg / lon_scale * np.cos(theta)
        circle_lat = term_lat + radius_deg * np.sin(theta)
        ax.plot(circle_lon, circle_lat, color="#7c3aed", lw=0.6, ls=":")
        ax.scatter([term_lon], [term_lat], s=18, marker="s", c="#7c3aed", zorder=5)

    # 잘라낸 출발 전·도착 후 구간 (남은 경로 끝과 이어서 그림)
    for cut_state in (PT_HEAD, PT_TAIL):
        seg = pts[state == cut_state]
        if not len(seg):
            continue
        if cut_state == PT_HEAD:
            link = np.vstack([seg, kept[:1]])
        else:
            link = np.vstack([kept[-1:], seg])
        ax.plot(link[:, 1], link[:, 0], color="#475569", lw=1.8, ls="--", zorder=2)
        ax.scatter(seg[:, 1], seg[:, 0], s=9, c="#475569", zorder=2, linewidths=0)

    # 남은 경로 + 150km/h 초과 구간
    ax.plot(kept[:, 1], kept[:, 0], color="#0f172a", lw=1.6, zorder=3)
    for i in range(1, len(kept)):
        prev_pt, cur_pt = kept[i - 1], kept[i]
        dt = max(cur_pt[2] - prev_pt[2], 1)   # R4 시트는 시각 정보 없이 0분으로 넘겨서 0으로 나누기 방지
        kmh = haversine_m(prev_pt[0], prev_pt[1], cur_pt[0], cur_pt[1]) / (dt * 60) * 3.6
        if kmh > FAST_KMH:
            ax.plot(kept[i-1:i+1, 1], kept[i-1:i+1, 0], color="#ea580c", lw=2.4, ls="--", zorder=3)
    kd_colors = [KD_C.get(int(kd_code), "k") for kd_code in kept[:, 3]]
    ax.scatter(kept[:, 1], kept[:, 0], s=14, c=kd_colors, zorder=4, linewidths=0)

    rem = pts[state == PT_VEE]
    if len(rem):
        ax.scatter(rem[:, 1], rem[:, 0], s=50, marker="x", linewidths=2, c="#dc2626", zorder=5)
    ax.scatter([kept[0, 1]], [kept[0, 0]], s=80, facecolors="white", edgecolors="#15803d", linewidths=2.5, zorder=6)
    ax.scatter([kept[-1, 1]], [kept[-1, 0]], s=55, c="black", zorder=6)
    meta = trip["meta"]
    avg = meta["직선 km"] / max(meta["소요(분)"], 1) * 60
    title = (f"#{idx} {meta['소요(분)']}m "
             f"st-{meta['잘라낸 출발 전 체류·배회(분)']} "
             f"tl-{meta['잘라낸 공항 내 기록(분)']} "
             f"V{meta['V자 제거 점']} "
             f"gap{meta['최대 공백(분)']} "
             f"avg{avg:.0f}")
    ax.set_title(title, fontsize=7.5, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    check = json.loads(CHECK.read_text(encoding="utf-8"))
    polys = emd_polys()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cat, info in check["cats"].items():
        code = CODE[cat]
        ids = info["ids"]
        for sheet_no, start in enumerate(range(0, len(ids), PER_SHEET), 1):
            fig, axes = plt.subplots(5, 5, figsize=(16, 16), dpi=80)
            for ax in axes.flat:
                ax.axis("off")                                # 빈 칸은 테두리 없이
            for j, trip_key in enumerate(ids[start:start + PER_SHEET]):
                trip_no_in_cat = start + j + 1
                ax = axes.flat[j]
                ax.axis("on")
                draw(ax, check["trips"][trip_key], polys, trip_no_in_cat)
                rows.append({"category": cat, "code": code, "no": trip_no_in_cat, "key": trip_key})
            last = min(start + PER_SHEET, len(ids))
            fig.suptitle(f"{code}  ({start+1}-{last} / {len(ids)}, in sample {info['total']})", fontsize=13)
            fig.tight_layout(rect=(0, 0, 1, 0.98))
            fig.savefig(OUT / f"{code}_{sheet_no}.png")
            plt.close(fig)
            print(code, sheet_no, flush=True)
    write_table(pd.DataFrame(rows), OUT / "index.csv")


def run():
    """main() 을 실행하고 만든 파일 수를 정량 리포트로 남김."""
    rep = StepReport("R2_build_final_sheets", "정제 2단계 최종 검토 시트")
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
