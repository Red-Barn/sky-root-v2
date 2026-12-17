"""블라인드 재판정에서 AI와 다르게 판정한 트립이 sky-root-v2 정제 2단계에서 어떻게 처리됐는지 확인.
sky-root-v2 폴더에서 실행: python <이 파일> <출력 폴더>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

sys.path.insert(0, ".")
from src.storage import read_table
from src.geo import haversine_m
from src.clean import refine_trips as rt
from src.viz.build_final_sheets import emd_polys

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"

CASES = pd.read_csv("docs/ai_review/review_result.csv", encoding="utf-8-sig", dtype=str)
CASES = CASES[CASES["일치"] == "False"].copy()
CASES[["date", "TRIP_NO"]] = CASES.key.str.split("|", expand=True)

summary = read_table(rt.TRIPS)
refined_trips = read_table(rt.OUT_TRIPS)
kept_keys = set(zip(refined_trips.date, refined_trips.TRIP_NO))


def spikes(lat, lon, min_out_m=300):
    """한 점이 앞뒤 점보다 멀리 튀었다 돌아온 곳: 앞뒤 점 사이 거리에 비해 튄 거리가 큰 점 (V자 규칙보다 작은 것까지)."""
    found = []
    for i in range(1, len(lat) - 1):
        d_ab = haversine_m(lat[i - 1], lon[i - 1], lat[i], lon[i])
        d_bc = haversine_m(lat[i], lon[i], lat[i + 1], lon[i + 1])
        d_ac = haversine_m(lat[i - 1], lon[i - 1], lat[i + 1], lon[i + 1])
        out = min(d_ab, d_bc)
        if out > min_out_m and (d_ab + d_bc) > 2.5 * max(d_ac, 1):
            found.append((i, round(out), round(d_ac)))
    return found


rows = []
polys = emd_polys()
for case in CASES.itertuples():
    clean = read_table(rt.CLEAN_DIR / f"{case.date}.csv")
    pts = clean[clean.TRIP_NO == case.TRIP_NO].sort_values("time")
    in_base = bool(summary[(summary.date == case.date) & (summary.TRIP_NO == case.TRIP_NO)].valid_clean.any())
    lat, lon = pts.lat.to_numpy(), pts.lon.to_numpy()
    keep = np.ones(len(pts), bool)
    n_vee = rt.remove_vee(lat, lon, keep) if len(pts) else 0
    status = "정제 2단계 통과" if (case.date, case.TRIP_NO) in kept_keys else "정제 2단계에서 제외"
    if not in_base:
        status = "정제 1단계에서 제외(점 10개 미만 등)"
    manual = rt.MANUAL_EXCLUDE.get((case.date, case.TRIP_NO))

    ref = pd.DataFrame()
    sp = []
    if status == "정제 2단계 통과":
        ref = read_table(rt.OUT_DIR / f"{case.date}.csv")
        ref = ref[ref.TRIP_NO == case.TRIP_NO].sort_values("time")
        sp = spikes(ref.lat.to_numpy(), ref.lon.to_numpy())
    rows.append({"id": case.id, "AI": case.verdict, "나": case._10 if hasattr(case, "_10") else "", "key": case.key,
                 "v2 처리": status + (f" (수동 제외: {manual})" if manual else ""),
                 "1단계 점": len(pts), "V자 규칙으로 지운 점": n_vee, "남은 점": len(ref),
                 "남은 작은 튐(300m+)": len(sp), "튐 상세(점번호,튄 거리m,앞뒤 거리m)": sp[:4]})

    # 그림: 회색 = 정제 1단계 경로, 파랑 = 정제 2단계 후, 빨간 X = V자 규칙으로 지운 점, 주황 원 = 남은 작은 튐
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=110)
    lat_all = np.r_[lat, [v[0] for v in rt.TERMINALS.values()]]
    lon_all = np.r_[lon, [v[1] for v in rt.TERMINALS.values()]]
    pad = 0.02
    ax.set_xlim(lon_all.min() - pad, lon_all.max() + pad)
    ax.set_ylim(lat_all.min() - pad, lat_all.max() + pad)
    ax.set_aspect(1 / np.cos(np.radians(lat_all.mean())))
    ax.set_facecolor("#dbeafe")
    ax.add_collection(PolyCollection(polys, facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.3))
    ax.plot(lon, lat, color="#9ca3af", lw=1, zorder=2)
    ax.scatter(lon[~keep], lat[~keep], marker="x", s=45, c="#dc2626", zorder=5)
    if len(ref):
        ax.plot(ref.lon, ref.lat, color="#1d4ed8", lw=1.4, zorder=3)
        ax.scatter(ref.lon, ref.lat, s=6, c="#1d4ed8", zorder=4)
        for i, _, _ in sp:
            ax.scatter(ref.lon.iloc[i], ref.lat.iloc[i], s=110, facecolors="none", edgecolors="#ea580c", lw=2, zorder=6)
    for tl, tn in rt.TERMINALS.values():
        ax.scatter(tn, tl, marker="s", s=25, c="#7c3aed", zorder=6)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{case.id}  {case.key}\n{status}  V자 제거 {n_vee}점 · 남은 튐 {len(sp)}", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / f"{case.id}.png"); plt.close(fig)

res = pd.DataFrame(rows)
res.to_csv(OUT / "check8.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(res.drop(columns=["나"]).to_string(index=False))
