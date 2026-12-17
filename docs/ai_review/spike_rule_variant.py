"""정제 2단계에 '작은 튐' 규칙을 더한 버전을 별도 폴더에 실행 (기존 결과·리포트는 건드리지 않음).
sky-root-v2 폴더에서: python run_variant.py <출력 폴더>
작은 튐 = 점 하나가 앞뒤 점에서 500m 넘게 벗어났다 돌아오고, 앞→튄 점→뒤 경로가 앞→뒤 직선의 3배 이상이며 1km 이상 돌아감"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.geo import haversine_m
from src.clean import refine_trips as rt

OUT = Path(sys.argv[1])
(OUT / "refined").mkdir(parents=True, exist_ok=True)
RATIO, DETOUR_M, OUT_M = 3, 1000, 500
removed = {"points": 0, "trips": 0}


def remove_spikes(lat, lon, keep):
    """남은 점에서 1점짜리 작은 튐을 지움 (지울 것이 없을 때까지, 최대 3회)."""
    n_removed = 0
    for _ in range(3):
        idx = np.where(keep)[0]
        if len(idx) < 3:
            break
        la, lo = lat[idx], lon[idx]
        d_ab = haversine_m(la[:-2], lo[:-2], la[1:-1], lo[1:-1])
        d_bc = haversine_m(la[1:-1], lo[1:-1], la[2:], lo[2:])
        d_ac = haversine_m(la[:-2], lo[:-2], la[2:], lo[2:])
        hit = np.where(((d_ab + d_bc) >= RATIO * np.maximum(d_ac, 1)) & (d_ab + d_bc - d_ac >= DETOUR_M)
                       & (np.minimum(d_ab, d_bc) >= OUT_M))[0]
        hit = [h for k, h in enumerate(hit) if k == 0 or h > hit[k - 1] + 1]   # 붙어 있는 두 점은 앞 것만
        if not hit:
            break
        keep[idx[np.array(hit) + 1]] = False
        n_removed += len(hit)
    return n_removed


orig_vee = rt.remove_vee


def remove_vee_plus(lat, lon, keep):
    n = orig_vee(lat, lon, keep)
    k = remove_spikes(lat, lon, keep)
    removed["points"] += k
    removed["trips"] += int(k > 0)
    return n


class NoReport:                       # 단계 리포트(result/changes)를 쓰지 않음
    def __init__(self, *a, **k): pass
    def change(self, *a, **k): pass
    def value(self, *a, **k): pass
    def output(self, *a, **k): pass
    def finish(self): pass


rt.remove_vee = remove_vee_plus
rt.StepReport = NoReport
rt.OUT_DIR = OUT / "refined"
rt.OUT_TRIPS = OUT / "trip_refined.csv"
rt.SGG_NAMES = OUT / "sgg_names.csv"
rt.SUMMARY = OUT / "refine_summary.csv"
rt.main()
print("작은 튐 제거:", removed)
