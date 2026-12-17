"""
[R1 검토 도구] 육안 검토용 지도. 분석 결과(가설 검정)에는 영향을 주지 않습니다.
 실행 순서: sample_quality(09) 다음. 이 스크립트가 data/csv/sample/check_trips.json 도 새로 씁니다
 (R2 build_final_sheets 가 이 JSON 을 사용).

표본 트립 정제 확인용 지도 (정제 2단계 기준, HTML 한 파일).

- 의심 유형별로 최대 50건씩 트립을 골라 정제 전·후를 함께 보여 준다
  무작위 / V자 이탈 제거됨 / 출발 전 체류 잘라냄 / 공항 내 기록 30분 이상 잘라냄 /
  5분 이상 기록 공백 / 5분 평균 150km/h 초과 / 우회율 2.5배 이상
- 점 색: 정지(회색) / 보행(초록) / 차량·기차(파랑)
  빨강 X = V자 이탈로 제거된 점, 연회색 점선 = 잘라낸 출발 전 체류·공항 내 기록
- 1분 속도 150km/h 초과 구간은 주황 점선 (위치 갱신이 띄엄띄엄이라 대부분 정상)
- 터미널 T1·T2와 도착 판정 반경(2km) 원 표시
- 배경: 파일로 열면 읍면동 경계만(인터넷 불필요), 로컬 서버로 열면 OpenStreetMap + 경계선
  로컬 서버: python -m http.server 8000 -d result/viz  → 브라우저에서 http://localhost:8000/sample_check_map.html

출력: result/viz/sample_check_map.html (로컬 확인용)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.storage import read_table
from src.report import StepReport
from src.clean.refine_trips import TERMINALS, ARRIVE_RADIUS_M

QUALITY_CSV = Path("data/csv/sample/sample_quality.csv")
CLEAN_DIR = Path("data/csv/clean")
REF_DIR = Path("data/csv/refined")
VENDOR = Path("src/viz/vendor")
OUT = Path("result/viz/sample_check_map.html")
EMD = Path("data/open/emd_WGS84.json")
CHECK_JSON = Path("data/csv/sample/check_trips.json")
PER_CAT = 50
SEED = 7
SIDO = {"11": "서울", "28": "인천", "41": "경기"}


def pick(quality: pd.DataFrame) -> dict:
    """의심 유형별로 해당 트립 수와, 그중 최대 PER_CAT 건의 무작위 표본 키를 고른다."""
    cats = {
        "무작위": np.ones(len(quality), bool),
        "V자 이탈 제거됨": quality.n_vee_removed > 0,
        "출발 전 체류·배회 잘라냄": quality.stay_trimmed_min > 0,
        "공항 내 기록 30분+ 잘라냄": quality.tail_cut_min >= 30,
        "5분 이상 기록 공백": quality.max_gap_min >= 5,
        "5분 평균 150km/h 초과": quality.max_kmh_5min > 150,
        "공백 10~29분": quality.max_gap_min >= 10,
        "우회율 2.5배 이상(보존됨)": quality.detour >= 2.5,
        "경유 의심(20분+ 체류, 정류장·역·터미널 아님)": quality.flag_detour_stop,
        "정류장 근처 20분+ 체류": quality.flag_midstay20 & (quality.midstay_kind == "bus_stop"),
    }
    out = {}
    for name, mask in cats.items():
        sub = quality[np.asarray(mask)]
        n_pick = min(PER_CAT, len(sub))
        picked = sub.sample(n_pick, random_state=SEED)
        out[name] = {"total": int(np.sum(mask)), "ids": list(picked.key)}
    return out


# 점 상태 코드 (HTML 에서 색·모양을 정하는 데 사용)
PT_KEPT, PT_VEE, PT_HEAD, PT_TAIL = 0, 1, 2, 3   # 남은 점 / V자로 제거 / 출발 전 잘라냄 / 도착 후 잘라냄

MIDSTAY_LABEL = {"bus_stop": "정류장 근처", "rail_station": "역 근처", "other": "기타(경유 의심)",
                 "terminal_near": "터미널 근처", "moving_slow": "정체"}
SIDO_COLOR_NO = {"11": 0, "28": 1, "41": 2}       # 출발지 점 색 번호 (그 외 3)


def point_state(ts, row, kept) -> int:
    """정제 1단계 점 하나가 정제 2단계에서 어떻게 됐는지."""
    if ts < row.dep_t:
        return PT_HEAD
    if ts > row.arr_t:
        return PT_TAIL
    if (row.TRIP_NO, ts) in kept:
        return PT_KEPT
    return PT_VEE


def trip_meta(row) -> dict:
    """지도 오른쪽 정보 상자에 보여 줄 트립 지표."""
    return {
        "소요(분)": round(row.duration_min),
        "점 수": int(row.n_points),
        "잘라낸 출발 전 체류·배회(분)": round(row.stay_trimmed_min),
        "잘라낸 공항 내 기록(분)": round(row.tail_cut_min),
        "V자 제거 점": int(row.n_vee_removed),
        "경로 km": round(row.path_km, 1),
        "직선 km": round(row.straight_km, 1),
        "우회율": round(row.detour, 2),
        "최대 1분 속도": round(row.max_kmh),
        "최대 5분 평균 속도": round(row.max_kmh_5min),
        "최대 공백(분)": round(row.max_gap_min),
        "가장 긴 중간 체류(분)": round(row.midstay_min),
        "체류 위치": MIDSTAY_LABEL.get(row.midstay_kind, row.midstay_kind),
        "도착 터미널": row.terminal,
    }


def main():
    quality = read_table(QUALITY_CSV)
    quality["key"] = quality.date + "|" + quality.TRIP_NO
    cats = pick(quality)
    chosen = {trip_key for cat in cats.values() for trip_key in cat["ids"]}
    sel = quality[quality.key.isin(chosen)]

    trips = {}
    for date, day_rows in sel.groupby("date"):
        ids = set(day_rows.TRIP_NO)
        clean_pts = read_table(CLEAN_DIR / f"{date}.csv")
        clean_pts = clean_pts[clean_pts.TRIP_NO.isin(ids)]
        ref_pts = read_table(REF_DIR / f"{date}.csv")
        ref_pts = ref_pts[ref_pts.TRIP_NO.isin(ids)]
        kept = set(zip(ref_pts.TRIP_NO, ref_pts.time))          # 정제 2단계에 남은 (트립, 시각)
        clean_by_trip = dict(tuple(clean_pts.groupby("TRIP_NO")))

        for row in day_rows.itertuples(index=False):
            trip_pts = clean_by_trip[row.TRIP_NO].sort_values("time")
            pts = []
            for lat, lon, ts, kd_code in zip(trip_pts.lat, trip_pts.lon, trip_pts.time, trip_pts.kd):
                minutes = int((ts - row.dep_t).total_seconds() // 60)   # 새 출발 기준 경과 분
                state = point_state(ts, row, kept)
                pts.append([round(lat, 5), round(lon, 5), minutes, int(kd_code), state])

            sido_name = SIDO.get(row.ori_sido, row.ori_sido)
            trips[f"{date}|{row.TRIP_NO}"] = {
                "pts": pts,
                "dong": f"{sido_name} {row.ori_emd_nm}",
                "dep": pd.Timestamp(row.dep_t).strftime("%Y-%m-%d(%a) %H:%M"),
                "meta": trip_meta(row),
            }
        print(date, "ok", flush=True)

    origins = []
    for lat, lon, sido_cd in zip(quality.ori_lat, quality.ori_lon, quality.ori_sido):
        origins.append([round(lat, 4), round(lon, 4), SIDO_COLOR_NO.get(sido_cd, 3)])

    check = {"cats": cats, "trips": trips}
    CHECK_JSON.write_text(json.dumps(check, ensure_ascii=False), encoding="utf-8")

    data = {"cats": cats, "trips": trips, "origins": origins, "terminals": TERMINALS,
            "radius": ARRIVE_RADIUS_M, "emd": simplified_emd(), "sampled_emd": []}
    leaflet_css = (VENDOR / "leaflet.css").read_text(encoding="utf-8")
    leaflet_js = (VENDOR / "leaflet.js").read_text(encoding="utf-8")
    html = TEMPLATE.replace("/*LEAFLET_CSS*/", leaflet_css)
    html = html.replace("/*LEAFLET_JS*/", leaflet_js)
    html = html.replace("/*DATA*/", json.dumps(data, ensure_ascii=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    size_mb = OUT.stat().st_size / 2**20
    print("saved", OUT, f"{size_mb:.1f}MB", "trips", len(trips))


def round5(num_text):
    """JSON 숫자를 소수 5자리로 줄임 (약 1m)."""
    return round(float(num_text), 5)


def simplified_emd(tol: float = 0.0004) -> dict:
    """읍면동 경계를 약 40m 허용오차로 단순화해 HTML 크기를 줄인다."""
    from shapely.geometry import shape, mapping
    geojson = json.loads(EMD.read_text(encoding="utf-8"))
    feats = []
    for feat in geojson["features"]:
        if not feat.get("geometry"):
            continue
        geom = shape(feat["geometry"]).simplify(tol, preserve_topology=True)
        geom_json = json.loads(json.dumps(mapping(geom)), parse_float=round5)
        props = feat["properties"]
        feats.append({"type": "Feature", "geometry": geom_json,
                      "properties": {"c": props["EMD_CD"], "n": props["EMD_KOR_NM"]}})
    return {"type": "FeatureCollection", "features": feats}


TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>표본 트립 정제 확인 (정제 2단계)</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>/*LEAFLET_CSS*/</style>
<style>
*{box-sizing:border-box} body{margin:0;font-family:-apple-system,"Malgun Gothic","Apple SD Gothic Neo",sans-serif;font-size:13px;color:#1f2328}
#wrap{display:flex;height:100vh} #side{width:340px;display:flex;flex-direction:column;border-right:1px solid #ddd;background:#fafafa}
#side h1{font-size:15px;margin:12px 12px 4px} #side .sub{color:#666;margin:0 12px 8px;font-size:12px}
#cats{display:flex;flex-wrap:wrap;gap:4px;padding:0 12px 8px} #cats button{border:1px solid #ccc;background:#fff;border-radius:12px;padding:3px 9px;cursor:pointer;font-size:12px}
#cats button.on{background:#1f2328;color:#fff;border-color:#1f2328}
#catinfo{padding:0 12px 6px;color:#555;font-size:12px}
#list{flex:1;overflow:auto;border-top:1px solid #e5e5e5}
.item{padding:7px 12px;border-bottom:1px solid #eee;cursor:pointer} .item:hover{background:#f0f4ff} .item.on{background:#e3ebff}
.item b{font-weight:600} .item span{color:#666;font-size:11.5px}
#map{flex:1} .leaflet-tile-pane{filter:grayscale(1) contrast(.9) brightness(1.05) opacity(.75)} #info{position:absolute;right:10px;top:10px;z-index:1000;background:#fff;border:1px solid #ccc;border-radius:6px;padding:10px 12px;width:270px;box-shadow:0 1px 4px rgba(0,0,0,.15)}
#info table{border-collapse:collapse;width:100%} #info td{padding:2px 0} #info td:last-child{text-align:right;font-variant-numeric:tabular-nums}
#info .warn{color:#c2410c;font-weight:600}
#legend{position:absolute;left:350px;bottom:20px;z-index:1000;background:#fff;border:1px solid #ccc;border-radius:6px;padding:8px 10px;font-size:12px;line-height:1.7}
.dot{display:inline-block;width:13px;height:13px;border-radius:50%;margin-right:5px;vertical-align:-1px}
#ctrl{padding:8px 12px;border-top:1px solid #e5e5e5;font-size:12px}
</style></head><body>
<div id="wrap">
 <div id="side">
  <h1>표본 트립 정제 확인 (정제 2단계)</h1>
  <div class="sub">유형을 고르고 트립을 클릭하세요. ← → 키로 이동</div>
  <div id="cats"></div><div id="catinfo"></div>
  <div id="list"></div>
  <div id="ctrl"><label><input type="checkbox" id="showRemoved" checked> 제거·잘라낸 부분 표시</label>
   &nbsp; <label><input type="checkbox" id="showOrigins"> 전체 표본 출발지</label></div>
 </div>
 <div id="map"></div>
</div>
<div id="info">트립을 선택하세요</div>
<div id="legend">
 <div><span class="dot" style="background:#4b5563"></span>정지(코드 1)</div>
 <div><span class="dot" style="background:#15803d"></span>보행(코드 2)</div>
 <div><span class="dot" style="background:#1d4ed8"></span>차량·기차(코드 3)</div>
 <div><span style="color:#dc2626;font-weight:700;margin-right:5px">✕</span>V자 이탈로 제거된 점</div>
 <div><span style="display:inline-block;width:18px;border-top:4px dashed #475569;margin-right:5px;vertical-align:3px"></span>잘라낸 출발 전 체류·공항 내 기록</div>
 <div><span style="display:inline-block;width:12px;height:12px;border:1.5px dashed #7c3aed;border-radius:50%;margin-right:5px;vertical-align:-2px"></span>도착 판정 반경(터미널 2km)</div>
 <div><span style="display:inline-block;width:18px;border-top:4px dashed #ea580c;margin-right:5px;vertical-align:3px"></span>1분 속도 150km/h 초과</div>
 <div><span class="dot" style="background:#fff;border:3px solid #16a34a"></span>출발 &nbsp;<span class="dot" style="background:#111"></span>도착</div>
</div>
<script>/*LEAFLET_JS*/</script>
<script>
const D = /*DATA*/;
const map = L.map('map', {preferCanvas:true}).setView([37.5, 126.8], 10);
// 배경: 읍면동 경계(data/open/emd_WGS84.json, 단순화). 외부 지도 서버·API 키 불필요
map.getContainer().style.background = '#dbeafe';   // 바다
const sampledDong = new Set(D.sampled_emd);
// http(s)로 열면(로컬 서버) 브라우저가 Referer를 보내므로 OpenStreetMap 타일 사용 가능 → 경계는 선만 표시
const viaServer = location.protocol.startsWith('http');
if (viaServer) L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom:19, attribution:'© OpenStreetMap contributors'}).addTo(map);
L.geoJSON(D.emd, {style: f => ({color: viaServer ? '#a8b3c2' : '#94a3b8', weight: viaServer ? .4 : .6,
    fillColor: sampledDong.has(f.properties.c) ? '#fef3c7' : '#f8fafc', fillOpacity: viaServer ? 0 : 1}),
  onEachFeature: (f, l) => l.bindTooltip(f.properties.n, {sticky:true})}).addTo(map);
for (const [k,[la,lo]] of Object.entries(D.terminals)) L.circle([la,lo], {radius:D.radius, color:'#7c3aed', weight:1, dashArray:'4 4', fill:false}).addTo(map);
for (const [k,[la,lo]] of Object.entries(D.terminals)) L.marker([la,lo], {icon:L.divIcon({className:'',html:`<div style="background:#7c3aed;color:#fff;font-weight:700;font-size:11px;padding:2px 5px;border-radius:4px;white-space:nowrap">${k}</div>`,iconSize:[28,18],iconAnchor:[14,9]})}).bindTooltip('터미널 '+k+' (근사 좌표)').addTo(map);
const tripLayer = L.layerGroup().addTo(map);
const MEGA_COLORS = ['#7c3aed','#0891b2','#ea580c','#666'];
const originLayer = L.layerGroup(D.origins.map(([a,b,m]) => L.circleMarker([a,b], {radius:2, stroke:false, fillOpacity:.5, fillColor:MEGA_COLORS[m]})));
const KD_COLOR = {1:'#4b5563', 2:'#15803d', 3:'#1d4ed8'};
const R = Math.PI/180;
function hav(a,b){const dLa=(b[0]-a[0])*R,dLo=(b[1]-a[1])*R;const h=Math.sin(dLa/2)**2+Math.cos(a[0]*R)*Math.cos(b[0]*R)*Math.sin(dLo/2)**2;return 12742000*Math.asin(Math.sqrt(h));}
let curCat = Object.keys(D.cats)[0], curIdx = -1;

function drawTrip(key){
  tripLayer.clearLayers();
  const T = D.trips[key]; if(!T) return;
  const show = document.getElementById('showRemoved').checked;
  const kept = T.pts.filter(p => p[4]===0);
  if (show) {
    const head = T.pts.filter(p => p[4]===2), tail = T.pts.filter(p => p[4]===3);
    if (head.length) L.polyline([...head, kept[0]].map(p=>[p[0],p[1]]), {color:'#475569', weight:4, dashArray:'6 6'}).bindTooltip('잘라낸 출발 전 체류·배회').addTo(tripLayer);
    if (tail.length) L.polyline([kept[kept.length-1], ...tail].map(p=>[p[0],p[1]]), {color:'#475569', weight:4, dashArray:'6 6'}).bindTooltip('잘라낸 공항 내 기록').addTo(tripLayer);
    [...head, ...tail].forEach(p => L.circleMarker([p[0],p[1]], {radius:4.5, stroke:false, fillColor:'#475569', fillOpacity:.9})
       .bindTooltip(`${p[2]>=0?'+':''}${p[2]}분 · ${p[4]===2?'잘라낸 출발 전 체류·배회':'잘라낸 공항 내 기록'}`).addTo(tripLayer));
  }
  L.polyline(kept.map(p=>[p[0],p[1]]), {color:'#0f172a', weight:4.5, opacity:.9}).addTo(tripLayer);
  for (let i=1;i<kept.length;i++){
    const dt = Math.max(kept[i][2]-kept[i-1][2], 1);
    const kmh = hav(kept[i-1], kept[i]) / (dt*60) * 3.6;
    if (kmh > 150) L.polyline([[kept[i-1][0],kept[i-1][1]],[kept[i][0],kept[i][1]]], {color:'#ea580c', weight:6, dashArray:'10 7'})
        .bindTooltip(`${Math.round(kmh)} km/h · ${(hav(kept[i-1],kept[i])/1000).toFixed(1)} km / ${dt}분`).addTo(tripLayer);
  }
  T.pts.forEach(p => {
    const tip = `+${p[2]}분 · 코드 ${p[3]}`;
    if (p[4]===1) { if (show) L.marker([p[0],p[1]], {icon:L.divIcon({className:'',html:'<div style="color:#dc2626;font-weight:700;font-size:24px;line-height:24px">✕</div>',iconSize:[24,24],iconAnchor:[12,12]})}).bindTooltip(tip+' · V자 이탈 제거').addTo(tripLayer); }
    else if (p[4]===0) L.circleMarker([p[0],p[1]], {radius:6.5, weight:1.5, color:'#fff', fillColor:KD_COLOR[p[3]]||'#000', fillOpacity:.95}).bindTooltip(tip).addTo(tripLayer);
  });
  const o = kept[0], d = kept[kept.length-1];
  L.circleMarker([o[0],o[1]], {radius:12, color:'#15803d', weight:4, fillColor:'#fff', fillOpacity:1}).bindTooltip('출발(재정의)').addTo(tripLayer);
  L.circleMarker([d[0],d[1]], {radius:10, color:'#000', weight:2, fillColor:'#111', fillOpacity:1}).bindTooltip('도착(터미널 2km 첫 진입)').addTo(tripLayer);
  map.fitBounds(L.latLngBounds((show ? T.pts : kept).map(p=>[p[0],p[1]])), {paddingTopLeft:[30,30], paddingBottomRight:[Math.min(300, map.getSize().x*0.35), 30]});
  const warn = (k,v) => (k==='최대 5분 평균 속도'&&v>150)||(k==='우회율'&&v>=2.5)||(k==='최대 공백(분)'&&v>=5)||(k==='V자 제거 점'&&v>0)||(k==='잘라낸 출발 전 체류·배회(분)'&&v>0)||(k==='잘라낸 공항 내 기록(분)'&&v>=30);
  document.getElementById('info').innerHTML = `<b>${key.split('|')[1]}</b><br><span style="color:#555">${T.dong}<br>${T.dep} 출발(재정의)</span>
    <table>${Object.entries(T.meta).map(([k,v])=>`<tr><td>${k}</td><td class="${warn(k,v)?'warn':''}">${typeof v==='number'?v.toLocaleString():v}</td></tr>`).join('')}</table>`;
}
function renderList(){
  const C = D.cats[curCat];
  document.getElementById('catinfo').textContent = `표본 ${D.origins.length.toLocaleString()}건 중 ${C.total.toLocaleString()}건 해당 · ${C.ids.length}건 표시`;
  document.getElementById('list').innerHTML = C.ids.map((k,i)=>{const T=D.trips[k];
    return `<div class="item${i===curIdx?' on':''}" data-i="${i}"><b>${T.dong}</b><br><span>${T.dep} · ${T.meta['소요(분)']}분 · 체류-${T.meta['잘라낸 출발 전 체류·배회(분)']} · 공항내-${T.meta['잘라낸 공항 내 기록(분)']} · V ${T.meta['V자 제거 점']}</span></div>`}).join('');
  document.querySelectorAll('.item').forEach(el => el.onclick = () => select(+el.dataset.i));
}
function select(i){ const ids = D.cats[curCat].ids; if(i<0||i>=ids.length) return; curIdx=i; renderList(); drawTrip(ids[i]);
  document.querySelector('.item.on')?.scrollIntoView({block:'nearest'}); }
document.getElementById('cats').innerHTML = Object.keys(D.cats).map(c=>`<button data-c="${c}">${c}</button>`).join('');
document.querySelectorAll('#cats button').forEach(b => b.onclick = () => { curCat=b.dataset.c; curIdx=-1;
  document.querySelectorAll('#cats button').forEach(x=>x.classList.toggle('on', x===b)); renderList(); select(0); });
document.getElementById('showRemoved').onchange = () => { const ids=D.cats[curCat].ids; if(curIdx>=0) drawTrip(ids[curIdx]); };
document.getElementById('showOrigins').onchange = e => e.target.checked ? originLayer.addTo(map) : map.removeLayer(originLayer);
document.addEventListener('keydown', e => { if(e.key==='ArrowDown'||e.key==='ArrowRight') select(curIdx+1); if(e.key==='ArrowUp'||e.key==='ArrowLeft') select(curIdx-1); });
document.querySelector('#cats button').click();
</script></body></html>"""

def run():
    """main() 을 실행하고 만든 파일 수를 정량 리포트로 남김."""
    rep = StepReport("R1_build_sample_map", "표본 정제 확인 지도(HTML)")
    out = OUT if OUT.suffix == "" else OUT.parent
    before = {}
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
