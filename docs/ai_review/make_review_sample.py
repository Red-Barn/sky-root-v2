"""
AI 육안 판정 검증용 표본 만들기 (블라인드 재판정)

2026-11-17 SkyRoot 정제 검토 때 썸네일 육안 판정을 Claude(AI)가 했습니다.
  - 최종 시트  : SkyRoot/result_v2/viz/final_sheets/manual_review.csv   350건 (정상 348 · 확인 필요 2)
  - 전·후 시트 : SkyRoot/result_v2/viz/refined_sheets/manual_review.csv 150건 (정상 132 · 문제_잔존 10 · 제외_타당 8)
이 중 40건을 뽑아 사람이 AI 판정을 보지 않고 다시 판정하고, 일치율을 계산합니다.

 표본 (시드 42 고정)
  - AI가 '정상이 아님'으로 본 20건 전부 (확인 필요 2 · 문제_잔존 10 · 제외_타당 8)
  - AI가 '정상'으로 본 것 중 20건: 최종 시트 유형 7개에서 2건씩(14) + 전·후 시트 6건
  - 순서는 섞어서 R01~R40 번호를 붙임 (AI가 문제로 본 것끼리 몰리지 않게)

 출력 (이 폴더)
  - images/R01.png ~ R40.png : 시트에서 잘라낸 칸 (2배 확대)
  - review_form.csv          : 내가 판정을 적는 칸 (AI 판정 없음)
  - review.html              : 이미지 보면서 판정 고르고 CSV로 저장하는 화면
  - _answer_key/ai_verdicts.csv : AI 판정 (재판정을 마친 뒤에만 열기)

 실행: python docs/ai_review/make_review_sample.py   (sky-root-v2 폴더에서)
"""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SRC = Path("../SkyRoot/result_v2/viz")
OUT = Path("docs/ai_review")
SEED = 42
GRID = 5                     # 시트 한 장 = 5 × 5 칸
PER_SHEET = GRID * GRID
LABELS = {                   # 시트 종류별로 고를 수 있는 판정 (AI가 쓴 이름과 같게)
    "최종 시트": ["정상", "확인 필요"],
    "전·후 시트": ["정상", "문제_잔존", "제외_타당"],
}


def panel_boxes(sheet_path):
    """시트 이미지에서 25칸의 테두리(축 상자) 위치를 찾음: 세로·가로로 길게 이어진 검은 선."""
    gray = np.asarray(Image.open(sheet_path).convert("L"))
    dark = gray < 80
    xs = np.where(dark.sum(0) > 600)[0]
    ys = np.where(dark.sum(1) > 600)[0]
    assert len(xs) == 2 * GRID and len(ys) == 2 * GRID, f"칸 테두리 찾기 실패: {sheet_path}"
    return [(xs[2 * c], ys[2 * r], xs[2 * c + 1], ys[2 * r + 1]) for r in range(GRID) for c in range(GRID)]


def crop_panel(sheet_path, pos):
    """칸 하나를 제목 줄까지 포함해 잘라 2배 확대."""
    x0, y0, x1, y1 = panel_boxes(sheet_path)[pos]
    img = Image.open(sheet_path).convert("RGB").crop((x0 - 4, y0 - 18, x1 + 4, y1 + 4))
    return img.resize((img.width * 2, img.height * 2), Image.LANCZOS)


def load_reviews():
    final = pd.read_csv(SRC / "final_sheets/manual_review.csv", encoding="utf-8-sig")
    final = final.assign(kind="최종 시트", sheet_name=final.code, group=final.code)
    refined = pd.read_csv(SRC / "refined_sheets/manual_review.csv", encoding="utf-8-sig")
    refined = refined.assign(kind="전·후 시트", sheet_name=refined["set"], group=refined["set"])
    cols = ["kind", "sheet_name", "group", "no", "key", "verdict", "note", "reviewer"]
    return pd.concat([final[cols], refined[cols]], ignore_index=True)


def main():
    rng = np.random.default_rng(SEED)
    reviews = load_reviews()
    flagged = reviews[reviews.verdict != "정상"]                         # AI가 정상이 아니라고 본 것 전부
    normal = reviews[reviews.verdict == "정상"]
    pick_final = (normal[normal.kind == "최종 시트"]
                  .groupby("group", group_keys=False)
                  .apply(lambda g: g.sample(2, random_state=SEED)))     # 유형마다 2건
    pick_refined = normal[normal.kind == "전·후 시트"].sample(6, random_state=SEED)
    sample = pd.concat([flagged, pick_final, pick_refined])
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "id", [f"R{i + 1:02d}" for i in range(len(sample))])

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "_answer_key").mkdir(exist_ok=True)
    for row in sample.itertuples():
        sheet_no = (row.no - 1) // PER_SHEET + 1
        pos = (row.no - 1) % PER_SHEET
        sheet_dir = "final_sheets" if row.kind == "최종 시트" else "refined_sheets"
        crop_panel(SRC / sheet_dir / f"{row.sheet_name}_{sheet_no}.png", pos).save(OUT / "images" / f"{row.id}.png")

    form = sample[["id", "kind"]].rename(columns={"kind": "시트 종류"})
    form["이미지"] = "images/" + form.id + ".png"
    form["고를 수 있는 판정"] = form["시트 종류"].map(lambda k: " / ".join(LABELS[k]))
    form["내 판정"] = ""
    form["메모"] = ""
    form.to_csv(OUT / "review_form.csv", index=False, encoding="utf-8-sig")

    key = sample[["id", "kind", "sheet_name", "no", "key", "verdict", "note", "reviewer"]]
    key.to_csv(OUT / "_answer_key/ai_verdicts.csv", index=False, encoding="utf-8-sig")

    write_html(form)
    print(sample.groupby(["kind", "verdict"]).size().to_string())
    print("표본", len(sample), "건 →", OUT.resolve())


def write_html(form):
    """이미지를 보며 판정을 고르고, 다 고르면 review_form 형식 CSV로 저장하는 한 장짜리 화면."""
    cards = []
    for row in form.to_dict("records"):
        rid = row["id"]
        options = "".join(
            f'<label><input type="radio" name="{rid}" value="{html.escape(v)}"> {html.escape(v)}</label>'
            for v in row["고를 수 있는 판정"].split(" / "))
        cards.append(
            f'<section class="card" id="{rid}"><h2>{rid} <small>{html.escape(row["시트 종류"])}</small></h2>'
            f'<img src="{row["이미지"]}" alt="{rid}"><div class="opts">{options}</div>'
            f'<input class="memo" data-id="{rid}" placeholder="메모 (선택)"></section>')
    rows_json = json.dumps(form[["id", "시트 종류", "이미지", "고를 수 있는 판정"]].values.tolist(), ensure_ascii=False)
    page = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>AI 판정 블라인드 재판정</title>
<style>
body{{font-family:'Noto Sans KR',sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1a1a1a}}
.card{{border:1px solid #d0d0d0;border-radius:6px;padding:12px 16px;margin:16px 0}}
.card h2{{margin:0 0 8px;font-size:18px}} .card small{{color:#707070;font-weight:400}}
.card img{{max-width:100%;border:1px solid #eee}} .opts label{{margin-right:18px;font-size:16px}}
.memo{{width:100%;margin-top:8px;padding:6px;box-sizing:border-box}}
.bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #d0d0d0}}
button{{font-size:15px;padding:6px 14px}} .legend{{font-size:14px;color:#333;line-height:1.6}}
</style></head><body>
<div class="bar"><b>AI 판정 블라인드 재판정</b> · <span id="count">0</span> / {len(form)} 완료 · <button onclick="save()">review_form.csv 저장</button></div>
<div class="legend">
<p><b>최종 시트</b>: 연회색 점선 = 잘라낸 출발 전 체류·공항 내 기록, 빨간 X = V자로 지운 점, 주황 점선 = 1분에 150km/h 초과, 초록 원 = 새 출발, 검은 점 = 도착(터미널 2km 첫 진입), 보라 네모 = 터미널.<br>
→ <b>정상</b>: 출발·도착 재정의와 남은 경로가 자연스러움 / <b>확인 필요</b>: 이상치인지 실제 이동인지 단정하기 어려움</p>
<p><b>전·후 시트</b>: 회색 = 정제 전, 색 = 정제 후. 제목이 빨간 EXCLUDED면 정제에서 제외된 트립.<br>
→ <b>정상</b>: 정제 후 경로가 자연스러움 / <b>문제_잔존</b>: 정제 후에도 V자 이탈·튐이 남음 / <b>제외_타당</b>: 제외된 트립이 제외되는 게 맞음 (제외가 틀렸으면 메모에 적기)</p>
<p>AI 판정은 <code>_answer_key/ai_verdicts.csv</code>에 있습니다. 40건을 모두 판정하기 전에는 열지 마세요.</p>
</div>
{''.join(cards)}
<script>
const ROWS = {rows_json};
function picked(id){{const r=document.querySelector('input[name="'+id+'"]:checked');return r?r.value:'';}}
document.addEventListener('change',()=>{{document.getElementById('count').textContent=ROWS.filter(r=>picked(r[0])).length;}});
function q(s){{return '"'+String(s).replace(/"/g,'""')+'"';}}
function save(){{
  const lines=[['id','시트 종류','이미지','고를 수 있는 판정','내 판정','메모'].map(q).join(',')];
  for(const r of ROWS){{const memo=document.querySelector('.memo[data-id="'+r[0]+'"]').value;lines.push([...r,picked(r[0]),memo].map(q).join(','));}}
  const blob=new Blob(['\\ufeff'+lines.join('\\n')],{{type:'text/csv'}});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='review_form.csv';a.click();
}}
</script></body></html>"""
    (OUT / "review.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
