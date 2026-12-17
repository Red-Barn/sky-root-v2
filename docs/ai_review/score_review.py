"""
블라인드 재판정 결과와 AI 판정의 일치율 계산

 입력: docs/ai_review/review_form.csv (내 판정을 채운 것; review.html에서 저장한 파일을 이 이름으로 덮어써도 됨)
       docs/ai_review/_answer_key/ai_verdicts.csv (AI 판정)
 출력: docs/ai_review/review_result.csv (건별 비교), 화면에 요약 — 이 숫자를 docs/ai_log.md 에 옮겨 적기

 실행: python docs/ai_review/score_review.py [채운 CSV 경로]
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path("docs/ai_review")


def main():
    form_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "review_form.csv"
    mine = pd.read_csv(form_path, encoding="utf-8-sig", dtype=str).fillna("")
    ai = pd.read_csv(HERE / "_answer_key/ai_verdicts.csv", encoding="utf-8-sig", dtype=str)
    df = ai.merge(mine[["id", "내 판정", "메모"]], on="id")
    missing = df[df["내 판정"].str.strip() == ""]
    if len(missing):
        sys.exit(f"아직 판정하지 않은 건: {', '.join(missing.id)}")

    df["일치"] = df.verdict == df["내 판정"].str.strip()
    df["AI 정상"] = df.verdict == "정상"
    df["내 정상"] = df["내 판정"].str.strip() == "정상"
    df["정상 여부 일치"] = df["AI 정상"] == df["내 정상"]
    df.to_csv(HERE / "review_result.csv", index=False, encoding="utf-8-sig")

    n = len(df)
    print(f"재판정 {n}건 · 판정 그대로 일치 {df['일치'].sum()}/{n} ({df['일치'].mean():.0%})"
          f" · 정상/정상 아님 기준 일치 {df['정상 여부 일치'].sum()}/{n} ({df['정상 여부 일치'].mean():.0%})")
    for kind, g in df.groupby("kind"):
        print(f"  {kind}: 일치 {g['일치'].sum()}/{len(g)}")
    ai_flag = df[~df["AI 정상"]]
    ai_ok = df[df["AI 정상"]]
    print(f"  AI가 문제로 본 {len(ai_flag)}건 중 나도 문제로 본 것: {(~ai_flag['내 정상']).sum()}")
    print(f"  AI가 정상으로 본 {len(ai_ok)}건 중 내가 문제로 본 것: {(~ai_ok['내 정상']).sum()}")
    print("\n판정 비교표 (행 = AI, 열 = 나)")
    print(pd.crosstab(df.verdict, df["내 판정"].str.strip()).to_string())
    diff = df[~df["일치"]]
    if len(diff):
        print("\n다른 건")
        print(diff[["id", "kind", "key", "verdict", "내 판정", "메모"]].to_string(index=False))


if __name__ == "__main__":
    main()
