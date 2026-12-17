"""
단계별 '변경 사항 정량 리포트' 공통 모듈.

모든 스크립트는 끝날 때 아래 3가지를 숫자로 남깁니다.
  1) 변화(change)  : 처리 전 → 처리 후 값, 증감, 증감률(%)   예) 트립 233,825 → 58,721 (−74.9%)
  2) 지표(value)   : 그 단계가 만든 핵심 숫자                예) 소요시간 중앙값 59분
  3) 산출물(output): 만든 파일의 행·열 수, 용량(MB)

결과는
  - 화면에 표로 출력되고
  - result/changes/{단계 이름}.csv            (단계 하나의 리포트)
  - result/changes/all_steps.csv              (모든 단계를 한 표로 누적, 같은 단계는 최신 실행으로 교체)
에 저장됩니다. README의 '단계별 결과 분석'은 이 파일들의 숫자를 바탕으로 작성했습니다.

사용 예
    rep = StepReport("03_define_trips", "트립 정의")
    rep.change("트립 수", 233825, 58721, "건")
    rep.value("소요시간 중앙값", 88, "분")
    rep.output(OUT_PATH)
    rep.finish()
"""
from pathlib import Path
import time
import pandas as pd

CHANGES_DIR = Path("result/changes")
ALL_STEPS = CHANGES_DIR / "all_steps.csv"
ENCODING = "utf-8-sig"


def _num(value):
    """숫자로 바꿀 수 있으면 float, 아니면 None."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class StepReport:
    """한 스크립트(단계)의 정량 변경 사항을 모아 두었다가 finish()에서 출력·저장."""

    def __init__(self, step: str, title: str):
        self.step = step
        self.title = title
        self.rows: list[dict] = []
        self.t0 = time.perf_counter()          # 실행 시간 측정 시작

    def change(self, item: str, before, after, unit: str = "", note: str = ""):
        """처리 전 → 후 비교. 둘 다 숫자이면 증감과 증감률을 자동 계산."""
        before_num = _num(before)
        after_num = _num(after)
        diff = None
        pct = None
        if before_num is not None and after_num is not None:
            diff = round(after_num - before_num, 4)
            if before_num != 0:
                pct = round((after_num - before_num) / before_num * 100, 2)
        self.rows.append({"구분": "변화", "항목": item, "전": before, "후": after,
                          "증감": diff, "증감률_%": pct, "단위": unit, "비고": note})

    def value(self, item: str, value, unit: str = "", note: str = ""):
        """단계가 계산한 핵심 지표 하나."""
        self.rows.append({"구분": "지표", "항목": item, "전": None, "후": value,
                          "증감": None, "증감률_%": None, "단위": unit, "비고": note})

    def output(self, path, rows: int | None = None, cols: int | None = None, note: str = ""):
        """만든 파일 기록 (크기 MB, 행·열 수)."""
        path = Path(path)
        mb = round(path.stat().st_size / 2**20, 2) if path.exists() else None
        shape = f"{rows:,}행 × {cols}열" if rows is not None and cols is not None else ""
        remark = " ".join(part for part in (shape, note) if part)       # 빈 칸은 빼고 이어 붙임
        self.rows.append({"구분": "산출물", "항목": str(path).replace("\\", "/"), "전": None, "후": mb,
                          "증감": None, "증감률_%": None, "단위": "MB", "비고": remark})

    def finish(self):
        """표 출력 + CSV 저장. 각 스크립트 main()의 마지막 줄에서 호출."""
        elapsed = time.perf_counter() - self.t0
        self.value("실행 시간", round(elapsed, 1), "초")
        df = pd.DataFrame(self.rows, dtype=object)       # object: 정수가 11.0 처럼 소수로 바뀌지 않게
        df.insert(0, "단계", self.step)
        df.insert(1, "단계 설명", self.title)

        CHANGES_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(CHANGES_DIR / f"{self.step}.csv", index=False, encoding=ENCODING, lineterminator="\n")
        df_text = df.astype(str).replace({"None": "", "nan": ""})          # 빈 값은 빈 칸으로
        if ALL_STEPS.exists():                                    # 같은 단계의 예전 기록은 지우고 최신으로 교체
            old = pd.read_csv(ALL_STEPS, encoding=ENCODING, dtype=str)
            old = old[old["단계"] != self.step]
            df_all = pd.concat([old, df_text], ignore_index=True)
        else:
            df_all = df_text
        df_all = df_all.sort_values("단계", kind="stable")
        df_all.to_csv(ALL_STEPS, index=False, encoding=ENCODING, lineterminator="\n")

        # 화면 출력
        line = "=" * 78
        print(f"\n{line}\n[변경 사항 리포트] {self.step} · {self.title}\n{line}")
        show = df_text.drop(columns=["단계", "단계 설명"])
        print(show.to_string(index=False))
        print(f"→ 저장: {CHANGES_DIR / (self.step + '.csv')}\n")
