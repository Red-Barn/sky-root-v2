"""
CSV 입출력 공통 모듈  ★ 모든 단계의 파일 읽기·쓰기가 이 모듈을 거칩니다.

왜 이 모듈이 필요한가?
  CSV는 모든 값을 글자로만 저장하므로, 다시 읽을 때 자료형을 직접 알려 주지 않으면
   - 날짜(time, dep_t ...)가 문자열이 되고
   - 법정동 코드(ori_emd_cd)가 숫자로 바뀌어 앞자리 비교(emd_cd[:2])가 깨지며
   - 소수가 마지막 자리에서 아주 조금 달라질 수 있습니다.
  그래서 '어떤 열은 날짜, 어떤 열은 문자열'이라는 규칙을 한 곳(아래 DATE_COLS / STR_COLS)에 정해 두고
  모든 스크립트가 read_table()/write_table()만 쓰게 해서, 저장했던 값이 그대로 되살아나도록 합니다.

폴더 규칙
  data/raw/{날짜}.csv           원본 유동인구 CSV (읽기 전용, 변환하지 않음)
  data/csv/...                  중간 산출물 (단계와 단계 사이에 주고받는 표)
  result/...                    요약 표·그림
"""
from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------------------
# 폴더 경로 (프로젝트 루트에서 실행한다고 가정한 상대 경로)
# ---------------------------------------------------------------------------
DATA = Path("data")
RAW_DIR = DATA / "raw"          # 원본 일별 CSV 11개
OPEN_DIR = DATA / "open"        # 공공데이터(읍면동 경계, 버스 정류장)
API_DIR = DATA / "api"          # Google Directions 원본 응답(jsonl)
CSV_DIR = DATA / "csv"          # 중간 산출물 CSV
RESULT = Path("result")         # 결과 요약

ENCODING = "utf-8-sig"          # BOM 포함 UTF-8 → 엑셀에서 열어도 한글이 깨지지 않음

# ---------------------------------------------------------------------------
# 원본(raw) CSV 스키마
#   원본을 읽을 때마다 아래 자료형을 적용합니다. (문자열 반복이 많은 열은 category 로 메모리 절약)
# ---------------------------------------------------------------------------
RAW_DTYPES = {
    "TRIP_NO": "string",                 # 트립 번호 (예: TRIP_509335)
    "DYNA_MVMT_SPED": "float32",         # 이동 속도
    "DYNA_DYN_KD_CD": "int8",            # 이동 상태 코드 (1 정지 / 2 보행 / 3 차량)
    "MVMT_DIVS_NO": "category",          # 출발지 / 도착지 / 경유 구분
    "DPR_CELL_ID": "int64",              # 50m 격자 ID
    "DPR_CELL_XCRD": "float64",          # 경도(x)
    "DPR_CELL_YCRD": "float64",          # 위도(y)
    "DPR_MEGA_NM": "category",           # 시도 이름
    "DPR_CCW_NM": "category",            # 시군구 이름
    "DPR_ADNG_NM": "category",           # 행정동 이름
    "DPR_CELL_STAY_PLC_DIVS_NM": "category",   # 체류지 구분(거주지·직장 등)
    "ARV_CELL_ID": "int64", "ARV_CELL_XCRD": "float64", "ARV_CELL_YCRD": "float64",
}
RAW_TIME_COLS = ["DPR_MT1_UNIT_TM", "ARV_MT1_UNIT_TM"]   # 1분 단위 시각 → datetime 으로 읽음
RAW_DROP_COLS = ["P_YYYYMMDD"]                            # 파일 이름이 이미 날짜라서 중복 → 버림


def raw_files() -> list[Path]:
    """원본 일별 CSV 목록 (날짜순)."""
    return sorted(RAW_DIR.glob("*.csv"))


def read_raw(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """
    원본 CSV 한 개(하루치)를 정해진 자료형(RAW_DTYPES)으로 읽는다.
    columns를 주면 그 열만 읽어서 메모리와 시간을 아낍니다(usecols).
    """
    if columns is None:
        df = pd.read_csv(path, dtype=RAW_DTYPES, parse_dates=RAW_TIME_COLS)
        df = df.drop(columns=[col for col in RAW_DROP_COLS if col in df.columns])
        return df
    else:
        dtype = {col: col_type for col, col_type in RAW_DTYPES.items() if col in columns}
        dates = [col for col in RAW_TIME_COLS if col in columns]
        df = pd.read_csv(path, usecols=columns, dtype=dtype, parse_dates=dates)
        # usecols는 파일 순서로 돌려주므로, 요청한 순서로 다시 맞춤
        return df[columns]


# ---------------------------------------------------------------------------
# 중간 산출물(data/csv) 스키마 규칙
#   열 이름만 보고 자료형을 정합니다. 새 열을 만들 때 날짜·코드 열이면 여기에 추가하세요.
# ---------------------------------------------------------------------------
DATE_COLS = {
    "time",                                  # 궤적 점의 시각
    "dep_t", "arr_t",                     # 정제 2단계의 새 출발·도착 시각
    "ORI_MT1_UNIT_TM", "DES_MT1_UNIT_TM",     # 트립 요약의 원래 출발·도착 시각
}
STR_COLS = {
    "date", "TRIP_NO", "terminal",
    "ori_emd_cd", "ori_emd_nm", "ori_sido", "ori_sgg", "dong_key",   # 코드 열은 반드시 문자열 (앞자리 비교용)
    "ORI_MEGA_NM", "ORI_CCW_NM", "ORI_ADNG_NM", "ORI_STAY_PLC_DIVS_NM", "DES_CCW_NM", "DES_ADNG_NM",
    "midstay_kind", "query_departure_kst", "vehicle_types", "overview_polyline",
    "travel_mode", "vehicle_type", "line_name", "dep_stop", "arr_stop", "polyline",
    "google_top_vehicles", "sido", "daytype",
}


def write_table(df: pd.DataFrame, path: Path) -> Path:
    """
    DataFrame → CSV.

    - index(행 번호)는 저장하지 않음
    - 줄바꿈은 LF(\\n), 인코딩은 utf-8-sig 로 고정 → 어느 PC에서 실행해도 같은 파일
    - 소수는 pandas 기본 형식(가장 짧으면서 정확히 되돌아오는 표기)으로 저장됨
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding=ENCODING, lineterminator="\n")
    return path


def read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """
    CSV → DataFrame.

    1) 머리글(header)만 먼저 읽어 어떤 열이 있는지 확인
    2) DATE_COLS에 있는 열은 datetime, STR_COLS 에 있는 열은 문자열로 지정
    3) float_precision="round_trip" → 저장했던 소수와 비트 단위까지 같은 값으로 복원
    """
    path = Path(path)
    if columns is None:
        cols = list(pd.read_csv(path, nrows=0, encoding=ENCODING).columns)   # 머리글만 읽어 열 목록 확인
    else:
        cols = list(columns)
    dtype = {col: str for col in cols if col in STR_COLS}
    dates = [col for col in cols if col in DATE_COLS]
    usecols = cols if columns is not None else None          # 열을 지정했을 때만 그 열만 읽음
    df = pd.read_csv(path, usecols=usecols, dtype=dtype,
                     parse_dates=dates, float_precision="round_trip", encoding=ENCODING)
    if columns is not None:
        return df[cols]              # usecols는 파일 순서로 돌려주므로, 요청한 순서로 다시 맞춤
    return df
