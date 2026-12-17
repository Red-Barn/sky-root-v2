"""
sky-root-v2 분석 패키지 — 인천공항 대중교통 접근성 분석.

원본 유동인구 CSV → 트립 정의 → 정제 → 표본 → Google 경로 → 지표 → 가설 검정 → 우선순위 순서로 진행하며,
모든 중간 결과를 CSV 로 주고받습니다.
모든 스크립트는 프로젝트 루트(sky-root-v2/)에서 `python -m src.<폴더>.<파일>` 형태로 실행합니다.
예) python -m src.trips.define_trips
"""
