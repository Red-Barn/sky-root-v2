"""
공통 지리 계산 유틸 (모든 단계에서 공유).

- haversine_m     : 위도·경도 두 점 사이의 지구 표면 거리(m)
- decode_polyline : Google Directions API가 주는 '압축된 경로 문자열'을 좌표 목록으로 풀기
"""
import numpy as np

EARTH_R_M = 6_371_000.0   # 지구 평균 반지름(m)


def haversine_m(lat1, lon1, lat2, lon2):
    """위경도(도 단위) 사이의 Haversine 거리(m).

    numpy 배열을 그대로 넣을 수 있어서 수만 개 점 쌍의 거리를 한 번에 계산합니다.
    (for 문으로 한 점씩 계산하는 것보다 수십~수백 배 빠름)
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))   # 도 → 라디안
    hav = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R_M * np.arcsin(np.sqrt(hav))


def decode_polyline(encoded: str) -> list[tuple[float, float]]:
    """Google encoded polyline → [(lat, lon), ...].

    Google은 경로 좌표를 '앞 점과의 차이'를 5비트씩 잘라 ASCII 문자로 저장합니다.
    외부 패키지(polyline 등) 없이 그 규칙을 그대로 역변환합니다.
    """
    coords, index, lat, lon = [], 0, 0, 0
    while index < len(encoded):
        for i in range(2):                     # i=0 → 위도 변화량, i=1 → 경도 변화량
            shift, result = 0, 0
            while True:
                chunk = ord(encoded[index]) - 63   # 문자 → 6비트 값
                index += 1
                result |= (chunk & 0x1F) << shift  # 하위 5비트를 이어 붙임
                shift += 5
                if chunk < 0x20:                   # 6번째 비트가 0이면 이 값의 끝
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1   # 부호 복원
            if i == 0:
                lat += delta
            else:
                lon += delta
        coords.append((lat / 1e5, lon / 1e5))  # 정수(1e-5도 단위) → 도
    return coords
