오프라인 목업데이터 사용 안내

구성: 이미지 108장 + manifest.json + 이 안내 파일.
건물·교통시설·자연 각 9문제. 카테고리마다 1~3단계에 3문제씩.
각 문제 폴더에는 left.jpg, front.jpg, right.jpg, satellite_hint.jpg만 있다.
모든 이미지는 JPEG 1280×720이며 API 키 없이 사용한다.

manifest.json 연결
questions를 원본 quiz_bank.json과 같은 id로 연결한다.
모든 이미지 경로는 mock_data 폴더 기준이다.
images.front를 먼저 보여주고 좌·우 버튼으로 images.left/front/right를 바꾼다.
hints.hint_1.text와 hints.hint_1.image가 첫 번째 힌트, hints.hint_2.text가 두 번째 힌트다.
country와 aliases는 정답 판정용이다. 학생 화면에 그대로 표시하지 않는다.
sources는 재확인을 위한 Google 촬영 URL·촬영일·파노라마·방향 기록이다.
bank_difference는 원본 bank와 사진의 남은 차이이며 수정안은 원본에 적용하지 않았다.

원본 bank와 다른 6문제
bld_3_3: 성 대신 사용자 승인된 엘프필하모니 공연장.
trf_1_1: 역·버스는 보이지만 고속열차·지하철 차량은 보이지 않음.
trf_1_3: 횡단보도 보행자들이 건너는 순간이 아닌 신호 대기 장면.
trf_2_2: 여러 사람이 나란히 달리는 대신 한 자전거 이용자가 보임.
nat_1_1: 바다·화산 절벽이 있는 해안 산책로이며 현무암 돌담·분화구 내부는 없음.
nat_3_1: 온천 증기는 있지만 빙하는 없음. 원본 좌표도 온천이 아닌 폭포를 가리킴.

개인 촬영 파노라마가 아닌 Google 촬영자 확인 자료다. 보행로·트레커·철도·보트 촬영도 포함한다.
과거 촬영분이며 촬영일은 sources에 기록했다. 위성 재방문 URL 일부는 근사 링크다.
