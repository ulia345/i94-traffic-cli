# 미국 I-94 고속도로 통행량 예측 및 출발 시각 추천 CLI

날씨 입력 없이 사용자가 입력한 **날짜·시각**만으로 시간당 통행량을 예측해 출발 시각 선택을 돕는 Python CLI 프로그램입니다.

> **대상 및 범위 안내**: 본 프로그램은 **미국 미네소타주 I-94 서쪽 방향 관측 지점 1곳(MN DoT ATR 301, Minneapolis–St. Paul)**의 시간별 통행량 데이터를 학습했습니다. 한국 고속도로 통행량이나 실시간 교통 정체를 예측하지 않습니다.

## 1. 데이터셋 및 참고 출처
- **데이터셋**: [UCI Machine Learning Repository — Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) (John Hogue, 2019, CC BY 4.0, DOI: `10.24432/C5X60B`)
- **코드 구조 참고**: 강의 예제 코드([ds_and_ai](https://github.com/cgsong0730/ds_and_ai))의 모델 학습(`model.py`)과 응용 SW(`app.py`) 분리 및 `joblib` 저장/불러오기 구조를 참고해 작성했습니다.

## 2. 핵심 구성 파일
- `train_model.py`: 원본 48,204행에서 중복 시각을 정리(40,575개 고유 시각)하고, 날씨 변수를 제외한 달력·시간 특성만 추출한 뒤 시간순 80:20 분할로 여러 회귀 모델(기준선, Ridge, Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting)을 비교·튜닝하고 최종 모델을 `i94_traffic_model.joblib`로 저장합니다.
- `traffic_cli.py`: `i94_traffic_model.joblib`를 `joblib.load()`로 불러와 아래 3가지 기능을 제공합니다.
  1. **특정 시각 통행량 예측** (`predict`)
  2. **출발 후보 시각 비교** (`compare`)
  3. **지정한 범위에서 목표 통행량 이하 시각 탐색** (`find`)

## 3. 설치 및 실행 방법

```bash
pip install -r requirements.txt

# 1단계: 모델 학습 및 성능 검증 (i94_traffic_model.joblib 생성)
python train_model.py

# 2단계: 대화형 CLI 실행
python traffic_cli.py
```

서브커맨드로 바로 실행할 수도 있습니다:

```bash
python traffic_cli.py predict --datetime "2026-12-05 08:00"
python traffic_cli.py compare --date 2026-12-05 --times 07:00 08:30 10:00 14:00
python traffic_cli.py find --date 2026-12-05 --start-hour 6 --end-hour 22 --target 3000
```

## 4. 과제 제출용 GitHub 기능별 커밋 가이드

과제 요건("각 기능을 개발할 시 독립적으로 구분하여 GitHub 레포지토리에 commit & push 수행")에 맞춰 아래와 같이 단계별 커밋을 권장합니다.

```bash
# 1) 모델 학습·비교·저장 코드 커밋
git add requirements.txt train_model.py README.md
git commit -m "feat(model): I-94 통행량 회귀 모델 비교·튜닝 및 joblib 저장 파이프라인 구현"
git push

# 2) CLI 기본 골격 + 기능 1(특정 시각 예측) 구현 시점 커밋
git add traffic_cli.py
git commit -m "feat(cli-predict): joblib 모델 로드 및 기능 1(특정 시각 통행량 예측) 구현"
git push

# 3) 기능 2(출발 후보 시각 비교) 추가 커밋
git add traffic_cli.py
git commit -m "feat(cli-compare): 기능 2(여러 출발 후보 시각 통행량 비교 및 추천) 추가"
git push

# 4) 기능 3(목표 통행량 이하 시각 탐색) 추가 커밋
git add traffic_cli.py
git commit -m "feat(cli-find): 기능 3(지정 시간 범위 내 목표 통행량 이하 시각 탐색) 추가"
git push
```
