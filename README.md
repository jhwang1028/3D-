# 점프의 준비·도약·공중 자세 분류

서로 다른 점프 영상 2편을 각각 준비(preparation), 도약(takeoff), 공중 자세(airborne)로 구간 분할했다. 첫 영상에서 얻은 세 클립으로 MLP를 학습하고 두 번째 영상의 세 클립으로 평가했다. 테스트 정확도는 **2/3 (66.7%)**였다.

## 데이터와 분할

| 원본 | 용도 | 준비 구간 | 도약 구간 | 공중 자세 구간 |
|---|---|---|---|---|
| 제공 영상 01 (350프레임) | 학습 | 0–160 | 161–241 | 242–349 |
| 제공 영상 02 (355프레임) | 테스트 | 0–217 | 218–256 | 257–354 |

프레임 번호는 0부터 시작하며 양 끝을 포함한다. 각 클립을 독립적으로 처리했다. 두 원본 사이에 프레임을 섞지 않았다. 수업용으로 제공받은 외부 영상이며 첫 영상의 출처는 Sharkcookie Photography의 「Kya’s best jumps」이다. 두 번째 영상의 공개 출처는 확인되지 않았다. 제출 데이터는 몸통·사지에 해당하는 MediaPipe 11~32번 관절의 골반 기준 3D 좌표와 가시성 점수로 구성된다.

## 실행 환경

Python 3.12에서 실행했다. Windows 명령 프롬프트에서 이 README가 있는 폴더를 열고 실행한다.

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## 키포인트부터 결과 재현

저장된 CSV가 있으므로 바로 아래 순서로 실행할 수 있다. 첫 줄은 전처리, 둘째 줄은 학습, 셋째 줄은 테스트 평가이다.

```cmd
python scripts/p1_2_prepare.py
python scripts/p2_train.py
python scripts/p3_evaluate.py
```

데모는 한 클립의 키포인트 CSV를 받아 세 클래스 중 하나를 출력한다. 동봉한 모델로 바로 실행할 수 있다.

```cmd
python scripts/p4_demo.py data/test_keypoints/takeoff_02.csv
```

원본 클립에서 좌표를 다시 추출할 경우, MediaPipe Pose Landmarker Full 모델을 프로젝트 폴더에 저장하고 아래처럼 실행한다. 파일명과 저장 경로를 해당 클립에 맞춰 바꾼다. [모델 다운로드](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)

```cmd
python scripts/p1_extract.py local_videos/takeoff_02.mp4 pose_landmarker_full.task data/test_keypoints/takeoff_02.csv
```

## 학습 방법

가시성 0.5 미만의 관절 좌표를 제외하고, 관측값 사이 최대 2프레임의 공백을 선형 보간했다. 유효 구간에 5프레임·2차 Savitzky–Golay 필터를 적용했다. 각 클립을 시간 순서대로 32개 시점에서 균일하게 샘플링하고 남은 결측은 0으로 채웠다. 입력은 32시점 × 22관절 × 3좌표의 2,112차원 벡터다. 은닉층 32개 유닛과 ReLU를 사용하고 Adam(학습률 0.001), 교차엔트로피로 100회 학습했다. 난수 시드는 42이다. 검증 세트 없이 학습 횟수를 고정하고 마지막 가중치를 checkpoints/best_mlp.pth에 저장했다.

## 테스트 결과

| 실제 구간 | 예측 | 판정 |
|---|---|---|
| 준비 | 도약 | 오분류 |
| 도약 | 도약 | 정분류 |
| 공중 자세 | 공중 자세 | 정분류 |

테스트는 한 영상의 세 구간으로 구성되므로 한 클립의 판정이 정확도를 33.3%p 바꾼다. 준비와 도약을 혼동한 원인은 이 표본만으로 특정할 수 없다.

![테스트 정확도](results/accuracy.png)

![행은 실제 클래스, 열은 예측 클래스](results/confusion_matrix.png)

클립별 예측은 results/predictions.csv에, 클래스 순서는 data/dataset/label.json에 기록했다.
