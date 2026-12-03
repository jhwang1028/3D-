# 3D-
3D 모션 데이터 후처리 과제 파이썬 코드입니다.

## 점프 영상의 3D 관절 궤적 보정

Sharkcookie Photography의 「Kya’s best jumps」 원본 MP4(1080 × 1920, 29.97 fps)에서 전체 350프레임을 분석했다. 영상 트랙은 11.68초다. 좌표는 MediaPipe Pose Landmarker Full이 프레임마다 독립적으로 추정한 33개 관절점이다. 3D 좌표의 원점은 양쪽 엉덩이의 중점이며 단위는 m다. 슬로모션으로 재생되는 시간축을 유지했다.

## 먼저 볼 파일

| 파일 | 내용 |
| --- | --- |
| `results/comparison.mp4` | 같은 시점의 원본 위 관절선, 처리 전 3D 골격, 처리 후 3D 골격. 두 골격은 시점과 축척이 같고 주황색 점은 보간한 관절이다. |
| `results/example_poses.jpg` | 95, 212, 285번 프레임의 화면과 3D 추정 자세 |
| `results/trajectory.png` | 왼쪽 발목의 골반 기준 y좌표. 회색은 채택한 관측점, 주황색은 보간점, 파란색은 평활화 결과다. |
| `results/raw.csv` | 프레임, 재생 시각, 관절 번호, 모델의 xyz, 가시성, 화면 xy |
| `results/processed.csv` | 원시 좌표와 함께 관측값 채택 여부, 보간 여부, 보간 직후와 평활화 후 xyz를 기록 |
| `results/metrics.json` | 누락점 개수, 재생 시간 기준 가속도 크기의 95백분위, 왼쪽 발목 y좌표의 최대·최소 차이 |

## 실행

Python 3.12를 기준으로 검증했다. 압축을 푼 폴더에서 실행한다. Windows PowerShell에서는 아래처럼 가상환경을 켜고, macOS/Linux에서는 두 번째 줄을 `source .venv/bin/activate`로 바꾼다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

동봉한 원시 좌표로 후처리와 그래프를 재현하려면 다음 한 줄을 실행한다.

```shell
python postprocess.py results/raw.csv reproduced --joint 27 --axis y
```

프레임 추출부터 다시 실행할 때는 수업에 사용한 원본 MP4를 같은 폴더에 `input.mp4`로 복사한다. [공식 모델 파일](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)을 `pose_landmarker_full.task`로 저장한 뒤 아래 순서로 실행한다.

```shell
python extract_pose.py input.mp4 pose_landmarker_full.task reproduced/raw.csv
python postprocess.py reproduced/raw.csv reproduced --joint 27 --axis y
python visualize.py input.mp4 reproduced/processed.csv reproduced --frames 95 212 285
```

이 영상은 한 장면이 이어져 장면 경계를 따로 지정하지 않았다. 장면 전환이 있는 다른 영상에서는 새 장면의 첫 프레임을 `--cut-frame N`으로 지정하면 그 경계를 넘는 보간, 필터 적용과 가속도 집계를 피할 수 있다. 후처리는 일정한 프레임 간격을 가정한다. 입력 MP4의 SHA-256은 `4fe20ea3f1c19282c0a021124f8bfdf320f03b30431c30913e7ebf51fd1f5400`, 모델 파일은 `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`이다.

## 처리와 평가

1. 모델이 반환한 값을 그대로 저장한 뒤 가시성이 0.5 미만인 좌표를 제외했다. 누락 1개는 한 프레임에서 한 관절의 xyz를 쓰지 않았다는 뜻이다.
2. 관측값 사이에서 1~2프레임이 비었을 때만 시간을 기준으로 선형 보간했다. 양 끝이나 3프레임 이상 연속된 공백은 유지했다.
3. 연속된 유효 구간이 5프레임 이상일 때 축별로 5프레임·2차 Savitzky–Golay 필터를 적용했다. 수업 배포 코드는 제공되지 않아 보간과 평활화를 별도로 구현했다.
4. 재생 시간 기준 가속도는 연속한 세 좌표에서 앞뒤 두 속도의 차이를 두 구간의 평균 시간 간격으로 나눠 계산했다. 세 처리 단계 모두에서 같은 관절과 같은 시점이 유효한 11,399개 비교값의 크기를 모아 95백분위를 구했다.

| 지표 | 채택한 원시 좌표 | 선형 보간 후 | 평활화 후 |
| --- | ---: | ---: | ---: |
| 누락 관절점 / 11,550개 | 43 | 13 | 13 |
| 추정 가속도 크기의 95백분위 (m/s², 재생 시간 기준) | 84.34 | 84.34 | 34.64 |

350프레임 모두에서 인물이 검출됐다. 왼쪽 발목은 208번 프레임(6.94초)에서 가시성이 0.39였다. 앞뒤 두 관측값 사이를 보간한 y좌표는 0.465 m였다. 210~215번은 6프레임 연속 누락되어 비워 두었다. 217번은 한 프레임만 비어 보간했다.

평활화 후 95백분위는 58.9% 낮아졌다. 원시 좌표가 채택된 동일한 342프레임에서 왼쪽 발목의 y좌표 범위(최댓값−최솟값)는 1.5707 m에서 1.5715 m로 바뀌었다. 골반에 대한 다리의 큰 움직임은 유지됐지만, 단일 카메라 영상에 실측 3D 정답이 없어 좌표 정확도 향상률이나 실제 점프 높이는 계산할 수 없다.

## 자료

- 영상 · Sharkcookie Photography, [Kya’s best jumps](https://www.youtube.com/shorts/wKpmUMYC9dc). 비교 영상의 왼쪽 패널은 제출자가 제공한 MP4를 사용했다.
- 모델과 좌표 정의 · [Google MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).
- 평활화 · [SciPy savgol_filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html).
