# 생성 모델을 이용한 단일세포 자극 반응 예측

MGR500 PBL 프로젝트. IFN-β 자극 전 세포의 발현으로 자극 후 발현을 예측하고, scGen(VAE + 잠재 공간 벡터 연산)과 조건부 디퓨전 모델을 비교한다.

## 데이터

Kang et al. (2018), GEO [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) batch 2.
루푸스 환자 8명의 PBMC를 IFN-β로 6시간 자극한 군(GSM2560249)과 대조군(GSM2560248).

- 저자 메타데이터에서 singlet이고 세포 종류가 붙은 세포만 사용 (24,673개)
- 검출 유전자 200개 미만 세포 제거 → 24,562개
- 총량 정규화(1e4) → log1p → 변동이 큰 유전자 2,000개

두 레인에 같은 바코드가 313개 있으며, 저자 메타데이터에서는 자극군 쪽 바코드 뒤에 `1`이 붙어 있다(`...-1` → `...-11`). 전처리 스크립트에서 같은 규칙으로 맞춘다.

원본과 전처리 결과의 md5는 [`CHECKSUMS.md5`](CHECKSUMS.md5)에 있다. 내려받은 뒤 `md5sum -c CHECKSUMS.md5`로 확인한다.

## 실험 설정

한 세포 종류의 자극 후 세포를 학습에서 빼고(held-out), 나머지로 학습한 모델이 그 세포들의 자극 후 발현을 맞히는지 본다.
세포 수가 적은 Mk(95/113개)를 뺀 7개 세포 종류에 대해 각각 반복하며, seed를 3개 쓰므로 방법마다 21 run이다.

| 방법 | 설명 |
|---|---|
| control as-is | 자극 전 세포를 그대로 답으로 사용 (하한선) |
| gene-space mean shift | 다른 세포 종류의 (자극 후 평균 − 자극 전 평균)을 유전자 공간에서 더함 |
| scGen | VAE 잠재 공간에서 자극 효과 벡터를 더한 뒤 복원 |
| 조건부 디퓨전 (유전자 공간) | 2,000개 유전자를 유전자별로 표준화한 공간에서 학습한 DDPM. 자극 전 세포에 노이즈를 t0만큼 더한 뒤 '자극'(+세포 종류) 조건으로 복원 (SDEdit, classifier-free guidance) |
| 조건부 디퓨전 (잠재 공간) | 같은 디퓨전 모델을 자체 VAE(latent 100, hidden 800, KL 5e-5)의 잠재 공간에서 학습 |
| latent mean shift | 같은 VAE의 잠재 공간에서 평균 이동 (잠재 공간의 이득이 VAE에서 오는지 디퓨전에서 오는지 가르는 대조군) |
| VAE reconstruction | 실제 자극 세포를 encode 후 decode만 한 결과. 예측이 아니라 잠재 계열이 도달할 수 있는 상한 |

디퓨전은 SDEdit의 출발점을 바꿔 가며 본다: 자극 전 세포(`ctrl`), 평균 이동 결과(`mean_shift`), scGen 예측(`scgen`).

### 평가 지표

- `r2_all`, `r2_top100`: 유전자별 평균 발현(예측 vs 실제)의 R². top100은 실제 데이터에서 자극으로 가장 크게 오른 유전자 100개(Wilcoxon)
- `mmd_top100`: top100 유전자 공간에서 예측 세포와 실제 세포 분포의 차이 (RBF 커널, 작을수록 좋음). 커널 폭은 실제 자극 세포 간 거리의 중앙값으로 정해 모든 방법에 같은 커널을 쓴다
- `var_ratio_top100`: top100 유전자별 분산 비(예측 / 실제)의 중앙값. 1보다 작으면 예측 세포들이 실제보다 비슷비슷하다는 뜻

### Hyperparameter 선택

기본값은 leave-one-cell-type-out(LOCO)이다. 각 held-out 세포 종류에 대해 나머지 6개의 평균 MMD가 가장 낮은 (t0, w)를 t0 ∈ {0.1, 0.2, 0.3, 0.4, 0.6}, w ∈ {1, 4}에서 고른다.
`12_validation_design.py`는 여기에 validation 세포 종류를 하나 더 두는 설계(leave-two-cell-types-out)로, 목표 세포 종류와 validation 세포 종류의 자극 후 세포를 모두 학습에서 빼고 validation 쪽 MMD만으로 model(seed)과 (t0, w)를 고른다.

## 실행 환경

| | 설계 리뷰까지 | 이후 (본 실험) |
|---|---|---|
| GPU | 로컬 RTX 5090 32 GB | 연구실 서버 RTX 3090 24 GB |
| OS | WSL2 Ubuntu 24.04 | Ubuntu |
| PyTorch | 2.7.0+cu128 | 2.1.2+cu118 |

`requirements.txt`는 5090 쪽 환경을 고정한 것이다. 3090에서는 드라이버에 맞춰 torch만 2.1.2+cu118로 바꿔 설치했고 나머지 버전은 같다. 실제로 각 run이 어떤 환경에서 돌았는지는 run 디렉터리의 `run_info.json`에 `device`, `torch`로 남는다.

Windows에서 직접 돌리지 않고 WSL2를 쓰는 이유는 scGen 때문이다. Windows의 애플리케이션 제어 정책이 `jaxlib`의 네이티브 DLL을 차단해 `import jax`가 실패하고, `scvi-tools`가 패키지를 불러올 때 jax를 import하므로 scGen을 쓸 수 없다. 시도한 모든 jaxlib 버전(0.4.23 / 0.4.26 / 0.4.28 / 0.4.30)이 각각 다른 DLL에서 차단되었고, conda-forge에는 Windows용 jaxlib 빌드가 없다. 리눅스 쪽 jaxlib은 이 정책의 영향을 받지 않는다. 디퓨전 스크립트는 jax를 쓰지 않아 Windows에서도 그대로 돌아간다.

프로젝트 경로는 스크립트 안에서 `Path(__file__).parents[1]`로 잡으므로, 어느 위치에 두든 그대로 실행하면 된다.

## 실행

```bash
conda activate pbl_env
pip install -r requirements.txt

# 데이터
python scripts/01_download_data.py
python scripts/02_preprocess.py

# scGen과 기준 방법 (7개 세포 종류 × 3 seed)
python scripts/run_holdout_all.py --seeds 0 1 2
python scripts/04_summarize.py

# 유전자 공간 디퓨전. 변이는 <조건>:<출발점> 형식이고 순서대로 돌린다
python scripts/run_diffusion_all.py --variants ct:ctrl noct:ctrl ct:mean_shift ct:scgen --seeds 0 1 2
python scripts/06_plot_diffusion_pilot.py      # 예비 실험 요약 (seed 0)
python scripts/07_summarize_diffusion.py       # 전체 방법 비교 표
python scripts/08_when_does_it_help.py         # 세포 종류별로 이득이 어디서 나는지

# seed 간 편차가 training에서 오는지 sampling에서 오는지 분해
python scripts/09_sampling_variability.py

# 잠재 공간 디퓨전 (VAE도 함께 학습)
python scripts/10_latent_diffusion_holdout.py --cell_type_cond
python scripts/07_summarize_diffusion.py       # 잠재 계열까지 포함해 다시 집계

# validation 세포 종류를 함께 held-out (7개 × 3 seed)
python scripts/run_validation_all.py --seeds 0 1 2
python scripts/13_summarize_validation.py

# 보고서용 그림과 최종 보고서(docx)
python scripts/11_report_figures.py
python scripts/14_final_report.py              # python-docx 필요
```

한 세포 종류만 돌려 볼 때는 각 스크립트를 직접 호출한다.

```bash
python scripts/03_scgen_holdout.py --cell_type "CD4 T" --seed 0
python scripts/05_diffusion_holdout.py --cell_type "CD4 T" --seed 0 --cell_type_cond
python scripts/05_diffusion_holdout.py --cell_type "CD4 T" --seed 0 --cell_type_cond --start mean_shift
python scripts/12_validation_design.py --cell_type "CD4 T" --seed 0
```

`run_*_all.py`는 결과가 이미 있는 run을 건너뛰므로 중간에 끊겨도 다시 실행하면 이어서 돈다(`--force`로 무시).
평가 방식을 바꾼 뒤에는 `run_holdout_all.py --eval_only`로 저장된 예측(`pred.h5ad`)에서 지표만 다시 계산할 수 있다.

## 코드 구성

- `src/evaluation.py`: 네 지표와 top 100 DEG 선정, 평균 발현 산점도. 모든 방법이 같은 커널과 같은 DEG 집합을 쓰도록 여기 한 곳에 둔다
- `src/diffusion.py`: `05_diffusion_holdout.py`를 경로로 불러오는 loader(파일 이름이 숫자로 시작해 import할 수 없다). 09·10·12는 Denoiser와 noise schedule, SDEdit 루프를 그대로 재사용한다
- `scripts/01`~`14`: 번호 순서가 곧 실행 순서다. `run_*_all.py`는 세포 종류와 seed를 돌리는 래퍼

## 결과 파일

| 경로 | 내용 |
|---|---|
| `results/tables/cell_counts.csv` | 세포 종류 × 조건별 세포 수 |
| `results/scgen/<세포종류>_seed<n>/` | scGen run의 지표(`metrics.csv`), 학습 곡선, 실행 정보 |
| `results/tables/holdout_metrics_*.csv`, `results/figures/holdout_summary.png` | scGen과 기준 방법 요약 |
| `results/diffusion/`, `results/diffusion_ct/` | 유전자 공간 디퓨전 (세포 종류 조건 없음 / 있음) |
| `results/diffusion_ct_from_mean_shift/`, `results/diffusion_ct_from_scgen/` | 평균 이동 결과 / scGen 예측에서 출발한 디퓨전 |
| `results/latent_diffusion_ct/`, `results/latent_diffusion_ct_from_mean_shift/` | 잠재 공간 디퓨전 |
| `results/tables/diffusion_metrics_{all_runs,summary,overall}.csv` | run별 / 세포 종류별 / 전체 평균 지표 |
| `results/tables/when_does_it_help.csv` | 세포 종류별 effect size와 디퓨전 refinement의 이득 |
| `results/tables/sampling_variability*.csv` | seed 간 편차의 training / sampling 분해 |
| `results/validation_design/<세포종류>_seed<n>/` | leave-two-cell-types-out run의 지표(near-zero 처리별 포함)와 학습 곡선 |
| `results/tables/validation_design_*.csv`, `results/figures/validation_design.png` | 선택 전략 비교(loco / val_hp / val_sel / oracle / worst)와 near-zero 처리 비교 |
| `results/figures/report/fig_{methods,t0_tradeoff,latent}.png` | 보고서 그림 |
| `results/figures/umap_overview.png`, `pipeline.png` | 데이터 UMAP, 실험 파이프라인 |
