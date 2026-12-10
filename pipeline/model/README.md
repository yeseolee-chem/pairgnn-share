# pairgnn — 같은 계열 두 반응의 채널별 장벽 차이를 예측하는 pair GNN

같은 계열 Φ 안의 두 반응 i, j에 대해

    y_ij = e_i − e_j ∈ R³   (strain, inter, solv; kcal/mol),    ŷ^bar_ij = Σ_c ŷ_ij,c

를 예측하는 모델 코드입니다. 모듈은 입력 → 모델 → 타깃·학습 순서로 나뉘고, 이름은 아래 수식의 기호를 따릅니다.
데이터는 D1 쌍극자 고리화 반응 8,591개, 계열 182개, 짝 277,182개입니다.

## 폴더

```
pipeline/model/
  pairgnn/
    constants.py     수식 기호 이름으로 적은 상수 (원자 29칸, 전역 182칸, grid, lr, batch, seed, …)
    channels.py      ε_i (DFT 9항) → e_i (3채널): 행렬 M
    data.py          토큰 파일 → X_i, T_i, D_i, g_i / 계열·core·fold / 짝 P / 표준화 N
    model.py         Init_θ, MP_θ^(ℓ), Read_θ, Π_θ, R
    training.py      손실 L, fit 한 번, fold 하나의 CV, 최종 네트워크
  scripts/
    train_cv.py      fold k의 CV: grid 탐색 → seed 5개 → test 짝 예측
    train_final.py   반응 8,591개 전체로 최종 네트워크 5개
    evaluate.py      CV 예측의 MAE, r, core bootstrap 95 % 구간
    predict.py       저장한 네트워크로 새 짝 예측
  tests/test_pairgnn.py   CPU 단위 테스트 (반대칭, 손실, 짝 구성, fold 분할, 표준화)
  jobs/run.slurm          GPU/CPU에서 스크립트 실행 (환경은 머리말)
  jobs/check.slurm        컴파일 + 표 재생성 확인 + 테스트 + 작은 학습
  data/                   반응·계열·core·토큰·전역 특징 표 (아래; pipeline/tables/make_tables.py가 만든다)
```

## 데이터 (`data/`)

다섯 표는 pipeline 단계 tables(`pipeline/tables/make_tables.py`)가 `upstream_data/dataset/`의 고정된 데이터셋 정의와
단계 cr2의 `labels_d1_cr2.json`으로 만든다.

| 파일 | 내용 |
|---|---|
| `reactions.csv` | 반응 8,591개: `rxn_id`, `job_id`, `core`(쌍극자/골격), `fold`(0–4, −1 = test에 들어가지 않는 core), ε_i 9항 `d1 d2 elst pauli oi disp ghost cpcm cds`, `barrier`(ΔE‡). kcal/mol, B3LYP-D3(BJ)/def2-TZVP SMD(water) |
| `families.csv` | 계열 Φ 182개의 구성원 (`family`, `rxn_id`). 계열 키 = 쌍극자/골격/series/cfg/orient/face/c3. R1 = R2 = H인 반응은 R1 계열과 R2 계열 양쪽에 들어간다(33개) |
| `cores.csv` | core 50개: `fold`, 반응 수, `val_f0 … val_f4`(fold k를 학습할 때 inner 검증 core인지) |
| `tokens.csv` | 토큰 파일 8,591개의 원자 수와 sha256 |
| `global_features.csv` | 전역 특징 182개의 이름 |

토큰 파일 `<rxn_id>.npz`는 xTB 계산의 결과물이다: `Z`, `bin`(β_u 6개), `num`(ζ_u 14개), `pos`(R‡), `edges`·`etype`(공유 1 /
형성 2), `glob`(g_i 182개). 레포의 `upstream_data/tokens/tokens_01.tar.gz`에 들어 있으며, 풀어서 그 폴더를 환경 변수
`PAIRGNN_TOKENS`로 지정한다(`pipeline/README.md` 참고). 토큰을 만든 autodE TS 탐색과 xTB 특징 계산은 다시 돌리면 결과가
같지 않으므로 이 레포에서는 다시 만들지 않는다.

## 수식 ↔ 코드

### 1 입력

| 수식 | 코드 |
|---|---|
| S_i → C_i (autodE 1.4.5 + GFN2-xTB), C_i → U_i (원자·전역 특징) | 이 패키지 밖. 결과가 토큰 파일 |
| a_u = [onehot_9(Z_u) ‖ β_u ‖ ζ_u] ∈ R²⁹ | `Reactions.onehot / flags / numeric`; 칸 순서 `constants.ELEMENTS / FLAG_COLUMNS / NUMERIC_COLUMNS` |
| t_uv (결합 없음 / 공유 / 형성) | `Reactions.edge_types` (0 / 1 / 2) |
| d_uv = √(‖R_u − R_v‖² + 10⁻¹²) | `model.distances` |
| g_i ∈ R¹⁸² | `Reactions.globals` |
| N: z-score (ζ 14칸은 학습 반응의 원자, g 182칸은 학습 반응) | `data.Scaler.fit`, `Scaler.tensors` → X_i, x^g_i |

### 2 모델

| 수식 | 코드 |
|---|---|
| h_u^(0) = SiLU(W_0 x_u + c_0) | `PairGNN.init` |
| φ(d): RBF 32개, 0–4 Å, γ = Δ_d⁻² | `model.radial_basis` |
| ξ_uv = W_t t_uv + MLP_e(φ(d_uv)) | `MessagePassing.bond_type`, `.bond_distance` |
| m_u = Σ_{v 결합} [W_o Dropout(SiLU(W_h h_v + c_h + W_e ξ_uv)) + c_o] | `MessagePassing.w_h`, `.w_e`, `.w_o` |
| h_u^(ℓ+1) = LN(h_u + MLP_u([h_u ‖ m_u])) | `MessagePassing.update`, `.norm` |
| α_u (AttentionPool), r_i = [Σ h ‖ Σ α h ‖ W_g x^g + c_g] ∈ R^{3W} | `PairGNN.attention`, `.global_linear`, `PairGNN.encode` |
| Ψ_θ: 6W → 2W → 2W → 3 (SiLU, dropout 0.1) | `PairGNN.head` |
| z_ij = ½ [Ψ(r_i ‖ r_j) − Ψ(r_j ‖ r_i)] | `PairGNN.pair` |
| ŷ_ij = s ⊙ z_ij, ŷ^bar = Σ_c ŷ_c | `model.scale_to_kcal`; 많은 짝의 예측은 `model.predict` (반응 벡터는 반응마다 한 번만 계산) |

### 3 타깃 + 학습

| 수식 | 코드 |
|---|---|
| ε_i ∈ R⁹ → e_i = M ε_i | `channels.channel_matrix`, `channels.to_channels` (`data.read_reactions`가 적용) |
| P = {(i, j) : i < j, Φ(i) = Φ(j)} | `data.within_family_pairs`, `Dataset.pairs` |
| y_ij = e_i − e_j, y^bar_ij = ΔE‡_i − ΔE‡_j | `data.pair_targets` |
| s_c, s_bar = 학습 짝 P_tr의 표준편차 | `Scaler.fit` (`target_scale`) |
| L = 1/(4\|B\|) Σ [Σ_c \|ŷ_c − y_c\|/s_c + \|ŷ^bar − y^bar\|/s_bar] | `training.loss_fn` |
| AdamW lr 10⁻³, weight decay 10⁻⁴, batch 64, dropout 0.1, patience 30 | `constants`, `training.fit` |
| core 단위 5-fold, grid L × W ∈ {4, 6} × {64, 128}, seed 20261019 + {0, …, 4}, 예측 = 5개 평균 | `training.run_fold`, `scripts/train_cv.py` |

## 결과 (core 5-fold CV, kcal/mol; 파일은 `pipeline/results/`)

| 집합 | n | strain | inter | solv | barrier |
|---|---|---|---|---|---|
| 계열 안 모든 test 짝 (MAE [95 % CI]) | 275,303 | 0.945 [0.837, 1.054] | 0.867 [0.770, 0.968] | 0.704 [0.615, 0.785] | 0.915 [0.799, 1.030] |
