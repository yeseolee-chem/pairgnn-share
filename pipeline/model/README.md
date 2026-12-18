# pipeline/model: pair GNN for the per-channel barrier difference of two reactions of one family

For two reactions i, j of the same family Φ the model predicts

    y_ij = e_i − e_j ∈ R³   (strain, inter, solv; kcal/mol),    ŷ^bar_ij = Σ_c ŷ_ij,c

The modules follow the order inputs → model → targets and training, and the names in the code follow the symbols of
the equations below. The data are 8,591 dipolar cycloadditions of the dataset in 182 families with 277,182
within-family pairs.

## Layout

```
pipeline/model/
  pairgnn/
    constants.py     constants named after the symbols (token layout, the 25 atom columns and 138 global features the
                     model reads, grid, lr, batch, seed, …)
    channels.py      ε_i (nine DFT terms) → e_i (three channels): the matrix M
    data.py          token files → X_i, T_i, D_i, g_i / families, cores, folds / pairs P / standardisation N
    model.py         Init_θ, MP_θ^(ℓ), Read_θ, Π_θ, R
    training.py      loss L, one fit, the cross-validation of one fold, the final networks
  scripts/
    train_cv.py      CV of fold k: grid search → five seeds → predictions of the test pairs
    train_final.py   five final networks trained on all 8,591 reactions
    evaluate.py      MAE, Pearson r and core-bootstrap 95 % interval of the CV predictions
    predict.py       predictions for new pairs with saved networks
    table_facts.py   pair counts and closure errors computed from the tables only
  tests/test_pairgnn.py   CPU unit tests on synthetic inputs (antisymmetry, shapes and fast prediction, padding, loss,
                          epoch batches, pairs, fold split, channels, standardisation, choice of the final setting,
                          bond indicator, input widths)
  jobs/run.slurm          runs scripts of this package on a GPU or CPU node (environment in the header)
  jobs/check.slurm        compile + table rebuild check + unit tests + a tiny training run and its scores
  requirements.txt        Python packages of the pairgnn environment (full list: pipeline/envs/pairgnn.txt)
  data/                   reaction, family, core, token and global-feature tables (below; written by
                          pipeline/tables/make_tables.py)
  logs/                   Slurm logs of the jobs (ignored by git)
```

## Data (`data/`)

The pipeline stage tables (`pipeline/tables/make_tables.py`) writes the five tables from the fixed dataset definition in
`upstream_data/dataset/` (8,594 reactions) and `labels_d1_cr2.json` of stage references. A forming-bond QC leaves out
three reactions whose label TS is a dissociated complex (see `pipeline/tables/README.md`).

| file | content |
|---|---|
| `reactions.csv` | 8,591 reactions: `rxn_id`, `job_id`, `core` (dipole/skeleton), `fold` (0–4; −1 = a core that is never a test core), the nine terms of ε_i `d1 d2 elst pauli oi disp ghost cpcm cds` and `barrier` (ΔE‡). `d1`, `d2` = distortion energy of fragment A (the dipole) and of fragment B (the dipolarophile); elst, pauli, oi, disp = EDA terms; ghost = separate-fragment interaction minus the EDA bonding energy (BSSE shift); cpcm, cds = electrostatic / non-electrostatic SMD solvation change. kcal/mol, B3LYP-D3(BJ)/def2-TZVP, SMD(water) |
| `families.csv` | members of the 182 families Φ (`family`, `rxn_id`). Family key = `dipole/skeleton/series/cfg/orient/face/c3` (a field is empty where it does not apply). The unsubstituted reaction of a core (R1 = R2 = H) is the H member of several of its families (families that differ only in series, cfg, orient or c3), so 33 reactions are listed in more than one family (up to six) |
| `cores.csv` | the 50 cores: `core`, `fold`, `n_reactions`, `val_f0 … val_f4` (True when the core is an inner-validation core while fold k is the test fold) |
| `tokens.csv` | `rxn_id`, `n_atoms` and sha256 of the 8,591 token files |
| `global_features.csv` | `k`, `name`, `block` of the 182 global features of the token files |

A token file `<rxn_id>.npz` is the result of the xTB calculations: `Z`, `bin` (β_u, 6 flags), `num` (14 numeric atom
columns), `pos` (R‡, Å), `edges` and `etype` (covalent 1 / forming 2), `glob` (182 global features). The token files
are in `upstream_data/tokens/tokens_01.tar.gz`; unpack them and set `PAIRGNN_TOKENS` to that folder (see
`pipeline/README.md`). The autodE TS search and the xTB feature calculation that produced the tokens (stages 4–5 of
`dataset_generation/README.md`) do not give identical results when they are run again, so the pipeline uses the tokens
as fixed inputs and does not rebuild them.

## Inputs the model reads

The token files keep every value; `constants.py` selects the inputs the model reads, so that no value enters the
network twice. The model reads 10 of the 14 numeric atom columns and 138 of the 182 global features, and of the two
bond codes only whether two atoms are bonded.

**Global features that are an exact linear combination of other global features or constant (9, removed).**

| k | name | equals |
|---|---|---|
| 45 | `xtb_sum_distortion_kcal` | `xtb_dist_dipole_kcal` + `xtb_dist_dipolarophile_kcal` |
| 46 | `xtb_interaction_kcal` | `xtb_e_barrier_kcal` − `xtb_dist_dipole_kcal` − `xtb_dist_dipolarophile_kcal` |
| 57 | `b_axc` | `xtb_interaction` − `b_pauli` − `b_oi` − `b_elst_scc` − `b_disp_d4` − `b_cpcm` − `b_cds` |
| 65 | `dmu_complexation` | `mu_ts` − `mu_dip` − `mu_dph` |
| 66 | `is_charged` | constant 0 |
| 78 | `mo_oi_tot` | `mo_oi_AB` + `mo_oi_BA` |
| 88 | `eps_L_dA` | `eps_H_dA` + `gap_dip` |
| 90 | `eps_L_dB` | `eps_H_dB` + `gap_dph` |
| 163 | `gedt` | `b_ct` |

**Global features that repeat an input of the atom or bond path (35, removed).** The five reaction-centre atoms
(dip_a, dip_mid, dip_b, dph_a, dph_b; `bin` columns 1–5) carry their Mulliken charges and Wiberg valences as atom
features, and the five TS distances between them are the lengths d_uv of token bonds. Over the 8,591 reactions the
charges and valences are equal and the distances differ by at most 8.9e-16 Å.

| k | names | atom or bond input |
|---|---|---|
| 5, 6 | `dist_TS_dip_ab`, `dist_TS_dip_bc` | covalent bonds (dip_a, dip_mid), (dip_mid, dip_b) |
| 8 | `dist_TS_dph_ab` | covalent bond (dph_a, dph_b) |
| 9, 10 | `dist_TS_form_ad`, `dist_TS_form_be` | forming bonds (dip_a, dph_a), (dip_b, dph_b) |
| 12–16 | `mulliken_R_dip_0..2`, `mulliken_R_dph_0..1` | q_rel |
| 17–21 | `mulliken_TSdip_0..2`, `mulliken_TSdph_0..1` | q_frag |
| 22–26 | `mulliken_TS_0..4` | q_TS |
| 27–31 | `wbo_valence_R_dip_0..2`, `wbo_valence_R_dph_0..1` | v_rel |
| 32–36 | `wbo_valence_TSdip_0..2`, `wbo_valence_TSdph_0..1` | v_frag |
| 37–41 | `wbo_valence_TS_0..4` | v_TS |

**Numeric atom columns that are the difference of two others (4, removed).** `dq_dist` = q_frag − q_rel, `dq_int` =
q_TS − q_frag, `dv_dist` = v_frag − v_rel, `dv_int` = v_TS − v_frag (equal on all 299,005 atoms). The 10 columns read
are `bond_dist, q_rel, q_frag, q_TS, v_rel, v_frag, v_TS, mu_abs, f_plus, f_minus`.

**Not removed.** `dist_TS_dip_ac` and `dist_TS_diag_ae` (distances between atoms that are not bonded, so not a model
input otherwise); `b_ct` (a sum over atoms, not one atom input); the Fukui indices of the reactant fragments `fk_*`
(the token columns f_plus, f_minus are TS values); `alpha_*`; `dist_R_*`; the element one-hot columns (they sum to 1
like the bias, the usual encoding); v_rel, v_frag, v_TS (not an exact combination of other columns).

## Equations and code

### 1 Inputs

| equation | code |
|---|---|
| S_i → C_i (autodE 1.4.5 TS search with GFN2-xTB), C_i → U_i (atom and global features) | outside this package; the result is the token file |
| a_u = [onehot_9(Z_u) ‖ β_u ‖ ζ_u] ∈ R²⁵ (ζ_u: 10 numeric columns) | `Reactions.onehot / flags / numeric`; column order `constants.ELEMENTS / FLAG_COLUMNS / NUMERIC_COLUMNS`; `constants.NUMERIC_KEEP` selects the 10 of the 14 token columns |
| t_uv ∈ {0, 1}: 1 for a covalent or a forming bond (token `etype` 1 or 2), else 0 | `Reactions.bonds` |
| d_uv = √(‖R_u − R_v‖² + 10⁻¹²) | `model.distances` |
| g_i ∈ R¹³⁸ | `Reactions.globals`; `constants.GLOBAL_KEEP` selects the 138 of the 182 token features |
| N: z-scores (the 10 columns of ζ over the atoms of the training reactions, the 138 columns of g over the training reactions; a constant column is centred only) | `data.Scaler.fit`, `Scaler.tensors` → X_i, x^g_i |

### 2 Model

| equation | code |
|---|---|
| h_u^(0) = SiLU(W_0 x_u + c_0) | `PairGNN.init` |
| φ(d): 32 Gaussian radial basis functions on 0–4 Å, γ = Δ_d⁻² | `model.radial_basis` |
| ξ_uv = MLP_e(φ(d_uv)) | `MessagePassing.bond_distance` |
| m_u = Σ_{v: t_uv = 1} [W_o Dropout(SiLU(W_h h_v + c_h + W_e ξ_uv)) + c_o] | `MessagePassing.w_h`, `.w_e`, `.w_o` |
| h_u^(ℓ+1) = LN(h_u + MLP_u([h_u ‖ m_u])) | `MessagePassing.update`, `.norm` |
| α_u (attention pooling), r_i = [Σ h ‖ Σ α h ‖ W_g x^g + c_g] ∈ R^{3W} | `PairGNN.attention`, `.global_linear`, `PairGNN.encode` |
| Ψ_θ: 6W → 2W → 2W → 3 (SiLU, dropout 0.1) | `PairGNN.head` |
| z_ij = ½ [Ψ(r_i ‖ r_j) − Ψ(r_j ‖ r_i)] | `PairGNN.pair` |
| ŷ_ij = s ⊙ z_ij, ŷ^bar = Σ_c ŷ_c | `model.scale_to_kcal`; predictions for many pairs with `model.predict` (each reaction vector is computed once) |

t_uv only selects the pairs that exchange messages; the type of the bond (covalent or forming) is not a model input.

### 3 Targets and training

| equation | code |
|---|---|
| ε_i ∈ R⁹ → e_i = M ε_i | `channels.channel_matrix`, `channels.to_channels` (applied by `data.read_reactions`) |
| P = {(i, j) : i < j, i and j in a common family}; a pair reachable through two families counts once | `data.within_family_pairs`, `Dataset.pairs` |
| y_ij = e_i − e_j, y^bar_ij = ΔE‡_i − ΔE‡_j | `data.pair_targets` |
| s_c, s_bar = standard deviation over the training pairs P_tr (the targets are scaled, not centred) | `Scaler.fit` (`target_scale`) |
| L = 1/(4\|B\|) Σ [Σ_c \|ŷ_c − y_c\|/s_c + \|ŷ^bar − y^bar\|/s_bar] | `training.loss_fn` |
| AdamW lr 10⁻³, weight decay 10⁻⁴, batch 64, dropout 0.1, patience 30; cosine learning-rate schedule over 300 epochs; one epoch draws as many training pairs as there are training reactions | `constants`, `training.fit`, `training.epoch_batches` |
| core 5-fold CV: grid L × W ∈ {4, 6} × {64, 128} on the inner split with early stopping; the chosen cell is retrained, for the best epoch count of its tuning run, on all training reactions of the fold with seeds `SEED` + {0, …, 4}; prediction = mean of the five networks | `training.run_fold`, `scripts/train_cv.py` |
| final setting: the cell most folds chose (ties: lower mean tuning error, then grid order) and the median best epoch; five seeds on all reactions | `training.choose_final_setting`, `training.train_final`, `scripts/train_final.py` |
| z_ji = −z_ij and z_ii = 0 (exact in eval mode) re-checked after every fit on all training reactions (200 random pairs, tolerance 10⁻⁴ kcal/mol) | `training.antisymmetry` |

## Jobs

Submit from the repository root. `jobs/run.slurm <script.py> <args>` runs scripts of this package; several commands can
be chained with `:::`. `jobs/check.slurm` compiles every file, rebuilds the tables in memory with
`pipeline/tables/make_tables.py --check` (the arguments of `check.slurm` go to that call), runs the unit tests, a tiny
training run (`train_cv.py --smoke`) and its scores. The headers of both jobs hold the environment and folder locations
as `/path/to/work` placeholders to adapt. The full command sequence is in `pipeline/README.md`.

## Limitations

- φ covers 0–4 Å. Of the 17,182 forming bonds of the 8,591 reactions, 53 (in 53 reactions) are longer than 4 Å (the
  longest 4.395 Å, where the largest of the 32 Gaussians is 8.6e-5), so for these bonds ξ_uv carries almost no length
  information.

## Results (core 5-fold CV, kcal/mol; files in `pipeline/results/`)

| pair set | n | strain | inter | solv | barrier |
|---|---|---|---|---|---|
| every within-family test pair (MAE [95 % CI]) | 275,303 | 0.942 [0.841, 1.042] | 0.864 [0.765, 0.963] | 0.711 [0.619, 0.795] | 0.904 [0.793, 1.011] |

The interval comes from 2,000 resamples of the 44 test cores (`scripts/evaluate.py`; `n_cores` in
`pipeline/results/model_cv/metrics.csv`). The final
networks (`pipeline/results/model_final/`) use L = 6, W = 64 and 97 epochs (`final.json`).
