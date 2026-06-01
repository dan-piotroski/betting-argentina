"""
03_treinar.py

Treina todos os modelos preditivos:
  [A] Modelo 1X2 multinomial (home_win / draw / away_win)
  [B] Modelos binarios: Over 2.5 e BTTS

Walk-forward expanding-window com calibracao Platt Scaling.

Saidas:
  data/models/modelo_final_resultado.joblib
  data/models/modelo_over_2_5.joblib
  data/models/modelo_btts.joblib
  data/features/predicoes_walk_forward.parquet
  data/features/predicoes_over_2_5.parquet
  data/features/predicoes_btts.parquet
  reports/walk_forward_folds_TIMESTAMP.csv

Uso:
  python src/03_treinar.py                              # treina todos os modelos
  python src/03_treinar.py --force                      # re-treina mesmo se atualizados
  python src/03_treinar.py --skip-binarios              # so modelo 1X2
  python src/03_treinar.py --targets-binarios over_2_5  # so Over 2.5 (alem do 1X2)

Pre-requisito: python src/02_processar.py
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
from datetime import datetime
import argparse, warnings
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.model import MultinomialCalibrado, predict_proba_binario

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR     = Path(__file__).resolve().parents[1]
FEATURES_DIR = BASE_DIR / "data" / "features"
MODELS_DIR   = BASE_DIR / "data" / "models"
REPORTS_DIR  = BASE_DIR / "reports"

DATASET_PATH = FEATURES_DIR / "dataset_modelagem.parquet"
MODEL_PATH   = MODELS_DIR / "modelo_final_resultado.joblib"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 0 = home_win, 1 = draw, 2 = away_win
RESULT_CLASSES = {0: "home_win", 1: "draw", 2: "away_win"}
CLASS_LABELS   = {0: "Mandante", 1: "Empate", 2: "Visitante"}

TARGETS_BINARIOS = {
    "over_2_5": {
        "col":       "over_2_5",
        "label":     "Over 2.5 Gols",
        "model_out": "modelo_over_2_5.joblib",
        "prob_col":  "prob_over_2_5",
    },
    "btts": {
        "col":       "btts",
        "label":     "BTTS (Ambas Marcam)",
        "model_out": "modelo_btts.joblib",
        "prob_col":  "prob_btts_yes",
    },
}

SEP  = "=" * 70
SSEP = "-" * 70


# ---------------------------------------------------------------------------
# Skip logic
# ---------------------------------------------------------------------------

def modelo_atualizado():
    if not DATASET_PATH.exists() or not MODEL_PATH.exists():
        return False
    return MODEL_PATH.stat().st_mtime >= DATASET_PATH.stat().st_mtime


def _binario_atualizado(model_out):
    mp = MODELS_DIR / model_out
    if not DATASET_PATH.exists() or not mp.exists():
        return False
    return mp.stat().st_mtime >= DATASET_PATH.stat().st_mtime


# ---------------------------------------------------------------------------
# Target multiclasse
# ---------------------------------------------------------------------------

def criar_target_multiclasse(df):
    """0 = home_win, 1 = draw, 2 = away_win. NaN se resultado desconhecido."""
    t = pd.Series(np.nan, index=df.index)
    for val, col in RESULT_CLASSES.items():
        if col in df.columns:
            t.loc[df[col].astype(float) == 1] = float(val)
    return t


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def carregar_dataset():
    df = pd.read_parquet(DATASET_PATH)
    df["start_time_utc"] = pd.to_datetime(df["start_time_utc"], errors="coerce", utc=True)
    return df.sort_values(["start_time_utc", "event_id", "team_side"]).copy()


def preparar_base_evento(df):
    home = (df[df["team_side"] == "home"].copy()
            .add_prefix("home_").rename(columns={"home_event_id": "event_id"}))
    away = (df[df["team_side"] == "away"].copy()
            .add_prefix("away_").rename(columns={"away_event_id": "event_id"}))
    base = home.merge(away, on="event_id", how="inner")

    rename = {
        "home_home_win": "home_win", "home_away_win": "away_win", "home_draw": "draw",
        "home_home_goals": "home_goals", "home_away_goals": "away_goals",
        "home_total_goals": "total_goals", "home_btts": "btts",
    }
    base = base.rename(columns=rename)
    drop_p = ["away_home_win", "away_away_win", "away_draw", "away_btts",
               "away_over_", "away_under_", "away_home_goals", "away_away_goals", "away_total_goals"]
    base = base.drop(columns=[c for c in base.columns if any(c.startswith(p) for p in drop_p)],
                     errors="ignore")
    return base


def adicionar_diferenciais(base):
    home_cols = [c for c in base.columns
                 if c.startswith("home_") and ("_rolling_mean_" in c or "_rolling_std_" in c)]
    novos = {
        f"diff_{col.replace('home_', '', 1)}": base[col] - base[f"away_{col.replace('home_', '', 1)}"]
        for col in home_cols if f"away_{col.replace('home_', '', 1)}" in base.columns
    }
    if novos:
        base = pd.concat([base, pd.DataFrame(novos, index=base.index)], axis=1)
    return base, len(novos)


def selecionar_features_rolling(base):
    return [c for c in base.columns
            if ("_rolling_mean_" in c or "_rolling_std_" in c) and "_rolling_count_" not in c]


# ---------------------------------------------------------------------------
# [A] Modelo multinomial 1X2 + calibracao Platt
# ---------------------------------------------------------------------------

def _criar_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("lr",      LogisticRegression(
            solver="lbfgs",
            max_iter=2000, class_weight=None, C=0.5, random_state=42,
        )),
    ])


def treinar_e_calibrar(X_train, y_train, feature_cols,
                       calibration_frac=0.20, k_features=20):
    n = len(X_train)
    n_cal = max(20, int(n * calibration_frac))
    n_fit = n - n_cal
    if n_fit < 30:
        return None

    X_fit, y_fit = X_train.iloc[:n_fit], y_train.iloc[:n_fit]
    X_cal, y_cal = X_train.iloc[n_fit:], y_train.iloc[n_fit:]

    if y_fit.nunique() < 2:
        return None

    col_var    = X_fit.var(axis=0, skipna=True).fillna(0)
    valid_cols = col_var[col_var > 0].index.tolist()
    if not valid_cols:
        return None

    imp = SimpleImputer(strategy="median")
    X_fit_imp_v = imp.fit_transform(X_fit[valid_cols])

    k = max(1, min(k_features, n_fit // 10, len(valid_cols)))

    sel = SelectKBest(f_classif, k=k)
    sel.fit(X_fit_imp_v, y_fit)
    selected_cols = [col for col, m in zip(valid_cols, sel.get_support()) if m]
    if not selected_cols:
        return None

    pipe = _criar_pipeline()
    pipe.fit(X_fit[selected_cols], y_fit)

    platt = None
    if len(y_cal) >= 10 and y_cal.nunique() >= 2:
        proba_cal = pipe.predict_proba(X_cal[selected_cols])
        platt = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        platt.fit(proba_cal, y_cal)

    return selected_cols, MultinomialCalibrado(pipe, platt)


def predict_proba_multiclasse(model_tuple, X):
    selected_cols, model = model_tuple
    X_sel = pd.DataFrame(
        {col: X[col] if col in X.columns else np.nan for col in selected_cols},
        index=X.index,
    )
    return model.predict_proba(X_sel)


# ---------------------------------------------------------------------------
# [B] Modelos binarios (Over 2.5, BTTS)
# ---------------------------------------------------------------------------

def _criar_pipeline_binario():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("lr",      LogisticRegression(
            solver="lbfgs", max_iter=2000,
            class_weight=None, C=0.5, random_state=42,
        )),
    ])


def treinar_binario_calibrado(X_train, y_train, feature_cols,
                               calibration_frac=0.20, k_features=20):
    n     = len(X_train)
    n_cal = max(20, int(n * calibration_frac))
    n_fit = n - n_cal
    if n_fit < 30 or y_train.nunique() < 2:
        return None

    X_fit, y_fit = X_train.iloc[:n_fit], y_train.iloc[:n_fit]
    X_cal, y_cal = X_train.iloc[n_fit:], y_train.iloc[n_fit:]

    col_var    = X_fit.var(axis=0, skipna=True).fillna(0)
    valid_cols = col_var[col_var > 0].index.tolist()
    if not valid_cols:
        return None

    imp = SimpleImputer(strategy="median")
    X_fit_imp_v = imp.fit_transform(X_fit[valid_cols])

    k = max(1, min(k_features, n_fit // 10, len(valid_cols)))

    sel = SelectKBest(f_classif, k=k)
    sel.fit(X_fit_imp_v, y_fit)
    selected_cols = [col for col, m in zip(valid_cols, sel.get_support()) if m]
    if not selected_cols:
        return None

    pipe = _criar_pipeline_binario()
    pipe.fit(X_fit[selected_cols], y_fit)

    platt = None
    if len(y_cal) >= 10 and y_cal.nunique() >= 2:
        proba_cal = pipe.predict_proba(X_cal[selected_cols])[:, 1].reshape(-1, 1)
        platt_lr  = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        platt_lr.fit(proba_cal, y_cal)
        platt = platt_lr

    return selected_cols, pipe, platt


# ---------------------------------------------------------------------------
# Walk-forward (compartilhado entre 1X2 e binarios)
# ---------------------------------------------------------------------------

def gerar_folds(base, min_treino_dias=60, janela_dias=14, stride_dias=7):
    base = base.sort_values("home_start_time_utc").copy()
    t_min = base["home_start_time_utc"].min()
    t_max = base["home_start_time_utc"].max()

    test_start = t_min + pd.Timedelta(days=min_treino_dias)
    folds, fold_num = [], 1

    while test_start < t_max:
        test_end = test_start + pd.Timedelta(days=janela_dias)
        train = base[base["home_start_time_utc"] < test_start].copy()
        test  = base[(base["home_start_time_utc"] >= test_start) &
                     (base["home_start_time_utc"] <  test_end)].copy()

        if len(train) >= 30 and len(test) >= 2:
            folds.append({
                "fold":      fold_num,
                "mes_teste": test_start.strftime("%Y-%m-%d"),
                "n_train":   len(train),
                "n_test":    len(test),
                "train":     train,
                "test":      test,
            })
            fold_num += 1

        test_start += pd.Timedelta(days=stride_dias)

    return folds


def rodar_fold(fold_info, feature_cols, k_features):
    train, test = fold_info["train"], fold_info["test"]

    y_train = criar_target_multiclasse(train).dropna()
    y_test  = criar_target_multiclasse(test).dropna()
    train   = train.loc[y_train.index]
    test    = test.loc[y_test.index]

    if len(train) < 30 or test.empty or y_train.nunique() < 2:
        return None, None, None

    model = treinar_e_calibrar(
        train[feature_cols], y_train, feature_cols, k_features=k_features
    )
    if model is None:
        return None, None, None

    proba = predict_proba_multiclasse(model, test[feature_cols])
    pred  = np.argmax(proba, axis=1)

    acc = accuracy_score(y_test, pred)
    metrics = {
        "fold": fold_info["fold"], "mes_teste": fold_info["mes_teste"],
        "n_train": len(train), "n_test": len(test),
        "accuracy": acc,
    }
    for cls_id, cls_name in RESULT_CLASSES.items():
        y_bin = (y_test == cls_id).astype(int)
        metrics[f"brier_{cls_name}"] = brier_score_loss(y_bin, proba[:, cls_id])
        try:
            metrics[f"auc_{cls_name}"] = roc_auc_score(y_bin, proba[:, cls_id])
        except Exception:
            metrics[f"auc_{cls_name}"] = np.nan

    preds_df = test[["event_id"]].copy()
    for src, dst in [
        ("home_start_time_utc", "start_time_utc"),
        ("home_odd_match_id",   "odd_match_id"),
        ("home_team_name",      "home_team_name"),
        ("away_team_name",      "away_team_name"),
    ]:
        if src in test.columns:
            preds_df[dst] = test[src].values
    preds_df["prob_home_win"] = proba[:, 0]
    preds_df["prob_draw"]     = proba[:, 1]
    preds_df["prob_away_win"] = proba[:, 2]
    preds_df["y_resultado"]   = y_test.values

    return metrics, preds_df, model[0]


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def classificar_veredito(auc_home, auc_away, n):
    if n < 10:
        return "Amostra insuficiente"
    auc_media = np.nanmean([auc_home, auc_away])
    if auc_media >= 0.62:
        return "Sinal util -- usar com cautela [OK]"
    if auc_media >= 0.55:
        return "Sinal fraco -- monitorar [!]"
    return "Proximo do aleatorio -- mais dados necessarios [!]"


def print_resumo(fold_results):
    df = pd.DataFrame(fold_results)
    print(f"\n  {'Fold':<6} {'Mes':<10} {'Acc':>6}  "
          f"{'AUC-H':>7} {'AUC-D':>7} {'AUC-A':>7}  {'N':>5}")
    print(f"  {SSEP}")
    for r in fold_results:
        auc_h = f"{r.get('auc_home_win', float('nan')):.3f}"
        auc_d = f"{r.get('auc_draw',     float('nan')):.3f}"
        auc_a = f"{r.get('auc_away_win', float('nan')):.3f}"
        print(f"  {r['fold']:<6} {r['mes_teste']:<10} {r['accuracy']:>6.1%}  "
              f"{auc_h:>7} {auc_d:>7} {auc_a:>7}  {r['n_test']:>5}")
    print(f"  {SSEP}")
    medias = df.mean(numeric_only=True)
    auc_h_med = medias.get("auc_home_win", float("nan"))
    auc_d_med = medias.get("auc_draw",     float("nan"))
    auc_a_med = medias.get("auc_away_win", float("nan"))
    print(f"  {'MEDIA':<6} {'':<10} {medias.get('accuracy', 0):>6.1%}  "
          f"{auc_h_med:>7.3f} {auc_d_med:>7.3f} {auc_a_med:>7.3f}  "
          f"{int(medias.get('n_test', 0)):>5}")
    print(f"\n  {classificar_veredito(auc_h_med, auc_a_med, medias.get('n_test', 0))}")


# ---------------------------------------------------------------------------
# Treino de binarios (Over 2.5, BTTS)
# ---------------------------------------------------------------------------

def _treinar_binarios(base, feature_cols, args):
    targets = (
        [t.strip() for t in args.targets_binarios.split(",") if t.strip() in TARGETS_BINARIOS]
        if args.targets_binarios
        else list(TARGETS_BINARIOS.keys())
    )

    for target_key in targets:
        cfg     = TARGETS_BINARIOS[target_key]
        out_mdl = MODELS_DIR / cfg["model_out"]

        print(f"\n{SEP}")
        print(f" [B] MODELO BINARIO — {cfg['label']} ({target_key})")
        print(SEP)

        if _binario_atualizado(cfg["model_out"]) and not args.force:
            mtime = datetime.fromtimestamp(out_mdl.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            print(f" Modelo atualizado (treinado em {mtime}). Use --force para retreinar.")
            continue

        # Localiza coluna target: aceita "btts" (renomeado) ou "home_over_2_5"
        target_col = cfg["col"]
        col_found  = None
        for candidate in [target_col, f"home_{target_col}"]:
            if candidate in base.columns:
                col_found = candidate
                break
        if col_found is None:
            print(f" [!] Coluna '{target_col}' nao encontrada no dataset. Pulando.")
            continue

        base_bin = base.copy()
        base_bin["y"] = base_bin[col_found].astype(float)
        base_bin = base_bin.dropna(subset=["y", "home_start_time_utc"])

        y_dist = base_bin["y"].value_counts()
        print(f" Dataset: {len(base_bin)} jogos | positivos: {int(y_dist.get(1, 0))} ({y_dist.get(1, 0)/len(base_bin):.1%})")

        folds = gerar_folds(base_bin,
                             min_treino_dias=args.min_treino_dias,
                             janela_dias=args.janela_dias,
                             stride_dias=args.stride_dias)
        if not folds:
            print(" Dados insuficientes para walk-forward.")
            continue

        fold_results, preds_frames = [], []
        for fold_info in folds:
            train, test = fold_info["train"], fold_info["test"]
            y_tr = train["y"].dropna()
            y_te = test["y"].dropna()
            train, test = train.loc[y_tr.index], test.loc[y_te.index]
            if len(train) < 30 or test.empty or y_tr.nunique() < 2:
                continue
            model = treinar_binario_calibrado(
                train[feature_cols], y_tr, feature_cols, k_features=args.n_features)
            if model is None:
                continue
            p = predict_proba_binario(model, test[feature_cols])
            metrics = {
                "fold": fold_info["fold"], "mes_teste": fold_info["mes_teste"],
                "n_train": len(train), "n_test": len(test),
                "brier": brier_score_loss(y_te, p),
            }
            try:
                metrics["auc"] = roc_auc_score(y_te, p)
            except Exception:
                metrics["auc"] = np.nan
            fold_results.append(metrics)

            pf = test[["event_id"]].copy()
            if "home_start_time_utc" in test.columns:
                pf["start_time_utc"] = test["home_start_time_utc"].values
            pf[cfg["prob_col"]] = p
            pf["y"]             = y_te.values
            preds_frames.append(pf)

        if fold_results:
            df_res = pd.DataFrame(fold_results)
            print(f"\n Walk-forward: {len(df_res)} folds")
            print(f" AUC media  : {df_res['auc'].mean():.3f}")
            print(f" Brier medio: {df_res['brier'].mean():.4f}")
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            df_res.to_csv(REPORTS_DIR / f"wf_{target_key}_{ts}.csv", sep=";", index=False)

        if preds_frames:
            pd.concat(preds_frames, ignore_index=True).to_parquet(
                FEATURES_DIR / f"predicoes_{target_key}.parquet", index=False)
            print(f" Predicoes out-of-fold: predicoes_{target_key}.parquet")

        # Modelo de producao
        y_all  = base_bin["y"].dropna()
        base_a = base_bin.loc[y_all.index].sort_values("home_start_time_utc")
        y_all  = y_all.loc[base_a.index]
        if len(base_a) < 50:
            print(" [!] Dados insuficientes para modelo de producao.")
            continue
        model_final = treinar_binario_calibrado(
            base_a[feature_cols], y_all, feature_cols, k_features=args.n_features)
        if model_final is None:
            print(" [X] Falha ao treinar modelo final.")
            continue
        joblib.dump(model_final, out_mdl)
        print(f" [OK] Modelo salvo: {out_mdl.name}  ({int(y_all.sum())} positivos, {y_all.mean():.1%})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-features",       type=int, default=20)
    parser.add_argument("--min-treino-dias",  type=int, default=60)
    parser.add_argument("--janela-dias",      type=int, default=14)
    parser.add_argument("--stride-dias",      type=int, default=7)
    parser.add_argument("--skip-binarios",    action="store_true",
                        help="Treina apenas o modelo 1X2, pula Over/BTTS")
    parser.add_argument("--targets-binarios", default=None,
                        help="Subset de binarios a treinar: over_2_5,btts (default: todos)")
    parser.add_argument("--force", action="store_true",
                        help="Re-treina todos os modelos mesmo se atualizados")
    args = parser.parse_args()

    print(SEP)
    print(" 03_TREINAR — Modelos 1X2 + Binarios")
    print(SEP)

    if not DATASET_PATH.exists():
        print(f"\n [ERRO] {DATASET_PATH.name} nao encontrado. Execute 02_processar.py.")
        return

    # Carrega e prepara base (compartilhada entre 1X2 e binarios)
    df   = carregar_dataset()
    base = preparar_base_evento(df)
    base, n_diff = adicionar_diferenciais(base)

    print(f" Dataset total : {df.shape[0]} linhas | {df.shape[1]} colunas")
    print(f" Base evento   : {base.shape[0]} jogos  | {base.shape[1]} colunas")
    print(f" Features diff : {n_diff}")

    if "home_start_time_utc" not in base.columns:
        raise RuntimeError("Coluna 'home_start_time_utc' ausente. Execute 02_processar.py.")

    feature_cols = selecionar_features_rolling(base)
    print(f" Features total: {len(feature_cols)}")

    # ------------------------------------------------------------------ [A]
    print(f"\n{SEP}")
    print(" [A] MODELO 1X2 MULTINOMIAL")
    print(SEP)

    if modelo_atualizado() and not args.force:
        dt = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f" Modelo atualizado (treinado em {dt}). Use --force para retreinar.")
    else:
        print(f" Janela teste : {args.janela_dias} dias | stride: {args.stride_dias} dias")
        print(f" Min treino   : {args.min_treino_dias} dias | N features max: {args.n_features}")

        folds = gerar_folds(base,
                            min_treino_dias=args.min_treino_dias,
                            janela_dias=args.janela_dias,
                            stride_dias=args.stride_dias)
        if not folds:
            print(f" Dados insuficientes para walk-forward.")
        else:
            meses = sorted({f["mes_teste"] for f in folds})
            print(f" Folds: {len(folds)}  ({meses[0]} -> {meses[-1]})")

            fold_results, preds_frames, last_features = [], [], None
            for fold_info in folds:
                metrics, preds, sel_cols = rodar_fold(fold_info, feature_cols, args.n_features)
                if metrics is None:
                    continue
                fold_results.append(metrics)
                preds_frames.append(preds)
                if sel_cols:
                    last_features = sel_cols

            if fold_results:
                print_resumo(fold_results)
                if last_features:
                    print(f"\n  Top features (ultimo fold, k={len(last_features)}):")
                    for i, f in enumerate(last_features[:10], 1):
                        print(f"    {i:>2}. {f}")
                if preds_frames:
                    preds_all = pd.concat(preds_frames, ignore_index=True)
                    preds_all.to_parquet(FEATURES_DIR / "predicoes_walk_forward.parquet", index=False)
                    print(f"\n Predicoes out-of-fold: {len(preds_all)} eventos")
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                pd.DataFrame(fold_results).to_csv(
                    REPORTS_DIR / f"walk_forward_folds_{ts}.csv", sep=";", index=False)

            # Modelo de producao 1X2
            y_all    = criar_target_multiclasse(base).dropna()
            base_all = base.loc[y_all.index].sort_values("home_start_time_utc")
            y_all    = y_all.loc[base_all.index]
            if len(base_all) >= 50 and y_all.nunique() >= 3:
                model_final = treinar_e_calibrar(
                    base_all[feature_cols], y_all, feature_cols, k_features=args.n_features)
                if model_final:
                    joblib.dump(model_final, MODEL_PATH)
                    print(f"\n [OK] {len(model_final[0])} features -> {MODEL_PATH.name}")
                    for cls_id, cls_name in RESULT_CLASSES.items():
                        n_cls = (y_all == cls_id).sum()
                        print(f"   {cls_name:<12}: {n_cls:>4} ({n_cls/len(y_all):.1%})")

    # ------------------------------------------------------------------ [B]
    if not args.skip_binarios:
        _treinar_binarios(base, feature_cols, args)

    print(f"\n{SEP}")
    print(" Proximo passo: python src/04_sinais.py")
    print(SEP)


if __name__ == "__main__":
    main()
