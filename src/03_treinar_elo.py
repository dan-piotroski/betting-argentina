"""
03_treinar_elo.py

Treina modelo 1X2 com diff_lineup_rating como feature adicional.

Para cada evento no dataset, calcula a media de rolling_rating_5 dos
titulares (substitute=False) de cada equipe e usa a diferenca como
feature extra (home_lineup_elo - away_lineup_elo).

O rolling_rating_5 ja foi calculado com shift(1) em 06_elo_jogadores.py,
entao nao ha leakage: o rating do jogo corrente nunca entra na previsao.

Saida:
  data/models/modelo_elo.joblib
  data/features/predicoes_elo_walk_forward.parquet
  reports/walk_forward_elo_TIMESTAMP.csv

Uso:
  python src\\03_treinar_elo.py
  python src\\03_treinar_elo.py --force

Pre-requisito: python src\\06_elo_jogadores.py
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
from datetime import datetime
import argparse, warnings, importlib.util
import pandas as pd
import numpy as np
import joblib

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR     = Path(__file__).resolve().parents[1]
FEATURES_DIR = BASE_DIR / "data" / "features"
MODELS_DIR   = BASE_DIR / "data" / "models"
REPORTS_DIR  = BASE_DIR / "reports"

ELO_PATH       = FEATURES_DIR / "elo_jogadores.parquet"
DATASET_PATH   = FEATURES_DIR / "dataset_modelagem.parquet"
MODEL_ELO_PATH = MODELS_DIR   / "modelo_elo.joblib"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEP  = "=" * 70
SSEP = "-" * 70

# ---------------------------------------------------------------------------
# Importa funcoes compartilhadas de 03_treinar.py via importlib
# (o arquivo comeca com um digito, entao nao pode ser importado com 'import')
# ---------------------------------------------------------------------------

_spec = importlib.util.spec_from_file_location(
    "treinar_base", Path(__file__).resolve().parent / "03_treinar.py")
_tb = importlib.util.module_from_spec(_spec)
sys.modules["treinar_base"] = _tb
_spec.loader.exec_module(_tb)

carregar_dataset            = _tb.carregar_dataset
preparar_base_evento        = _tb.preparar_base_evento
adicionar_diferenciais      = _tb.adicionar_diferenciais
selecionar_features_rolling = _tb.selecionar_features_rolling
gerar_folds                 = _tb.gerar_folds
rodar_fold                  = _tb.rodar_fold
treinar_e_calibrar          = _tb.treinar_e_calibrar
predict_proba_multiclasse   = _tb.predict_proba_multiclasse
criar_target_multiclasse    = _tb.criar_target_multiclasse
print_resumo                = _tb.print_resumo
RESULT_CLASSES              = _tb.RESULT_CLASSES


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _modelo_atualizado():
    if not MODEL_ELO_PATH.exists() or not DATASET_PATH.exists() or not ELO_PATH.exists():
        return False
    return MODEL_ELO_PATH.stat().st_mtime >= max(
        DATASET_PATH.stat().st_mtime, ELO_PATH.stat().st_mtime)


# ---------------------------------------------------------------------------
# ELO por evento
# ---------------------------------------------------------------------------

def calcular_elo_por_evento(df_elo):
    """
    Para cada event_id, retorna a media de rolling_rating_5 dos titulares
    de cada equipe.

    Retorna DataFrame: event_id, home_lineup_elo, away_lineup_elo, diff_lineup_rating
    """
    starters = df_elo[
        ~df_elo["substitute"] & df_elo["rolling_rating_5"].notna()
    ].copy()

    grp = starters.groupby(["event_id", "team_side"])["rolling_rating_5"].mean()
    grp = grp.reset_index()

    home_elo = (grp[grp["team_side"] == "home"][["event_id", "rolling_rating_5"]]
                .rename(columns={"rolling_rating_5": "home_lineup_elo"}))
    away_elo = (grp[grp["team_side"] == "away"][["event_id", "rolling_rating_5"]]
                .rename(columns={"rolling_rating_5": "away_lineup_elo"}))

    elo_evt = home_elo.merge(away_elo, on="event_id", how="inner")
    elo_evt["diff_lineup_rating"] = elo_evt["home_lineup_elo"] - elo_evt["away_lineup_elo"]
    return elo_evt


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-features",      type=int, default=20)
    parser.add_argument("--min-treino-dias", type=int, default=365)
    parser.add_argument("--janela-dias",     type=int, default=14)
    parser.add_argument("--stride-dias",     type=int, default=7)
    parser.add_argument("--force",           action="store_true",
                        help="Re-treina mesmo se modelo esta atualizado")
    args = parser.parse_args()

    print(SEP)
    print(" 03_TREINAR_ELO — Modelo 1X2 com Rating de Escalacao")
    print(SEP)

    if not DATASET_PATH.exists():
        print(f"\n [ERRO] {DATASET_PATH.name} nao encontrado. Execute 02_processar.py.")
        return

    if not ELO_PATH.exists():
        print(f"\n [ERRO] {ELO_PATH.name} nao encontrado. Execute 06_elo_jogadores.py.")
        return

    if _modelo_atualizado() and not args.force:
        dt = datetime.fromtimestamp(MODEL_ELO_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f" Modelo atualizado (treinado em {dt}). Use --force para retreinar.")
        return

    # Carrega e prepara dataset base
    df   = carregar_dataset()
    base = preparar_base_evento(df)
    base, n_diff = adicionar_diferenciais(base)

    # Carrega ELO e calcula diff por evento
    print(f"\n[1] Carregando ELO de jogadores...")
    df_elo = pd.read_parquet(ELO_PATH)
    df_elo["event_id"] = pd.to_numeric(df_elo["event_id"], errors="coerce")

    print(f"  {len(df_elo)} linhas | {df_elo['player_id'].nunique()} jogadores | "
          f"{df_elo['event_id'].nunique()} eventos")

    elo_evt = calcular_elo_por_evento(df_elo)
    elo_evt["event_id"] = pd.to_numeric(elo_evt["event_id"], errors="coerce")
    print(f"  {len(elo_evt)} eventos com diff_lineup_rating calculado")

    # Merge diff no base
    base = base.merge(elo_evt[["event_id", "diff_lineup_rating"]], on="event_id", how="left")
    n_total = len(base)
    cobertura = base["diff_lineup_rating"].notna().mean()
    print(f"  Cobertura diff_lineup_rating: {cobertura:.1%} dos jogos")

    # Usa apenas jogos COM diff_lineup_rating: treinar com NaN imputado introduz
    # ruido puro para este feature e dilui o sinal. Jogos sem rating (ex: 2022,
    # ou anos futuros se a API apagar dados antigos) sao excluidos aqui.
    base = base[base["diff_lineup_rating"].notna()].copy()
    print(f"  Filtrado para jogos com ELO: {len(base)} de {n_total} "
          f"({len(base)/n_total:.1%})")

    if "home_start_time_utc" not in base.columns:
        raise RuntimeError("Coluna 'home_start_time_utc' ausente. Execute 02_processar.py.")

    print(f"\n Dataset ELO: {base.shape[0]} jogos | {n_diff} features diff")

    feature_cols = selecionar_features_rolling(base)
    feature_cols = feature_cols + ["diff_lineup_rating"]
    print(f" Features total (c/ ELO): {len(feature_cols)}")

    # Walk-forward
    print(f"\n[2] Walk-forward expanding-window...")
    print(f"  Janela teste : {args.janela_dias} dias | stride: {args.stride_dias} dias")
    print(f"  Min treino   : {args.min_treino_dias} dias | N features max: {args.n_features}")

    folds = gerar_folds(base,
                        min_treino_dias=args.min_treino_dias,
                        janela_dias=args.janela_dias,
                        stride_dias=args.stride_dias)
    if not folds:
        print("  Dados insuficientes para walk-forward.")
        return

    meses = sorted({f["mes_teste"] for f in folds})
    print(f"  Folds: {len(folds)}  ({meses[0]} -> {meses[-1]})")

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
            elo_in = "diff_lineup_rating" in last_features
            print(f"\n  diff_lineup_rating: {'incluida' if elo_in else 'NAO incluida'} no ultimo fold")
            print(f"  Top features (k={len(last_features)}):")
            for i, f in enumerate(last_features[:10], 1):
                print(f"    {i:>2}. {f}")
        if preds_frames:
            preds_all = pd.concat(preds_frames, ignore_index=True)
            preds_all.to_parquet(FEATURES_DIR / "predicoes_elo_walk_forward.parquet", index=False)
            print(f"\n  Predicoes out-of-fold: {len(preds_all)} eventos")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        pd.DataFrame(fold_results).to_csv(
            REPORTS_DIR / f"walk_forward_elo_{ts}.csv", sep=";", index=False)

    # Modelo de producao
    print(f"\n[3] Treinando modelo de producao (todos os dados)...")
    y_all    = criar_target_multiclasse(base).dropna()
    base_all = base.loc[y_all.index].sort_values("home_start_time_utc")
    y_all    = y_all.loc[base_all.index]

    if len(base_all) < 50 or y_all.nunique() < 3:
        print("  [!] Dados insuficientes para modelo de producao.")
        return

    model_final = treinar_e_calibrar(
        base_all[feature_cols], y_all, feature_cols, k_features=args.n_features)
    if model_final is None:
        print("  [X] Falha ao treinar modelo final.")
        return

    joblib.dump(model_final, MODEL_ELO_PATH)
    print(f"  [OK] {len(model_final[0])} features -> {MODEL_ELO_PATH.name}")
    for cls_id, cls_name in RESULT_CLASSES.items():
        n_cls = (y_all == cls_id).sum()
        print(f"   {cls_name:<12}: {n_cls:>4} ({n_cls/len(y_all):.1%})")

    print(f"\n{SEP}")
    print(" Arquivos gerados:")
    print(f"   {MODEL_ELO_PATH.name}")
    print(f"   predicoes_elo_walk_forward.parquet")
    print(f"\n Proximo passo: python src\\04_sinais.py  (ou radar_lineups.py)")
    print(SEP)


if __name__ == "__main__":
    main()
