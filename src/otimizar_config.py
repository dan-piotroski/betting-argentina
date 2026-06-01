"""
otimizar_config.py — Grid search sobre ev_threshold, kelly_fraction, max_stake_pct.

Carrega as predicoes out-of-fold (predicoes_walk_forward.parquet) e as odds
historicas (sinais_ev.csv), simula o bankroll para cada combinacao de parametros
e reporta as melhores configuracoes.

Metricas disponíveis:
  sharpe  — Retorno medio / desvio padrao por aposta (melhor trade-off risco/retorno)
  cagr    — Taxa de crescimento anual composta (maximiza crescimento absoluto)
  calmar  — CAGR / max_drawdown (controla drawdown)
  roi     — ROI total flat (mais simples, ignora risco)

Uso:
  python src/otimizar_config.py
  python src/otimizar_config.py --metric calmar --top 30
  python src/otimizar_config.py --metric sharpe --ev-min 0.05 --ev-max 0.50

Pre-requisito: python src/04_sinais.py --backtesting
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
from datetime import datetime
from itertools import product
import argparse
import pandas as pd
import numpy as np

BASE_DIR  = Path(__file__).resolve().parents[1]
FEAT_DIR  = BASE_DIR / "data" / "features"
SINAIS    = FEAT_DIR / "sinais_ev.csv"
REPORTS   = BASE_DIR / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.mercados import MERCADOS_CONFIG, resultado_mercado, RESULTADO_MAP

SEP = "=" * 70


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ev(prob, odd):
    try:
        if pd.isna(prob) or pd.isna(odd) or odd <= 1.0 or prob <= 0:
            return np.nan
        return float(prob * odd - 1.0)
    except Exception:
        return np.nan


def _kelly(prob, odd, fraction, max_pct):
    try:
        if pd.isna(prob) or pd.isna(odd) or odd <= 1.0 or prob <= 0:
            return 0.0
        b = odd - 1.0
        k = max(0.0, (prob * b - (1 - prob)) / b) * fraction
        return min(k, max_pct)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Simulador
# ---------------------------------------------------------------------------

def simular(apostas_df, kelly_fraction, max_stake_pct, ev_threshold,
            exclusivo, init=1000.0):
    """
    Simula bankroll flat e Kelly para uma configuracao de parametros.
    apostas_df deve ter: mercado, odd, resultado (True/False/None), ev, prob,
                         y_resultado, odd_match_id_ou_event_id, start_time.
    """
    # Recalcula kelly com os novos parametros
    ap = apostas_df.copy()
    ap["kelly"] = ap.apply(
        lambda r: _kelly(r["prob"], r["odd"], kelly_fraction, max_stake_pct), axis=1)
    ap["ev"]    = ap.apply(lambda r: _ev(r["prob"], r["odd"]), axis=1)

    # Filtro EV threshold
    ap = ap[ap["ev"].fillna(-1) >= ev_threshold].copy()

    if exclusivo and "game_id" in ap.columns:
        # Mantém apenas o mercado com maior EV por jogo
        ap = (ap.sort_values("ev", ascending=False)
                .drop_duplicates(subset=["game_id"], keep="first")
                .sort_values("start_time"))

    ap = ap.reset_index(drop=True)
    if ap.empty:
        return {"n_bets": 0, "roi_flat": np.nan, "sharpe": np.nan,
                "calmar": np.nan, "cagr": np.nan, "max_dd_flat": np.nan,
                "max_dd_kelly": np.nan, "roi_kelly": np.nan}

    # Simula flat bet (stake fixo = 2% do initial, capped ao bankroll restante)
    flat_stake = init * 0.02   # fixo em 2% do inicial para comparação justa
    flat_br = init
    flat_pico = init
    flat_dd = 0.0
    returns_flat = []
    for _, row in ap.iterrows():
        r = row["resultado"]
        if r is None:
            returns_flat.append(0.0)
            continue
        if flat_br <= 0:
            returns_flat.append(-1.0)
            continue
        stake = min(flat_stake, flat_br)
        if r:
            gain = stake * (row["odd"] - 1)
            flat_br += gain
            returns_flat.append(gain / flat_stake)   # return normalizado
        else:
            flat_br -= stake
            returns_flat.append(-stake / flat_stake)
        flat_pico = max(flat_pico, flat_br)
        if flat_pico > 0:
            flat_dd = max(flat_dd, (flat_pico - flat_br) / flat_pico)

    roi_flat = (flat_br - init) / init

    # Simula Kelly (stake = bankroll * kelly, capped)
    br_k = init
    pico_k = init
    dd_k = 0.0
    for _, row in ap.iterrows():
        r = row["resultado"]
        if r is None:
            continue
        if br_k <= 0:
            break
        stake = br_k * row["kelly"]
        if r:
            br_k += stake * (row["odd"] - 1)
        else:
            br_k -= stake
        pico_k = max(pico_k, br_k)
        if pico_k > 0:
            dd_k = max(dd_k, (pico_k - br_k) / pico_k)

    roi_kelly = (br_k - init) / init

    # Metricas de risco
    ret = np.array(returns_flat)
    sharpe = float(ret.mean() / ret.std()) if ret.std() > 0 else 0.0

    # CAGR (estimado pelo periodo das apostas)
    try:
        t0 = pd.to_datetime(ap["start_time"].iloc[0],  utc=True)
        t1 = pd.to_datetime(ap["start_time"].iloc[-1], utc=True)
        anos = max((t1 - t0).days / 365.25, 0.01)
        cagr = (max(flat_br, 0.01) / init) ** (1 / anos) - 1
    except Exception:
        cagr = roi_flat

    calmar = cagr / flat_dd if flat_dd > 0 else cagr

    return {
        "n_bets":      len(ap),
        "roi_flat":    roi_flat,
        "roi_kelly":   roi_kelly,
        "sharpe":      sharpe,
        "cagr":        cagr,
        "calmar":      calmar,
        "max_dd_flat": flat_dd,
        "max_dd_kelly": dd_k,
        "bankroll_flat_final": flat_br,
    }


# ---------------------------------------------------------------------------
# Carrega e prepara apostas base
# ---------------------------------------------------------------------------

def carregar_apostas_base():
    """
    Carrega sinais_ev.csv e expande em linhas por mercado (uma linha por aposta potencial).
    """
    if not SINAIS.exists():
        raise FileNotFoundError(
            f"{SINAIS.name} nao encontrado. Execute:\n"
            "  python src/04_sinais.py --backtesting"
        )
    df = pd.read_csv(SINAIS, sep=";", encoding="utf-8-sig")
    df["start_time"] = pd.to_datetime(df.get("start_time_utc"), errors="coerce", utc=True)

    # Identificador unico de jogo para modo exclusivo
    for col in ["odd_match_id", "event_id"]:
        if col in df.columns:
            df["game_id"] = pd.to_numeric(df[col], errors="coerce")
            break
    else:
        df["game_id"] = np.arange(len(df))

    # Resultado 1X2
    if "y_resultado" not in df.columns:
        raise ValueError("Coluna 'y_resultado' ausente. Rode 04_sinais.py --backtesting.")
    df = df.dropna(subset=["y_resultado"]).copy()
    df["y_resultado"] = df["y_resultado"].astype(int)
    df["res_str"] = df["y_resultado"].map(RESULTADO_MAP)

    # Expande: uma linha por mercado com odds e probs disponíveis
    rows = []
    for _, row in df.iterrows():
        res_str = row["res_str"]
        for target, cfg in MERCADOS_CONFIG.items():
            prob_col = cfg["prob_col"]
            odd_col  = cfg["odd_col"]
            if prob_col not in df.columns or odd_col not in df.columns:
                continue
            prob = row.get(prob_col)
            odd  = row.get(odd_col)
            if pd.isna(prob) or pd.isna(odd) or odd <= 1.0:
                continue
            resultado = resultado_mercado(target, res_str, row=row)
            if resultado is None and not target.startswith("dnb"):
                continue
            rows.append({
                "mercado":   target,
                "prob":      float(prob),
                "odd":       float(odd),
                "resultado": resultado,
                "game_id":   row["game_id"],
                "start_time": row["start_time"],
            })
    return pd.DataFrame(rows).sort_values("start_time").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def grid_search(apostas, ev_min, ev_max, ev_step, metric, top_n):
    ev_thresholds    = np.arange(ev_min, ev_max + ev_step / 2, ev_step).round(3)
    kelly_fractions  = [0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25]
    max_stakes       = [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05]
    exclusivos       = [True, False]

    total = len(ev_thresholds) * len(kelly_fractions) * len(max_stakes) * len(exclusivos)
    print(f" Combinacoes a testar: {total}")
    print(f" Metrica de otimizacao: {metric}")
    print(f" Aguarde...\n")

    results = []
    for i, (evt, kf, msp, excl) in enumerate(
            product(ev_thresholds, kelly_fractions, max_stakes, exclusivos)):
        metrics = simular(apostas, kf, msp, evt, excl)
        metrics.update({
            "ev_threshold":   evt,
            "kelly_fraction": kf,
            "max_stake_pct":  msp,
            "exclusivo":      excl,
        })
        results.append(metrics)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{total} combinacoes processadas...")

    df = pd.DataFrame(results)
    df = df[df["n_bets"] >= 20]   # filtra configuracoes com poucos dados
    if df.empty:
        print("Nenhuma combinacao com dados suficientes (>= 20 apostas).")
        return df

    metric_col = {"sharpe": "sharpe", "cagr": "cagr",
                  "calmar": "calmar", "roi": "roi_flat",
                  "roi_kelly": "roi_kelly"}.get(metric, "sharpe")
    df = df.sort_values(metric_col, ascending=False).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_fronteira(df):
    """Mostra a melhor configuracao para cada ev_threshold (curva de fronteira)."""
    print(f"\n FRONTEIRA: melhor configuracao por ev_threshold (exclusivo, Calmar)")
    print(f"{'─'*85}")
    print(f" {'EVth':>5}  {'Bets':>5}  {'ROI_F':>7}  {'Sharpe':>7}  {'Calmar':>7}  "
          f"{'DD_F':>6}  {'Kelly':>6}  {'MaxStk':>7}  {'ROI_K':>7}  {'DD_K':>6}")
    print(f"{'─'*85}")
    # Para cada threshold, pega a configuracao com melhor Calmar
    for evt in sorted(df["ev_threshold"].unique()):
        grp = df[df["ev_threshold"] == evt]
        if grp.empty:
            continue
        best = grp.sort_values("calmar", ascending=False).iloc[0]
        print(f" {evt:>5.2f}  {int(best['n_bets']):>5}  {best['roi_flat']:>+7.1%}  "
              f"{best['sharpe']:>7.3f}  {best['calmar']:>7.2f}  {best['max_dd_flat']:>6.1%}  "
              f"{best['kelly_fraction']:>6.3f}  {best['max_stake_pct']:>7.3f}  "
              f"{best['roi_kelly']:>+7.1%}  {best['max_dd_kelly']:>6.1%}")
    print(f"{'─'*85}")
    print(f" Leia: para cada threshold, qual a melhor combinacao de Kelly que maximiza Calmar.")


def print_top(df, top_n, metric):
    metric_col = {"sharpe": "sharpe", "cagr": "cagr",
                  "calmar": "calmar", "roi": "roi_flat",
                  "roi_kelly": "roi_kelly"}.get(metric, "sharpe")

    # Para metricas flat (sharpe/calmar/cagr/roi), ev_threshold e exclusivo sao os
    # unicos drivers — kelly_fraction e max_stake_pct nao afetam essas colunas.
    # Deduplicamos para mostrar 1 linha por (ev_threshold, exclusivo), mantendo
    # a combinacao de Kelly com melhor ROI_K dentro do grupo.
    if metric_col in ("sharpe", "cagr", "calmar", "roi_flat"):
        df = (df.sort_values(["ev_threshold", "exclusivo", "roi_kelly"], ascending=[False, False, False])
                .drop_duplicates(subset=["ev_threshold", "exclusivo"], keep="first")
                .sort_values(metric_col, ascending=False)
                .reset_index(drop=True))

    top = df.head(top_n)
    print(f"\n TOP {top_n} CONFIGURACOES (ordenado por {metric_col})")
    print(f"{'─'*100}")
    header = (f" {'EVth':>5}  {'KFrac':>6}  {'MaxStk':>7}  {'Excl':>5}  "
              f"{'Bets':>5}  {'ROI_F':>7}  {'ROI_K':>7}  "
              f"{'Sharpe':>7}  {'CAGR':>7}  {'Calmar':>7}  {'DD_F':>6}  {'DD_K':>6}")
    print(header)
    print(f"{'─'*100}")
    for _, r in top.iterrows():
        print(
            f" {r['ev_threshold']:>5.2f}  {r['kelly_fraction']:>6.3f}  {r['max_stake_pct']:>7.3f}  "
            f" {'S' if r['exclusivo'] else 'N':>5}  "
            f"{int(r['n_bets']):>5}  {r['roi_flat']:>+7.1%}  {r['roi_kelly']:>+7.1%}  "
            f"{r['sharpe']:>7.3f}  {r['cagr']:>+7.1%}  {r['calmar']:>7.2f}  "
            f"{r['max_dd_flat']:>6.1%}  {r['max_dd_kelly']:>6.1%}"
        )

    print(f"\n Legenda: EVth=ev_threshold | KFrac=kelly_fraction | MaxStk=max_stake_pct")
    print(f"          Excl=S(exclusivo,1/jogo) N(multiplo) | DD=max_drawdown")

    best = df.iloc[0]
    print(f"\n CONFIGURACAO OTIMA ({metric}):")
    print(f"  ev_threshold   = {best['ev_threshold']:.2f}")
    print(f"  kelly_fraction = {best['kelly_fraction']:.3f}")
    print(f"  max_stake_pct  = {best['max_stake_pct']:.3f}")
    print(f"  exclusivo      = {best['exclusivo']}")
    print(f"  -> ROI flat {best['roi_flat']:+.1%} | Kelly {best['roi_kelly']:+.1%} "
          f"| Sharpe {best['sharpe']:.3f} | MaxDD flat {best['max_dd_flat']:.1%}")
    print(f"\n Para aplicar, edite rodar.py ou use:")
    excl_flag = "--exclusivo" if best["exclusivo"] else ""
    print(f"  python src/04_sinais.py --enviar "
          f"--ev-threshold {best['ev_threshold']:.2f} "
          f"--kelly-fraction {best['kelly_fraction']:.3f} "
          f"--max-stake-pct {best['max_stake_pct']:.3f} {excl_flag}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _avaliar_holdout(apostas_test, best_row, metric):
    """Avalia a config otima (do treino) no conjunto hold-out."""
    SEP_L = "-" * 70
    print(f"\n{SEP_L}")
    print(f" VALIDACAO HOLD-OUT — config otima aplicada no periodo de teste")
    print(SEP_L)

    res = simular(
        apostas_test,
        kelly_fraction = float(best_row["kelly_fraction"]),
        max_stake_pct  = float(best_row["max_stake_pct"]),
        ev_threshold   = float(best_row["ev_threshold"]),
        exclusivo      = bool(best_row["exclusivo"]),
    )

    n = res["n_bets"]
    if n < 5:
        print(f" Apostas no hold-out: {n} — amostra insuficiente para conclusao.")
        return

    roi_f  = res["roi_flat"]
    calmar = res["calmar"]
    dd_f   = res["max_dd_flat"]
    sharpe = res["sharpe"]

    print(f" Apostas no hold-out : {n}")
    print(f" ROI flat            : {roi_f:+.1%}")
    print(f" Calmar              : {calmar:.2f}")
    print(f" Sharpe              : {sharpe:.3f}")
    print(f" Max Drawdown flat   : {dd_f:.1%}")

    # Veredicto baseado no ROI e Calmar do hold-out, sem comparar com treino negativo
    treino_positivo = float(best_row["roi_flat"]) > 0

    print(f"\n ROI no treino  : {float(best_row['roi_flat']):+.1%}")
    print(f" ROI no teste   : {roi_f:+.1%}")
    print(f" Calmar no teste: {calmar:.2f}")
    print(f" Amostras       : {n} apostas ({n} < 100 = amostra pequena)")

    if not treino_positivo and roi_f > 0:
        # Regime change: treino ruim, teste bom — modelo melhorou com dados recentes
        print(f"\n [!] Regime change detectado:")
        print(f"     Treino (historico): sem edge  |  Teste (recente): +{roi_f:.1%}")
        print(f"     O modelo ganhou poder preditivo conforme acumulou dados historicos.")
        if n >= 30:
            print(f"     Hold-out positivo com {n} apostas — encorajador, mas monitorar.")
        else:
            print(f"     Apenas {n} apostas no hold-out — amostra insuficiente para certeza.")
        print(f"     Proximos 50-100 sinais reais serao o verdadeiro teste.")
    elif treino_positivo and roi_f > 0:
        degradacao = (float(best_row["roi_flat"]) - roi_f) / max(abs(float(best_row["roi_flat"])), 1e-6)
        print(f" Degradacao ROI : {degradacao:+.0%}")
        if degradacao < 0.40:
            print(f"\n [OK] Hold-out positivo com degradacao aceitavel.")
            print(f"      Threshold {best_row['ev_threshold']:.2f} considerado validado.")
        else:
            print(f"\n [!] Hold-out positivo mas degradacao elevada ({degradacao:.0%}).")
            print(f"      Threshold pode estar ajustado demais ao historico.")
    else:
        print(f"\n [X] Hold-out negativo ({roi_f:+.1%}) — threshold nao se generalizou.")
    print(SEP_L)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric",       default="sharpe",
                        choices=["sharpe", "cagr", "calmar", "roi", "roi_kelly"],
                        help="Metrica de otimizacao (default: sharpe).")
    parser.add_argument("--top",          type=int, default=20)
    parser.add_argument("--ev-min",       type=float, default=0.05)
    parser.add_argument("--ev-max",       type=float, default=0.50)
    parser.add_argument("--ev-step",      type=float, default=0.05)
    parser.add_argument("--holdout-date", default=None,
                        help="Data de corte YYYY-MM-DD para hold-out final. "
                             "Otimiza antes da data e valida depois. "
                             "Default: 80%% mais antigos como treino.")
    args = parser.parse_args()

    print(SEP)
    print(" OTIMIZACAO DE CONFIGURACAO — Grid Search")
    print(SEP)

    print("\n Carregando apostas historicas...")
    apostas = carregar_apostas_base()
    print(f" {len(apostas)} apostas potenciais de {apostas['game_id'].nunique()} jogos")
    t_min = apostas["start_time"].min()
    t_max = apostas["start_time"].max()
    print(f" Periodo: {t_min.date()} a {t_max.date()}")

    dist = apostas["mercado"].value_counts()
    print(f"\n Apostas por mercado:")
    for m, n in dist.items():
        label = MERCADOS_CONFIG.get(m, {}).get("label", m)
        print(f"   {label:<14}: {n}")

    # Split treino / hold-out
    if args.holdout_date:
        split = pd.Timestamp(args.holdout_date, tz="UTC")
    else:
        span = t_max - t_min
        split = t_min + span * 0.80

    apostas_treino = apostas[apostas["start_time"] < split].copy()
    apostas_teste  = apostas[apostas["start_time"] >= split].copy()

    usando_holdout = len(apostas_teste) > 0
    if usando_holdout:
        print(f"\n Hold-out ativo:")
        print(f"   Treino : {t_min.date()} -> {split.date()-pd.Timedelta(days=1)}  "
              f"({len(apostas_treino)} apostas potenciais)")
        print(f"   Teste  : {split.date()} -> {t_max.date()}  "
              f"({len(apostas_teste)} apostas potenciais)")
        apostas_otimizar = apostas_treino
    else:
        apostas_otimizar = apostas

    print(f"\n{SEP}")
    df_res = grid_search(apostas_otimizar, args.ev_min, args.ev_max, args.ev_step,
                         args.metric, args.top)

    if df_res.empty:
        return

    print_top(df_res, args.top, args.metric)
    print_fronteira(df_res)

    if usando_holdout and not apostas_teste.empty:
        _avaliar_holdout(apostas_teste, df_res.iloc[0], args.metric)

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = REPORTS / f"otimizacao_{args.metric}_{ts}.csv"
    df_res.to_csv(out, sep=";", index=False, encoding="utf-8-sig")
    print(f"\n Resultado completo: {out.name}")
    print(SEP)


if __name__ == "__main__":
    main()
