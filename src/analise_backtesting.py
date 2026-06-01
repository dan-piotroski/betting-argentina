"""
Analise de ROI historico do backtesting.
Uso: python src/analise_backtesting.py
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
FEAT_DIR = BASE_DIR / "data" / "features"

SEP = "=" * 70

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.mercados import MERCADOS_CONFIG, LABELS, RESULTADO_MAP, resultado_mercado


def main():
    print(SEP)
    print(" ANALISE DE BACKTESTING — ROI Historico")
    print(SEP)

    sinais = pd.read_csv(FEAT_DIR / "sinais_ev.csv", sep=";", encoding="utf-8-sig")
    preds  = pd.read_parquet(FEAT_DIR / "predicoes_walk_forward.parquet")

    # Normaliza tipos
    for col in ["odd_match_id"]:
        if col in sinais.columns:
            sinais[col] = pd.to_numeric(sinais[col], errors="coerce")
        if col in preds.columns:
            preds[col] = pd.to_numeric(preds[col], errors="coerce")

    # Deduplicacao das predicoes (mesmo criterio do 04_sinais)
    if "odd_match_id" in preds.columns and "event_id" in preds.columns:
        preds = preds.copy()
        preds["_key"] = preds["odd_match_id"].where(
            preds["odd_match_id"].notna(),
            "ev_" + preds["event_id"].astype(str),
        )
        preds = preds.drop_duplicates(subset=["_key"], keep="last").drop(columns=["_key"])

    # Em modo --backtesting, sinais_ev ja contem y_resultado (vem de predicoes_walk_forward).
    # Se a coluna ja existe, usa diretamente; caso contrario, junta via merge.
    if "y_resultado" in sinais.columns:
        df = sinais.dropna(subset=["y_resultado", "odd_match_id"]).copy()
    else:
        cols_pred = [c for c in ["odd_match_id", "event_id", "y_resultado"] if c in preds.columns]
        df = sinais.merge(preds[cols_pred].dropna(subset=["y_resultado"]),
                          on="odd_match_id", how="inner")
    df = df[df["odd_match_id"].notna()].copy()
    df["y_resultado"] = df["y_resultado"].astype(int)

    print(f"\n Jogos com odds + resultado real : {len(df)}")
    dist = df["y_resultado"].value_counts().sort_index()
    for k, v in dist.items():
        print(f"   {LABELS.get(RESULTADO_MAP.get(k,'?'), '?'):<12}: {v} ({v/len(df):.1%})")

    # Coleta apostas (Kelly > 0) para TODOS os mercados configurados
    # resultado: True=ganhou, False=perdeu, None=push (DNB empatado: stake devolvida)
    apostas = []
    for _, row in df.iterrows():
        try:
            res_str = RESULTADO_MAP.get(int(row["y_resultado"]))
        except Exception:
            continue
        for target, cfg in MERCADOS_CONFIG.items():
            k   = row.get(f"kelly_{target}", 0) or 0
            ev  = row.get(f"ev_{target}", np.nan)
            odd = row.get(cfg["odd_col"], np.nan)
            if k <= 0 or pd.isna(ev) or pd.isna(odd):
                continue
            resultado = resultado_mercado(target, res_str, row=row)
            if resultado is None and not target.startswith("dnb"):
                continue  # push DNB ou dado ausente (Over/BTTS sem target)
            apostas.append({
                "mercado":   target,
                "label":     cfg["label"],
                "kelly":     k,
                "ev":        ev,
                "odd":       odd,
                "resultado": resultado,           # True/False/None(push)
                "ganhou":    resultado is True,   # bool para estatisticas simples
                "start_time": row.get("start_time_utc"),
            })

    ap = pd.DataFrame(apostas)
    print(f"\n Apostas simuladas (Kelly > 0): {len(ap)}")

    if ap.empty:
        print(" Nenhuma aposta encontrada.")
        return

    print(f" Taxa de acerto geral         : {ap['ganhou'].mean():.1%}")
    print(f" EV medio declarado           : {ap['ev'].mean():+.1%}")

    print(f"\n{'─'*70}")
    print(f" {'Mercado':<14} {'N':>5}  {'Acerto':>8}  {'EV medio':>9}  {'Odd media':>10}  {'Acerto esperado':>16}")
    print(f"{'─'*70}")
    for target in MERCADOS_CONFIG:
        g = ap[ap["mercado"] == target]
        if g.empty:
            continue
        acc = g["ganhou"].mean()
        ev_med  = g["ev"].mean()
        odd_med = g["odd"].mean()
        acc_esp = 1 / odd_med if odd_med > 0 else 0
        label = MERCADOS_CONFIG[target]["label"]
        print(f" {label:<14} {len(g):>5}  {acc:>8.1%}  {ev_med:>9.1%}  {odd_med:>10.2f}  {acc_esp:>16.1%}")
    print(f"{'─'*70}")

    # Calibracao: prob declarada vs acerto real por faixas
    print(f"\n CALIBRACAO — Probabilidade declarada vs acerto real:")
    print(f" {'Faixa prob':<15} {'N':>5}  {'Prob media':>11}  {'Acerto real':>12}")
    print(f"{'─'*50}")
    for target in ["home_win", "draw", "away_win"]:
        g = ap[ap["mercado"] == target]
        if g.empty:
            continue
        prob_col = f"prob_{target}"
        g = g.copy()
        if prob_col in sinais.columns:
            g = g.merge(sinais[["odd_match_id", prob_col]].dropna(), on="odd_match_id" if "odd_match_id" in g.columns else None, how="left") if "odd_match_id" in g.columns else g
        print(f"\n  {LABELS[target]}:")
        bins = [0, 0.35, 0.45, 0.55, 0.65, 1.0]
        labels = ["<35%", "35-45%", "45-55%", "55-65%", ">65%"]
        g2 = df.copy()
        g2["resultado_bin"] = (df["y_resultado"] == list(RESULTADO_MAP.keys())[list(RESULTADO_MAP.values()).index(target)]).astype(int)
        prob_c = f"prob_{target}"
        if prob_c in g2.columns:
            g2["faixa"] = pd.cut(g2[prob_c], bins=bins, labels=labels, include_lowest=True)
            for faixa, grp in g2.groupby("faixa", observed=True):
                if len(grp) < 3:
                    continue
                print(f"  {str(faixa):<14} {len(grp):>5}  {grp[prob_c].mean():>11.1%}  {grp['resultado_bin'].mean():>12.1%}")

    ap_sim = ap.sort_values("start_time").reset_index(drop=True) if "start_time" in ap.columns else ap.reset_index(drop=True)

    # --- Simulacao flat bet (diagnostico de edge real, sem distorcao Kelly) ---
    # Stake fixo = 2% do bankroll INICIAL. Para evitar bankroll negativo,
    # o stake e limitado ao bankroll atual (para quando ele cai abaixo da stake).
    print(f"\n SIMULACAO FLAT BET (2% fixo, inicio R$1.000)")
    print(f"{'─'*70}")
    flat_stake_pct = 0.02
    flat_inicio = 1000.0
    flat_br = flat_inicio
    flat_ganhos = flat_perdas = 0
    flat_pico = flat_inicio
    flat_dd_max = 0.0
    flat_hist = [flat_br]
    for _, row in ap_sim.iterrows():
        if pd.isna(row["odd"]) or row["odd"] <= 1:
            continue
        resultado = row.get("resultado")
        if resultado is None:   # push: stake devolvida, bankroll inalterado
            continue
        if flat_br <= 0:        # falencia: para a simulacao
            break
        # Stake capped ao bankroll restante (evita ir negativo artificialmente)
        stake = min(flat_inicio * flat_stake_pct, flat_br)
        if resultado:
            flat_br += stake * (row["odd"] - 1)
            flat_ganhos += 1
        else:
            flat_br -= stake
            flat_perdas += 1
        flat_pico = max(flat_pico, flat_br)
        if flat_pico > 0:
            flat_dd_max = max(flat_dd_max, (flat_pico - flat_br) / flat_pico)
        flat_hist.append(flat_br)

    flat_roi = (flat_br - flat_inicio) / flat_inicio
    print(f" Bankroll final  : R${flat_br:>10.2f}")
    print(f" ROI total       : {flat_roi:>10.1%}")
    print(f" Ganhos / Perdas : {flat_ganhos} / {flat_perdas}")
    print(f" Max Drawdown    : {flat_dd_max:>10.1%}")

    # ROI por mercado: para DNB, exclui pushes do denominador (push nao e perda)
    print(f" Por mercado (ROI flat, pushes excluidos para DNB):")
    for target, cfg in MERCADOS_CONFIG.items():
        g = ap[ap["mercado"] == target]
        if g.empty:
            continue
        # Exclui pushes: resultado=None (nao afetam bankroll)
        g_eff = g[g["resultado"].notna()].copy()
        if g_eff.empty:
            continue
        wins  = g_eff["ganhou"].sum()
        n_eff = len(g_eff)
        n_all = len(g)          # total incluindo pushes
        odd_m = g_eff["odd"].mean()
        roi_t = wins / n_eff * (odd_m - 1) - (1 - wins / n_eff)
        push_s = f", {n_all - n_eff} pushes" if n_all > n_eff else ""
        print(f"   {cfg['label']:<14}: {roi_t:>+.1%}  ({n_eff} bets{push_s}, {wins/n_eff:.1%} acerto, odd {odd_m:.2f})")

    # --- Simulacao Kelly (quarter-Kelly com max_stake conforme 04_sinais) ---
    print(f"\n SIMULACAO DE BANKROLL (Kelly 25%, inicio R$1.000)")
    print(f"{'─'*70}")
    bankroll = 1000.0
    pico = 1000.0
    drawdown_max = 0.0
    n_ganhos = n_perdas = 0
    historico_br = [bankroll]

    for _, row in ap_sim.iterrows():
        if pd.isna(row["odd"]) or row["odd"] <= 1:
            continue
        resultado = row.get("resultado")
        if resultado is None:   # push: stake devolvida, bankroll inalterado
            continue
        stake = bankroll * row["kelly"]
        if resultado:
            bankroll += stake * (row["odd"] - 1)
            n_ganhos += 1
        else:
            bankroll -= stake
            n_perdas += 1
        pico = max(pico, bankroll)
        drawdown_max = max(drawdown_max, (pico - bankroll) / pico)
        historico_br.append(bankroll)

    roi = (bankroll - 1000) / 1000
    print(f" Bankroll final  : R${bankroll:>10.2f}")
    print(f" ROI total       : {roi:>10.1%}")
    print(f" Ganhos / Perdas : {n_ganhos} / {n_perdas}")
    print(f" Max Drawdown    : {drawdown_max:>10.1%}")
    print(f" Bankroll minimo : R${min(historico_br):>10.2f}")

    # Avaliacao
    print(f"\n{'─'*70}")
    ev_pct = len(ap) / len(df)
    overbet = ev_pct > 0.70

    # Calcula ROI real por mercado para diagnostico
    roi_por_mercado = {}
    for target in ["home_win", "draw", "away_win"]:
        g = ap[ap["mercado"] == target]
        if g.empty:
            continue
        w = g["ganhou"].sum()
        n = len(g)
        o = g["odd"].mean()
        roi_por_mercado[target] = w / n * (o - 1) - (1 - w / n)

    mercados_sem_edge = [LABELS[t] for t, r in roi_por_mercado.items() if r < 0]

    if flat_roi > 0.10 and roi < 0:
        print(f" [!] Edge REAL confirmado (flat +{flat_roi:.1%}) mas Kelly DESTROE por overbet.")
        print(f"     Causa: odds longas de visitante (~6x) amplificam qualquer boost de prob")
        print(f"     em EV gigante, Kelly aposta grande, variancia destroca o bankroll.")
        print(f"     Solucao (ja aplicada): max_stake_pct=2%, ev_threshold=10%.")
    elif flat_roi > 0:
        print(f" Resultado: Edge real (+{flat_roi:.1%} flat) -- modelo ok, monitorar staking")
    else:
        print(f" Resultado: Sem edge real -- modelo precisa de melhorias")

    # Apostas correlacionadas: multiplos mercados do mesmo jogo sao correlacionados.
    # Se a media de apostas por jogo > 1.2, o backtesting pode estar superestimando.
    bets_por_jogo = len(ap) / max(len(df), 1)
    if bets_por_jogo > 1.2:
        print(f"\n [!] Media de {bets_por_jogo:.1f} apostas/jogo (mercados correlacionados).")
        print(f"     Para avaliar edge real use --exclusivo no 04_sinais.py (1 aposta por jogo).")
        print(f"     Reexecute: python src/04_sinais.py --backtesting --exclusivo")
        print(f"                python src/analise_backtesting.py")
    elif overbet:
        n_sinais_esperado = int(len(df) * 0.35)
        print(f"\n [INFO] {ev_pct:.0%} dos jogos geram sinal (esperado ~35%).")
        print(f"        Aumente --ev-threshold para reduzir para ~{n_sinais_esperado} apostas.")

    if mercados_sem_edge:
        print(f"\n [INFO] Mercados sem edge real: {', '.join(mercados_sem_edge)} -- considere excluir.")

    print(SEP)

    # ------------------------------------------------------------------ Binarios
    _analisar_binarios(sinais)


def _analisar_binarios(sinais):
    """Calibracao e ROI flat dos modelos Over 2.5 e BTTS."""
    from sklearn.metrics import roc_auc_score, brier_score_loss

    BINARIOS = {
        "over_2_5": {
            "label":    "Over 2.5",
            "prob_col": "prob_over_2_5",
            "odd_col":  "odd_over_2_5",
            "y_col":    "y_over_2_5",
        },
        "btts_yes": {
            "label":    "BTTS Sim",
            "prob_col": "prob_btts_yes",
            "odd_col":  "odd_btts_yes",
            "y_col":    "y_btts",
        },
    }

    SEP = "=" * 70
    print(f"\n{SEP}")
    print(" ANALISE MODELOS BINARIOS — Over 2.5 e BTTS")
    print(SEP)

    for key, cfg in BINARIOS.items():
        prob_col = cfg["prob_col"]
        odd_col  = cfg["odd_col"]
        y_col    = cfg["y_col"]

        if prob_col not in sinais.columns or y_col not in sinais.columns:
            print(f"\n [{cfg['label']}] Colunas ausentes — execute 04_sinais.py --backtesting")
            continue

        df = sinais[[prob_col, odd_col, y_col]].dropna(subset=[prob_col, y_col]).copy()
        df[y_col] = df[y_col].astype(int)
        n_total = len(df)
        n_pos   = df[y_col].sum()

        print(f"\n {cfg['label']}:  {n_total} jogos | positivos reais: {n_pos} ({n_pos/n_total:.1%})")

        # AUC e Brier
        try:
            auc   = roc_auc_score(df[y_col], df[prob_col])
            brier = brier_score_loss(df[y_col], df[prob_col])
            print(f"   AUC = {auc:.3f}  |  Brier = {brier:.4f}  |  AUC aleatório = 0.500")
            if auc < 0.52:
                print(f"   Veredicto: SEM SINAL — modelo equivalente a chute")
            elif auc < 0.55:
                print(f"   Veredicto: Sinal fraco — monitorar com mais dados")
            else:
                print(f"   Veredicto: Sinal util")
        except Exception:
            pass

        # Calibracao por decil
        print(f"   {'Faixa prob':<14} {'N':>5}  {'Prob media':>11}  {'Acerto real':>12}  {'Diferenca':>10}")
        print(f"   {'─'*56}")
        bins   = [0, 0.30, 0.40, 0.50, 0.60, 0.70, 1.0]
        labels = ["<30%", "30-40%", "40-50%", "50-60%", "60-70%", ">70%"]
        df["faixa"] = pd.cut(df[prob_col], bins=bins, labels=labels, include_lowest=True)
        for faixa, grp in df.groupby("faixa", observed=True):
            if len(grp) < 5:
                continue
            p_med  = grp[prob_col].mean()
            acerto = grp[y_col].mean()
            diff   = acerto - p_med
            flag   = " ←" if abs(diff) > 0.08 else ""
            print(f"   {str(faixa):<14} {len(grp):>5}  {p_med:>11.1%}  {acerto:>12.1%}  {diff:>+10.1%}{flag}")

        # ROI flat se odds disponíveis
        df_odds = df.dropna(subset=[odd_col]).copy()
        if df_odds.empty or df_odds[odd_col].le(1).all():
            print(f"   Odds historicas ausentes — ROI nao calculavel")
            continue

        df_odds[odd_col] = pd.to_numeric(df_odds[odd_col], errors="coerce")
        df_odds = df_odds[df_odds[odd_col] > 1.0]
        n_odds  = len(df_odds)
        ganhos  = df_odds[y_col].sum()
        odd_med = df_odds[odd_col].mean()
        roi_flat = ganhos / n_odds * (odd_med - 1) - (1 - ganhos / n_odds)
        breakeven = 1 / odd_med
        print(f"\n   ROI flat (aposta sempre): {roi_flat:+.1%}  |  {n_odds} jogos com odds")
        print(f"   Acerto real: {ganhos/n_odds:.1%}  |  Break-even: {breakeven:.1%}  |  Odd media: {odd_med:.2f}")

        # EV medio declarado vs real
        ev_med = (df_odds[prob_col] * df_odds[odd_col] - 1).mean()
        print(f"   EV medio declarado: {ev_med:+.1%}  vs  ROI real: {roi_flat:+.1%}")
        if roi_flat < 0 and ev_med > 0:
            print(f"   [!] Overconfidence: modelo declara EV+ mas perde na pratica")
        elif roi_flat > 0 and ev_med > 0:
            print(f"   [OK] Edge confirmado — raro para modelos binarios simples")

    print(f"\n{SEP}")


if __name__ == "__main__":
    main()
