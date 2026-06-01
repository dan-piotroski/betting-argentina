"""
core/mercados.py — Definicao centralizada de mercados, probabilidades e logica de resultado.
Importado por 04_sinais.py e analise_backtesting.py para manter consistencia.
"""

import pandas as pd

# Mercados configurados com prob_col, odd_col e market source.
# Comentar/descomentar para habilitar/desabilitar mercados no pipeline.
MERCADOS_CONFIG = {
    # --- 1X2 base (modelo multinomial) ---
    "home_win": {"label": "Casa",     "prob_col": "prob_home_win",  "odd_col": "odd_home",      "market": "max_odds_1x2"},
    "draw":     {"label": "Empate",   "prob_col": "prob_draw",      "odd_col": "odd_draw",      "market": "max_odds_1x2"},
    "away_win": {"label": "Fora",     "prob_col": "prob_away_win",  "odd_col": "odd_away",      "market": "max_odds_1x2"},
    # --- Derivados do 1X2 (sem modelo adicional, odds via Sofascore) ---
    "dnb_home": {"label": "DNB Casa", "prob_col": "prob_dnb_home",  "odd_col": "odd_dnb_home",  "market": "dnb"},
    "dnb_away": {"label": "DNB Fora", "prob_col": "prob_dnb_away",  "odd_col": "odd_dnb_away",  "market": "dnb"},
    "dc_1x":    {"label": "DC 1X",    "prob_col": "prob_dc_1x",     "odd_col": "odd_dc_1x",     "market": "double_chance"},
    "dc_x2":    {"label": "DC X2",    "prob_col": "prob_dc_x2",     "odd_col": "odd_dc_x2",     "market": "double_chance"},
    "dc_12":    {"label": "DC 12",    "prob_col": "prob_dc_12",     "odd_col": "odd_dc_12",     "market": "double_chance"},
    # --- Binarios (desabilitados: AUC ~0.51, sem edge com features de rolling stats)
    # Habilitar quando features de gols/xG por jogo forem adicionadas ao dataset.
    # "over_2_5": {"label": "Over 2.5", "prob_col": "prob_over_2_5", "odd_col": "odd_over_2_5", "market": "over_under_2_5"},
    # "btts_yes": {"label": "BTTS Sim", "prob_col": "prob_btts_yes", "odd_col": "odd_btts_yes", "market": "btts"},
}

LABELS = {k: v["label"] for k, v in MERCADOS_CONFIG.items()}

# Mapa de resultado 1X2 numerico -> string
RESULTADO_MAP = {0: "home_win", 1: "draw", 2: "away_win"}


def resultado_mercado(target, resultado_1x2_str, row=None):
    """
    Determina o resultado de uma aposta dado o resultado 1X2 real.

    Para Over 2.5 e BTTS, passa row=<Series/dict> com y_over_2_5 e y_btts.

    Retorna:
      True  -> aposta ganha (lucro: stake * (odd-1))
      False -> aposta perdida (custo: stake)
      None  -> push/void (DNB empatado) ou dado ausente (Over/BTTS sem target)
    """
    r = resultado_1x2_str
    if target == "home_win":  return r == "home_win"
    if target == "draw":      return r == "draw"
    if target == "away_win":  return r == "away_win"
    if target == "dnb_home":
        if r == "home_win": return True
        if r == "draw":     return None   # push: stake devolvida
        return False
    if target == "dnb_away":
        if r == "away_win": return True
        if r == "draw":     return None   # push
        return False
    if target == "dc_1x":  return r in ("home_win", "draw")
    if target == "dc_x2":  return r in ("draw",     "away_win")
    if target == "dc_12":  return r in ("home_win", "away_win")
    if target == "over_2_5":
        if row is not None:
            v = row.get("y_over_2_5")
            if v is not None and pd.notna(v):
                return bool(v)
        return None
    if target == "btts_yes":
        if row is not None:
            v = row.get("y_btts")
            if v is not None and pd.notna(v):
                return bool(v)
        return None
    return None
