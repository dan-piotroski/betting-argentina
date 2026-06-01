"""
04_sinais.py

Gera predicoes para os proximos jogos do Equador, calcula EV + Kelly
e exibe (ou envia) os sinais via Telegram.

Correcoes vs versao anterior:
  - Carrega modelo multinomial unico (modelo_final_resultado.joblib)
  - Sem normalizacao forcada: multinomial ja produz probs que somam 1
  - Kelly exclusivo por jogo: apenas o mercado com maior EV+ por partida
  - Fuzzy fallback no lookup de times (nomes levemente diferentes nao sao descartados)
  - Prefixo home_ removido com replace() em vez de fatiamento hardcoded

Uso:
  python src/04_sinais.py                   # gera e exibe (nao envia)
  python src/04_sinais.py --enviar          # envia pelo Telegram
  python src/04_sinais.py --janela-dias 3 --ev-threshold 0.05
  python src/04_sinais.py --backtesting     # usa predicoes_walk_forward.parquet

Pre-requisitos: 01_coletar.py  02_processar.py  03_treinar.py
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse, json
import pandas as pd
import numpy as np
import joblib

BASE_DIR      = Path(__file__).resolve().parents[1]
FEATURES_DIR  = BASE_DIR / "data" / "features"
MODELS_DIR    = BASE_DIR / "data" / "models"
MAP_DIR       = BASE_DIR / "data" / "processed" / "mapping"
EVENTS_DIR    = BASE_DIR / "data" / "raw" / "events" / "fonte=oddspedia"
ODDS_BASE_DIR = BASE_DIR / "data" / "raw" / "odds" / "fonte=oddspedia"
ODDS_DIR      = ODDS_BASE_DIR / "market=max_odds_1x2"   # backward compat
SOFA_ODDS_DIR = BASE_DIR / "data" / "raw" / "odds" / "fonte=sofascore"
STATE_DIR     = BASE_DIR / "state"

ROLLING_PATH    = FEATURES_DIR / "rolling_features_time.parquet"
WALK_FWD_PATH   = FEATURES_DIR / "predicoes_walk_forward.parquet"
OUT_SINAIS      = FEATURES_DIR / "sinais_ev.parquet"
OUT_CSV         = FEATURES_DIR / "sinais_ev.csv"
MODEL_PATH      = MODELS_DIR   / "modelo_final_resultado.joblib"
TELEGRAM_CONFIG = STATE_DIR    / "telegram_config.json"

LEAGUE_ID_EQUADOR = 85   # Argentina Primera Nacional
FUZZY_THRESHOLD   = 0.60

SEP = "=" * 70

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.text import similaridade_fuzzy
from core.model import MultinomialCalibrado, predict_proba_binario
from core.mercados import MERCADOS_CONFIG, LABELS, RESULTADO_MAP as _RM

TARGETS = list(MERCADOS_CONFIG.keys())


# ---------------------------------------------------------------------------
# 1. Lookup Oddspedia -> sofa_team_id  (com fallback fuzzy)
# ---------------------------------------------------------------------------

def carregar_lookup_times():
    """
    Retorna (exact_lookup, valid_teams):
      exact_lookup : {odd_team_name -> sofa_team_id}
      valid_teams  : {sofa_team_id -> sofa_team_name}  -- para fallback fuzzy
    """
    rf = pd.read_parquet(ROLLING_PATH, columns=["team_id", "team_name"])
    rf["team_id"] = pd.to_numeric(rf["team_id"], errors="coerce")
    valid_ids = set(rf["team_id"].dropna().astype(int).unique())

    valid_teams = (rf.dropna(subset=["team_id"])
                   .drop_duplicates("team_id")
                   .set_index("team_id")["team_name"].to_dict())

    dfs = []
    for f in sorted(MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv")):
        try:
            df = pd.read_csv(f, sep=";", encoding="utf-8-sig")
            if "odd_league_id" in df.columns:
                df = df[df["odd_league_id"] == LEAGUE_ID_EQUADOR]
            dfs.append(df)
        except Exception as e:
            print(f"  [!] Mapping ignorado: {f.name} ({e})")

    if not dfs:
        return {}, valid_teams

    all_map = pd.concat(dfs, ignore_index=True)
    parts = []
    for odd_col, sofa_col in [("odd_home_team", "sofa_home_id"),
                               ("odd_away_team", "sofa_away_id")]:
        tmp = all_map[[odd_col, sofa_col]].dropna().copy()
        tmp.columns = ["odd_team", "sofa_id"]
        parts.append(tmp)

    lkp = pd.concat(parts).drop_duplicates()
    lkp["sofa_id"] = pd.to_numeric(lkp["sofa_id"], errors="coerce")
    lkp = lkp[lkp["sofa_id"].isin(valid_ids)]

    exact_lookup = (
        lkp.groupby("odd_team")["sofa_id"]
        .agg(lambda x: int(x.mode().iloc[0]))
        .to_dict()
    )
    return exact_lookup, valid_teams


def _fuzzy_lookup(nome, valid_teams):
    """Retorna sofa_team_id com maior similaridade, ou None se abaixo do threshold."""
    melhor_id, melhor_score = None, 0.0
    for team_id, team_name in valid_teams.items():
        score = similaridade_fuzzy(nome, team_name)
        if score > melhor_score:
            melhor_score = score
            melhor_id = team_id
    if melhor_score >= FUZZY_THRESHOLD:
        return int(melhor_id)
    return None


def resolver_team_id(nome, exact_lookup, valid_teams):
    """Exact lookup primeiro; fallback fuzzy com aviso se necessario."""
    team_id = exact_lookup.get(nome)
    if team_id is not None:
        return team_id
    team_id = _fuzzy_lookup(nome, valid_teams)
    if team_id is not None:
        sofa_name = valid_teams.get(team_id, "?")
        print(f"  [fuzzy] '{nome}' -> '{sofa_name}' (id={team_id})")
    return team_id


# ---------------------------------------------------------------------------
# 2. Ultimas stats por time
# ---------------------------------------------------------------------------

def carregar_ultimas_stats():
    rf = pd.read_parquet(ROLLING_PATH)
    rf["start_time_utc"] = pd.to_datetime(rf["start_time_utc"], errors="coerce", utc=True)
    rf["team_id"] = pd.to_numeric(rf["team_id"], errors="coerce")
    return rf.sort_values(["team_id", "start_time_utc"]).groupby("team_id").last().reset_index()


# ---------------------------------------------------------------------------
# 3. Jogos futuros
# ---------------------------------------------------------------------------

def carregar_jogos_futuros(janela_dias):
    agora  = datetime.now(timezone.utc)
    limite = agora + timedelta(days=janela_dias)

    parquets = (list((EVENTS_DIR / "_dias").glob("*.parquet"))
                + list((EVENTS_DIR / "liga=equador").glob("*.parquet"))
                + list(EVENTS_DIR.glob("*.parquet")))

    if not parquets:
        return pd.DataFrame()

    dfs = []
    for p in parquets:
        try:
            df = pd.read_parquet(p)
            if "league_id" in df.columns:
                df = df[df["league_id"] == LEAGUE_ID_EQUADOR]
            dfs.append(df)
        except Exception as e:
            print(f"  [!] Parquet ignorado: {p.name} ({e})")

    if not dfs:
        return pd.DataFrame()

    raw = pd.concat(dfs, ignore_index=True)
    raw["start_time_utc"] = pd.to_datetime(raw["start_time_utc"], errors="coerce", utc=True)
    raw["match_id"] = pd.to_numeric(raw["match_id"], errors="coerce")

    upcoming = (
        raw[(raw["start_time_utc"] > agora) & (raw["start_time_utc"] <= limite)]
        .drop_duplicates("match_id").sort_values("start_time_utc")
    )
    return upcoming[["match_id", "home_team", "away_team", "start_time_utc"]].copy()


# ---------------------------------------------------------------------------
# 4. Features + modelo multinomial
# ---------------------------------------------------------------------------

def montar_features(jogos, latest_stats, exact_lookup, valid_teams):
    rolling_cols = [c for c in latest_stats.columns
                    if "_rolling_mean_" in c or "_rolling_std_" in c]
    rows, sem_match = [], []

    for _, jogo in jogos.iterrows():
        home_name, away_name = jogo["home_team"], jogo["away_team"]

        home_id = resolver_team_id(home_name, exact_lookup, valid_teams)
        away_id = resolver_team_id(away_name, exact_lookup, valid_teams)

        if home_id is None or away_id is None:
            faltam = ([home_name] if home_id is None else []) + ([away_name] if away_id is None else [])
            sem_match.append(f"{home_name} x {away_name}  (sem mapeamento: {', '.join(faltam)})")
            continue

        hr = latest_stats[latest_stats["team_id"] == home_id]
        ar = latest_stats[latest_stats["team_id"] == away_id]
        if hr.empty or ar.empty:
            sem_match.append(f"{home_name} x {away_name}  (sem rolling stats)")
            continue

        hr, ar = hr.iloc[0], ar.iloc[0]
        row = {"odd_match_id": jogo["match_id"], "start_time_utc": jogo["start_time_utc"],
               "home_team_name": home_name, "away_team_name": away_name}
        for col in rolling_cols:
            row[f"home_{col}"] = hr.get(col, np.nan)
            row[f"away_{col}"] = ar.get(col, np.nan)
        rows.append(row)

    if sem_match:
        print(f"  Jogos sem mapeamento ({len(sem_match)}):")
        for s in sem_match:
            print(f"    - {s}")

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def adicionar_diferenciais(base):
    home_cols = [c for c in base.columns
                 if c.startswith("home_") and ("_rolling_mean_" in c or "_rolling_std_" in c)]
    novos = {
        # Usa replace() em vez de fatiamento hardcoded (mais robusto)
        f"diff_{col.replace('home_', '', 1)}": base[col] - base[f"away_{col.replace('home_', '', 1)}"]
        for col in home_cols
        if f"away_{col.replace('home_', '', 1)}" in base.columns
    }
    if novos:
        base = pd.concat([base, pd.DataFrame(novos, index=base.index)], axis=1)
    return base


def aplicar_modelo(base):
    """
    Carrega MultinomialCalibrado e retorna prob_home_win, prob_draw, prob_away_win.
    O modelo expoe predict_proba() diretamente — sem desempacotamento de tupla.
    """
    if not MODEL_PATH.exists():
        print(f"  [!] Modelo nao encontrado: {MODEL_PATH.name}")
        print("  Execute: python src/03_treinar.py")
        return base

    selected_cols, model = joblib.load(MODEL_PATH)

    X = pd.DataFrame(
        {col: base[col] if col in base.columns else np.nan for col in selected_cols},
        index=base.index,
    )

    try:
        # model e um MultinomialCalibrado com predict_proba() padronizado
        # Saida: array (n, 3) -> [P(home_win), P(draw), P(away_win)]
        proba = model.predict_proba(X)
        base["prob_home_win"] = proba[:, 0].round(4)
        base["prob_draw"]     = proba[:, 1].round(4)
        base["prob_away_win"] = proba[:, 2].round(4)
    except Exception as e:
        print(f"  [!] Erro ao aplicar modelo: {type(e).__name__}: {e}")
        print("  Verifique se o modelo foi treinado com a versao atual do 03_treinar.py")

    return base


def calcular_probs_derivadas(df):
    """Deriva probabilidades de mercados DNB e Dupla Chance a partir do modelo 1X2."""
    eps = 0.001
    p_draw = df["prob_draw"].clip(upper=1 - eps)
    df["prob_dnb_home"] = (df["prob_home_win"] / (1 - p_draw)).clip(0, 1).round(4)
    df["prob_dnb_away"] = (df["prob_away_win"] / (1 - p_draw)).clip(0, 1).round(4)
    df["prob_dc_1x"]    = (df["prob_home_win"] + df["prob_draw"]).clip(0, 1).round(4)
    df["prob_dc_x2"]    = (df["prob_draw"]     + df["prob_away_win"]).clip(0, 1).round(4)
    df["prob_dc_12"]    = (df["prob_home_win"] + df["prob_away_win"]).clip(0, 1).round(4)
    return df


def aplicar_modelos_binarios(base):
    """Aplica modelos Over 2.5 e BTTS treinados por 03_treinar_binarios.py."""
    for model_file, prob_col in [
        ("modelo_over_2_5.joblib", "prob_over_2_5"),
        ("modelo_btts.joblib",     "prob_btts_yes"),
    ]:
        mp = MODELS_DIR / model_file
        if not mp.exists():
            print(f"  [!] {model_file} nao encontrado. Execute: python src/03_treinar_binarios.py")
            continue
        try:
            model_tuple = joblib.load(mp)
            base[prob_col] = predict_proba_binario(model_tuple, base).round(4)
            print(f"  [OK] {model_file} aplicado -> {prob_col}")
        except Exception as e:
            print(f"  [!] Erro ao aplicar {model_file}: {type(e).__name__}: {e}")
    return base


def mesclar_predicoes_binarias(base):
    """Mescla predicoes out-of-fold de Over 2.5 e BTTS ao base (modo backtesting)."""
    for fname, prob_col, y_col in [
        ("predicoes_over_2_5.parquet", "prob_over_2_5", "y_over_2_5"),
        ("predicoes_btts.parquet",     "prob_btts_yes", "y_btts"),
    ]:
        p = FEATURES_DIR / fname
        if not p.exists():
            print(f"  [!] {fname} nao encontrado. Execute: python src/03_treinar_binarios.py")
            continue
        df_bin = pd.read_parquet(p).drop_duplicates("event_id", keep="last")
        cols = [c for c in ["event_id", prob_col, "y"] if c in df_bin.columns]
        df_bin = df_bin[cols].rename(columns={"y": y_col})
        base = base.merge(df_bin, on="event_id", how="left")
        n_ok = base[prob_col].notna().sum() if prob_col in base.columns else 0
        print(f"  [OK] {fname}: {n_ok}/{len(base)} jogos com predicao")
    return base


# ---------------------------------------------------------------------------
# 5. Odds (multi-mercado)
# ---------------------------------------------------------------------------

def _carregar_odds_mercado(market):
    """Carrega e pivota odds de um mercado especifico. Retorna DataFrame com match_id + odd_<choice>."""
    mdir = ODDS_BASE_DIR / f"market={market}"
    if not mdir.exists():
        return pd.DataFrame()
    parquets = sorted(mdir.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    if not parquets:
        return pd.DataFrame()
    dfs = []
    for p in parquets:
        try:
            dfs.append(pd.read_parquet(p))
        except Exception as e:
            print(f"  [!] Odds {market} ignoradas: {p.name} ({e})")
    if not dfs:
        return pd.DataFrame()
    raw = pd.concat(dfs, ignore_index=True)
    raw["match_id"]    = pd.to_numeric(raw["match_id"],    errors="coerce")
    raw["odd_decimal"] = pd.to_numeric(raw["odd_decimal"], errors="coerce")
    raw = raw[raw["choice_norm"].notna() & raw["odd_decimal"].notna() & (raw["odd_decimal"] > 1.0)]
    if raw.empty:
        return pd.DataFrame()
    pivot = (
        raw.sort_values("odd_decimal", ascending=False)
        .drop_duplicates(["match_id", "choice_norm"], keep="first")
        .pivot_table(index="match_id", columns="choice_norm", values="odd_decimal", aggfunc="max")
        .reset_index()
    )
    pivot.columns.name = None
    pivot = pivot.rename(columns={c: f"odd_{c}" for c in pivot.columns if c != "match_id"})
    return pivot


def carregar_mapeamento_eventos():
    """Retorna dict {odd_match_id -> sofa_event_id} a partir dos arquivos de mapping."""
    dfs = []
    for f in sorted(MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv"),
                    key=lambda p: p.stat().st_mtime):
        try:
            df = pd.read_csv(f, sep=";", encoding="utf-8-sig")
            df = df[df["mapping_status"].isin(["matched", "matched_relaxed"])].copy()
            df = df.dropna(subset=["sofa_event_id", "odd_match_id"])
            df["odd_match_id"]  = pd.to_numeric(df["odd_match_id"],  errors="coerce")
            df["sofa_event_id"] = pd.to_numeric(df["sofa_event_id"], errors="coerce")
            dfs.append(df[["odd_match_id", "sofa_event_id"]].dropna())
        except Exception:
            pass
    if not dfs:
        return {}
    combined = pd.concat(dfs, ignore_index=True).drop_duplicates("odd_match_id")
    return dict(zip(combined["odd_match_id"].astype(int), combined["sofa_event_id"].astype(int)))


def carregar_odds_sofascore():
    """
    Carrega todos os parquets de odds do Sofascore e retorna DataFrame
    pivotado por sofa_event_id com colunas odd_<choice_norm>.
    """
    if not SOFA_ODDS_DIR.exists():
        return pd.DataFrame()
    parquets = list(SOFA_ODDS_DIR.glob("odds_sofa_*.parquet"))
    if not parquets:
        return pd.DataFrame()
    dfs = []
    for p in parquets:
        try:
            dfs.append(pd.read_parquet(p))
        except Exception as e:
            print(f"  [!] Sofascore odds ignoradas: {p.name} ({e})")
    if not dfs:
        return pd.DataFrame()
    raw = pd.concat(dfs, ignore_index=True)
    raw["sofa_event_id"] = pd.to_numeric(raw["sofa_event_id"], errors="coerce")
    raw["odd_decimal"]   = pd.to_numeric(raw["odd_decimal"],   errors="coerce")
    raw = raw[raw["choice_norm"].notna() & raw["odd_decimal"].notna() & (raw["odd_decimal"] > 1.0)]
    if raw.empty:
        return pd.DataFrame()
    pivot = (
        raw.sort_values("odd_decimal", ascending=False)
        .drop_duplicates(["sofa_event_id", "choice_norm"], keep="first")
        .pivot_table(index="sofa_event_id", columns="choice_norm", values="odd_decimal", aggfunc="max")
        .reset_index()
    )
    pivot.columns.name = None
    pivot = pivot.rename(columns={c: f"odd_{c}" for c in pivot.columns if c != "sofa_event_id"})
    return pivot


def carregar_odds():
    """Carrega e mescla odds de todos os mercados configurados. Retorna DataFrame por match_id."""
    mercados_usados = {cfg["market"] for cfg in MERCADOS_CONFIG.values()}
    result = None
    for market in mercados_usados:
        pivot = _carregar_odds_mercado(market)
        if pivot.empty:
            continue
        if result is None:
            result = pivot
        else:
            result = result.merge(pivot, on="match_id", how="outer")
    if result is None:
        return pd.DataFrame()
    # Nao adicionar NaN defaults aqui: colunas ausentes (DNB, DC, Over, BTTS)
    # serao preenchidas pelo merge Sofascore em main. calcular_ev_kelly()
    # pula mercados cujas colunas estejam ausentes.
    return result


# ---------------------------------------------------------------------------
# 6. EV + Kelly (exclusivo por jogo)
# ---------------------------------------------------------------------------

def _ev(prob, odd):
    return float(prob * odd - 1.0) if (pd.notna(prob) and pd.notna(odd) and odd > 1.0) else np.nan


def _kelly(prob, odd, fraction, max_pct):
    if pd.isna(prob) or pd.isna(odd) or odd <= 1.0 or prob <= 0:
        return 0.0
    b = odd - 1.0
    return min(max(0.0, (prob * b - (1 - prob)) / b) * fraction, max_pct)


def calcular_ev_kelly(df, kelly_fraction, max_stake_pct, ev_threshold, exclusivo=False):
    """
    Calcula EV e Kelly para todos os mercados em MERCADOS_CONFIG.

    exclusivo=True: por jogo, aposta apenas no mercado com maior EV+
                    (evita exposicao dupla em mercados correlacionados como Fora + DNB Fora).
    exclusivo=False (padrao): exibe todos os mercados EV+ por jogo.
    """
    for target, cfg in MERCADOS_CONFIG.items():
        prob_col = cfg["prob_col"]
        odd_col  = cfg["odd_col"]
        if prob_col not in df.columns or odd_col not in df.columns:
            continue
        df[f"ev_{target}"]    = df.apply(lambda r, p=prob_col, o=odd_col: _ev(r[p], r[o]), axis=1)
        df[f"kelly_{target}"] = df.apply(
            lambda r, p=prob_col, o=odd_col: _kelly(r[p], r[o], kelly_fraction, max_stake_pct), axis=1)

    ev_cols = [f"ev_{t}" for t in MERCADOS_CONFIG if f"ev_{t}" in df.columns]
    if not ev_cols:
        return df

    df["ev_max"] = df[ev_cols].max(axis=1)

    if exclusivo:
        # Modo exclusivo: mantém Kelly apenas para o melhor EV+ por jogo.
        # Correto quando os mercados do mesmo jogo sao correlacionados (1X2, DNB, DC).
        has_any = df[ev_cols].notna().any(axis=1)
        best_col = df[ev_cols].fillna(-np.inf).idxmax(axis=1)
        for target in MERCADOS_CONFIG:
            kelly_col = f"kelly_{target}"
            ev_col    = f"ev_{target}"
            if kelly_col not in df.columns:
                continue
            is_best    = has_any & (best_col == ev_col)
            has_pos_ev = df[ev_col].fillna(-1) >= ev_threshold
            df.loc[~(is_best & has_pos_ev), kelly_col] = 0.0
    else:
        # Modo multiplo: exibe todos os mercados EV+ por jogo.
        # Util para informacao; usuario decide quais apostar.
        for target in MERCADOS_CONFIG:
            kelly_col = f"kelly_{target}"
            ev_col    = f"ev_{target}"
            if kelly_col not in df.columns:
                continue
            has_pos_ev = df[ev_col].fillna(-1) >= ev_threshold
            df.loc[~has_pos_ev, kelly_col] = 0.0

    return df


# ---------------------------------------------------------------------------
# 7. Telegram
# ---------------------------------------------------------------------------

def _carregar_telegram_config():
    import os
    if TELEGRAM_CONFIG.exists():
        cfg = json.loads(TELEGRAM_CONFIG.read_text(encoding="utf-8"))
        return cfg.get("bot_token"), cfg.get("chat_id")
    return os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")


def _formatar_sinal(row, ev_threshold):
    dt    = row.get("start_time_utc")
    dt_s  = dt.strftime("%d/%m %H:%M UTC") if pd.notna(dt) else "?"
    home  = row.get("home_team_name", "?")
    away  = row.get("away_team_name", "?")
    linhas = [f"Sinal EV+ | {dt_s}", f"{home} x {away}"]
    for target, cfg in MERCADOS_CONFIG.items():
        ev    = row.get(f"ev_{target}", float("nan"))
        prob  = row.get(cfg["prob_col"], float("nan"))
        odd   = row.get(cfg["odd_col"],  float("nan"))
        kelly = row.get(f"kelly_{target}", 0.0)
        if pd.isna(ev) or ev < ev_threshold or pd.isna(odd):
            continue
        if pd.notna(prob) and pd.notna(kelly):
            linhas.append(
                f"  [{cfg['label']}] Prob={prob:.1%} | Odd={odd:.2f} | EV={ev:+.1%} | Kelly={kelly:.1%}"
            )
        else:
            linhas.append(f"  [{cfg['label']}] EV={ev:+.1%}")
    return "\n".join(linhas)


def _enviar_telegram(bot_token, chat_id, texto):
    import requests
    # Sem parse_mode: texto puro evita falha de envio por nomes de times
    # com caracteres especiais Markdown (_, *, [, etc.)
    r = requests.post(
        f"https://api.telegram.org/bot{bot_token}/sendMessage",
        json={"chat_id": chat_id, "text": texto},
        timeout=10,
    )
    return r.status_code


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--janela-dias",    type=int,   default=7)
    parser.add_argument("--ev-threshold",   type=float, default=0.20)
    parser.add_argument("--kelly-fraction", type=float, default=0.25)
    parser.add_argument("--max-stake-pct",  type=float, default=0.02)
    parser.add_argument("--exclusivo",      action="store_true",
                        help="Aposta apenas no melhor EV por jogo (evita correlacao DNB+1X2)")
    parser.add_argument("--enviar", action="store_true")
    parser.add_argument("--backtesting", action="store_true",
                        help="Usa predicoes_walk_forward.parquet (requer odds historicas em ODDS_DIR)")
    args = parser.parse_args()

    print(SEP)
    print(" 04_SINAIS — Predicoes + EV + Telegram")
    print(SEP)
    print(f" Janela:     {args.janela_dias} dias | EV min: {args.ev_threshold:.1%} | Kelly: {args.kelly_fraction:.0%}")

    if not ROLLING_PATH.exists():
        print(f"\n [ERRO] {ROLLING_PATH.name} nao encontrado. Execute 02_processar.py.")
        return

    # --- MODO BACKTESTING ---
    if args.backtesting:
        if not WALK_FWD_PATH.exists():
            print(f"\n [ERRO] predicoes_walk_forward.parquet nao encontrado. Execute 03_treinar.py.")
            return
        print("\n[MODO] Backtesting com predicoes out-of-fold...")
        print("  [!] Este modo requer odds historicas em ODDS_DIR coletadas previamente.")
        base = pd.read_parquet(WALK_FWD_PATH)
        base["start_time_utc"] = pd.to_datetime(base.get("start_time_utc"), errors="coerce", utc=True)
        # Com janela deslizante, um mesmo jogo pode aparecer em 2 folds sobrepostos.
        # Deduplica mantendo a predicao mais recente (ultimo fold) por jogo.
        # Bug: pandas trata NaN como igual em drop_duplicates, colapsando todos os
        # eventos sofascore-only (odd_match_id=NaN) em 1 linha.
        # Solucao: chave composta — odd_match_id quando existe, event_id como fallback.
        n_antes = len(base)
        if "odd_match_id" in base.columns and "event_id" in base.columns:
            base = base.copy()
            base["_dedup_key"] = base["odd_match_id"].where(
                base["odd_match_id"].notna(),
                "ev_" + base["event_id"].astype(str),
            )
            base = base.drop_duplicates(subset=["_dedup_key"], keep="last")
            base = base.drop(columns=["_dedup_key"])
        else:
            fallback = "odd_match_id" if "odd_match_id" in base.columns else "event_id"
            base = base.drop_duplicates(subset=[fallback], keep="last")
        print(f"  Deduplicado: {n_antes} -> {len(base)} jogos unicos")
        base = calcular_probs_derivadas(base)
        print("\n[B] Mesclando predicoes Over 2.5 / BTTS...")
        base = mesclar_predicoes_binarias(base)

    # --- MODO PRODUCAO ---
    else:
        print("\n[1/4] Carregando lookup e stats...")
        exact_lookup, valid_teams = carregar_lookup_times()
        latest = carregar_ultimas_stats()
        print(f"  {len(exact_lookup)} times no lookup exato | {len(valid_teams)} times com stats")
        print(f"  Ultima data no rolling: {latest['start_time_utc'].max()}")

        print(f"\n[2/4] Buscando jogos futuros ({args.janela_dias} dias)...")
        jogos = carregar_jogos_futuros(args.janela_dias)
        if jogos.empty:
            print("  Nenhum jogo Equador nos proximos dias.")
            print("  -> Execute: python src/01_coletar.py")
            return
        for _, r in jogos.iterrows():
            print(f"  {r['start_time_utc'].strftime('%d/%m %H:%M')}  {r['home_team']} x {r['away_team']}")

        print("\n[3/4] Montando features e aplicando modelo...")
        base = montar_features(jogos, latest, exact_lookup, valid_teams)
        if base.empty:
            print("  Nenhum jogo com features disponíveis.")
            return
        base = adicionar_diferenciais(base)
        base = aplicar_modelo(base)
        base = calcular_probs_derivadas(base)
        print("\n[3b] Aplicando modelos Over 2.5 / BTTS...")
        base = aplicar_modelos_binarios(base)

    # --- EV + KELLY ---
    print("\n[4/4] Carregando odds e calculando EV...")
    odds = carregar_odds()

    if odds.empty:
        print("  Sem odds Oddspedia. Execute: python src/01_coletar.py")
        for col in ["odd_home", "odd_draw", "odd_away"]:
            base[col] = np.nan
    else:
        join_col = "odd_match_id" if "odd_match_id" in base.columns else "event_id"
        base = base.merge(odds, left_on=join_col, right_on="match_id", how="left")
        n_odds = base["odd_home"].notna().sum()
        print(f"  Jogos com odds Oddspedia: {n_odds} / {len(base)}")

    # Merge Sofascore odds (DNB, DC, Over/Under, BTTS) por sofa_event_id
    sofa_odds = carregar_odds_sofascore()
    if not sofa_odds.empty:
        # Obtem sofa_event_id: em backtesting vem de 'event_id', em producao via mapping
        if "event_id" in base.columns:
            base["sofa_event_id"] = pd.to_numeric(base["event_id"], errors="coerce")
        elif "odd_match_id" in base.columns:
            mapa_eventos = carregar_mapeamento_eventos()
            base["sofa_event_id"] = base["odd_match_id"].map(
                lambda x: mapa_eventos.get(int(x)) if pd.notna(x) else None)
        if "sofa_event_id" in base.columns:
            # suffix '_sf' para evitar conflito se a coluna ja existir (ex: de Oddspedia)
            base = base.merge(sofa_odds, on="sofa_event_id", how="left", suffixes=("", "_sf"))
            # Para colunas duplicadas: preenche NaN da fonte principal com valor do Sofascore
            for col_sf in [c for c in base.columns if c.endswith("_sf")]:
                col_orig = col_sf[:-3]
                if col_orig in base.columns:
                    base[col_orig] = base[col_orig].fillna(base[col_sf])
                else:
                    base = base.rename(columns={col_sf: col_orig})
                if col_sf in base.columns:
                    base = base.drop(columns=[col_sf])
            n_sofa = base["odd_dnb_home"].notna().sum() if "odd_dnb_home" in base.columns else 0
            print(f"  Jogos com odds Sofascore (DNB/DC): {n_sofa} / {len(base)}")
        if n_odds == 0:
            print("  [!] Nenhuma odds encontrada para o periodo das predicoes.")
            if args.backtesting:
                print("  Odds historicas nao sao coletadas automaticamente.")
                print("  Para habilitar backtesting com EV, rode primeiro:")
                print("    python src/01_coletar.py --inicio 2024-01-01 --fim 2026-05-29 --sem-sofascore")
                print("  (Isso coleta apenas odds, sem reprocessar os dados Sofascore)")
            print("  Sem odds, EV e Kelly serao NaN — os sinais nao sao uteis.")

    base = calcular_ev_kelly(base, args.kelly_fraction, args.max_stake_pct, args.ev_threshold,
                             exclusivo=args.exclusivo)

    # NOTA: filtro purgatorio (prob 0.60-0.70 + odd 2.5-4.0) NAO aplicado aqui.
    # O cemiterio do modelo argentino precisa ser derivado dos dados desta liga
    # antes de qualquer corte — rodar analise_purgatorio.py apos ter historico.

    # Salvar tudo (CSV completo para análise externa)
    base.to_parquet(OUT_SINAIS, index=False)
    base.to_csv(OUT_CSV, sep=";", index=False, encoding="utf-8-sig")

    # Colunas de exibição
    preview_cols = [c for c in [
        "odd_match_id", "start_time_utc", "home_team_name", "away_team_name",
        "prob_home_win", "prob_draw", "prob_away_win",
        "odd_home", "odd_draw", "odd_away",
        "ev_home_win", "ev_draw", "ev_away_win",
        "kelly_home_win", "kelly_draw", "kelly_away_win",
    ] if c in base.columns]

    sort_col = ("start_time_utc" if "start_time_utc" in base.columns
                else "event_id" if "event_id" in base.columns else None)

    # Separa jogos COM e SEM odds
    tem_odds = base["odd_home"].notna() if "odd_home" in base.columns else pd.Series(False, index=base.index)
    sinais   = (base[base["ev_max"] >= args.ev_threshold].copy()
                if "ev_max" in base.columns else pd.DataFrame())

    print(f"\n{SEP}")
    print(f" SINAIS EV+ >= {args.ev_threshold:.1%}: {len(sinais)} jogos com odds favoraveis")
    print(f" Cobertura de odds: {tem_odds.sum()} / {len(base)} jogos")
    print(SEP)

    def _print_tabela(df):
        with pd.option_context("display.max_columns", 20, "display.width", 220,
                               "display.float_format", "{:.3f}".format):
            print(df.to_string(index=False))

    if sinais.empty:
        print("\n Nenhum sinal EV+ encontrado.")
        com_odds = base[tem_odds].sort_values(sort_col) if sort_col else base[tem_odds]
        if not com_odds.empty:
            print(f"\n Jogos com odds disponíveis ({len(com_odds)}):")
            _print_tabela(com_odds[preview_cols])
    else:
        # Mostra somente os sinais EV+, ordenados por EV decrescente
        df_sinais = sinais.sort_values("ev_max", ascending=False)[preview_cols]
        _print_tabela(df_sinais)

    print(f"\n Arquivo completo: {OUT_CSV.name}  ({len(base)} jogos)")

    # Telegram
    if not args.enviar:
        print(f" Use --enviar para enviar pelo Telegram.")
        return

    bot_token, chat_id = _carregar_telegram_config()
    if not bot_token or not chat_id:
        print(f"\n [!] Config Telegram ausente: {TELEGRAM_CONFIG}")
        return

    if sinais.empty:
        print("\n Nenhum sinal EV+ para enviar.")
        return

    enviados = 0
    for _, row in sinais.sort_values("start_time_utc").iterrows():
        texto  = _formatar_sinal(row, args.ev_threshold)
        print(f"\n{texto}")
        status = _enviar_telegram(bot_token, chat_id, texto)
        print(f"  -> {'Enviado' if status == 200 else f'ERRO HTTP {status}'}")
        if status == 200:
            enviados += 1

    print(f"\n Enviados: {enviados}/{len(sinais)}")
    print(SEP)


if __name__ == "__main__":
    main()
