"""
01_coletar.py — Argentina Primera Nacional (Primera B Nacional)

Coleta todos os dados com cache inteligente — abre cada browser no maximo
uma vez e pula etapas ja concluidas automaticamente.

Etapas:
  [A] Matchlist Oddspedia por dia  (cache: _dias/YYYY-MM-DD.parquet)
  [B] Odds Oddspedia por dia       (cache: oddspedia_max_odds_1x2_{data}_*.parquet)
  [C] Mapeamento Sofascore         (cache: skip match_ids ja mapeados)
  [D] Dados Sofascore em lote      (cache: skip event_ids com JSON existente)

Uso:
  python src/01_coletar.py                               # hoje + proximos 7 dias
  python src/01_coletar.py --dias-futuros 3
  python src/01_coletar.py --inicio 2022-01-01 --fim 2026-05-30  # historico
  python src/01_coletar.py --sem-sofascore               # so matchlist + odds
  python src/01_coletar.py --sem-odds                    # so matchlist + sofascore
  python src/01_coletar.py --force                       # ignora cache
  python src/01_coletar.py --descobrir-liga 2026-04-20   # descobre league_id Oddspedia
  python src/01_coletar.py --temporadas-sofa 40485,48079,57782,71009,87940

Proximo passo: python src/02_processar.py
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
from datetime import datetime, timezone, timedelta, date
import argparse, json, time
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.browser import criar_contexto, resolver_sessao, fetch_get
from core.browser import fetch_get_com_retry as fetch_get_retry
from core.text import normalizar_choice, similaridade_fuzzy

# ---------------------------------------------------------------------------
# Paths e constantes
# ---------------------------------------------------------------------------

BASE_DIR       = Path(__file__).resolve().parents[1]
EVENTS_DIR     = BASE_DIR / "data" / "raw" / "events" / "fonte=oddspedia"
DAY_CACHE_DIR  = EVENTS_DIR / "_dias"
ODDS_BASE_DIR  = BASE_DIR / "data" / "raw" / "odds" / "fonte=oddspedia"
ODDS_DIR       = ODDS_BASE_DIR / "market=max_odds_1x2"
SOFA_ODDS_DIR  = BASE_DIR / "data" / "raw" / "odds" / "fonte=sofascore"
MAP_DIR        = BASE_DIR / "data" / "processed" / "mapping"

# Mapa de mercados do Sofascore: (marketId, choiceGroup opcional) -> choice_name -> choice_norm
# Descobertos via /api/v1/event/{id}/odds/1/all (inspecao em 30/05/2026)
SOFA_MARKET_PARSERS = [
    {"market_id": 1, "group": "1X2",
     "choices": {"1": "home", "X": "draw", "2": "away"}},
    {"market_id": 2, "group": "Double chance",
     "choices": {"1X": "dc_1x", "X2": "dc_x2", "12": "dc_12"}},
    {"market_id": 4, "group": "Draw no bet",
     "choices": {"1": "dnb_home", "2": "dnb_away"}},
    {"market_id": 5, "group": "Both teams to score",
     "choices": {"Yes": "btts_yes", "No": "btts_no"}},
    {"market_id": 9, "choice_group": "2.5",
     "choices": {"Over": "over_2_5", "Under": "under_2_5"}},
]

# Mercados de odds a coletar. ot = codigo do mercado na API Oddspedia.
# Se algum retornar 0 linhas, inspecione via DevTools (F12 > Network) para confirmar o codigo correto.
MERCADOS_ODDS = {
    "max_odds_1x2":   {"ot": "100", "label": "1X2"},
    # DNB e Dupla Chance: verificar codigos corretos com --descobrir-ot antes de habilitar
    # "dnb":            {"ot": "7",   "label": "DNB"},
    # "double_chance":  {"ot": "23",  "label": "Dupla Chance"},
    # Over/BTTS: verificar disponibilidade com --descobrir-ot
    # "over_under_2_5": {"ot": "17", "label": "Over/Under 2.5"},
    # "btts":           {"ot": "20", "label": "BTTS"},
}

# Normalizacao de choice_name por mercado (None = usa normalizar_choice padrao para 1X2)
_CHOICE_NORMS = {
    "dnb": {
        "1": "dnb_home", "2": "dnb_away",
        "home": "dnb_home", "away": "dnb_away",
    },
    "double_chance": {
        "1x": "dc_1x", "x2": "dc_x2", "12": "dc_12",
        "1/x": "dc_1x", "x/2": "dc_x2", "1/2": "dc_12",
    },
    "over_under_2_5": {
        "over 2.5": "over_2_5", "under 2.5": "under_2_5",
        "acima 2.5": "over_2_5", "abaixo 2.5": "under_2_5",
        "mais de 2.5": "over_2_5", "menos de 2.5": "under_2_5",
    },
    "btts": {
        "yes": "btts_yes", "no": "btts_no",
        "sim": "btts_yes", "nao": "btts_no", "não": "btts_no",
        "ambas marcam": "btts_yes", "nao ambas": "btts_no",
    },
}
RAW_SOFA_DIR   = BASE_DIR / "data" / "raw" / "sofascore_batch"
SOFA_ODDS_DIR  = BASE_DIR / "data" / "raw" / "odds" / "fonte=sofascore"
LOG_DIR        = BASE_DIR / "logs"

ODDSPEDIA_HOME = "https://oddspedia.com/br/futebol"
SOFASCORE_HOME = "https://www.sofascore.com/pt"
ODDSPEDIA_AUTH = BASE_DIR / "state" / "oddspedia_auth.json"
SOFASCORE_AUTH = BASE_DIR / "state" / "sofascore_auth.json"

LEAGUE_ID           = 85    # Argentina Primera Nacional (Segunda Divisao)
PER_PAGE            = 50
MIN_SCORE           = 0.60
MAX_DIFF_MIN        = 360   # Argentina UTC-3; aumentado de 240 para cobrir variacao de fuso
ARGENTINA_SLUGS     = {"argentina"}
SOFA_TOURNAMENT_ID  = 703   # Primera Nacional Argentina (Sofascore)

# Nomes Oddspedia -> nomes Sofascore (derivados dos mapeamentos com sucesso)
TEAM_ALIASES = {
    # Prefixo CA removido ou substituido
    "ca brown":                    "brown de adrogué",
    "ca alvarado":                 "alvarado",
    "ca central norte salta":      "central norte de salta",
    "ca chacarita juniors":        "club atlético chacarita juniors",
    "ca chaco for ever":           "chaco for ever",
    "ca colegiales":               "colegiales",
    "ca defensores unidos":        "defensores unidos",
    "ca los andes":                "los andes",
    "ca patronato parana":         "patronato",
    "ca san miguel":               "san miguel",
    "ca talleres de remédios":     "talleres remedios de escalada",
    "ca talleres de remedios":     "talleres remedios de escalada",
    "ca temperley":                "temperley",
    # Prefixo CD removido
    "cd moron":                    "deportivo morón",
    "cd santamarina tandil":       "cyb ramón santamarina",
    # Prefixo Club removido
    "club almagro":                "almagro",
    "club atletico atlanta":       "atlanta",
    "club polivar (arg)":          "ciudad de bolivar",
    # Nomes portugueses (Clube) vs espanhóis
    "clube atlético guemes":       "güemes",
    "clube atletico guemes":       "güemes",
    # Typos e acentos
    "deportivo madryun":           "deportivo madryn",
    "deportivo maipu":             "deportivo maipú",
    "estudantes de buenos aires":  "estudiantes de buenos aires",
    "estudiantes rio cuarto":      "estudiantes de río cuarto",
    "ferro carril oeste":          "club ferro carril oeste",
    # Nomes completamente diferentes
    "gimnasia e esgrima jujuy":    "gimnasia jujuy",
    "gimnasia y tiro de salta":    "gimnasia y tiro de salta",
    "gimnasia y esgrima jujuy":    "gimnasia jujuy",
    "mitre santiago del estero":   "ca mitre",
    "quilmes ac":                  "quilmes atlético club",
    "san martin de tucuman":       "san martín de tucumán",
    "arsenal de sarandi":          "arsenal de sarandí",
    "colon santa fe":              "club atletico colón",
    "nueva chicago":               "nueva chicago",
}

SOFA_ENDPOINTS = {
    "incidents":  "/api/v1/event/{id}/incidents",
    "lineups":    "/api/v1/event/{id}/lineups",
    "graph":      "/api/v1/event/{id}/graph",
    "statistics": "/api/v1/event/{id}/statistics",
}

SEP = "=" * 70

for d in [DAY_CACHE_DIR, MAP_DIR, LOG_DIR, SOFA_ODDS_DIR,
           RAW_SOFA_DIR / "statistics", RAW_SOFA_DIR / "incidents",
           RAW_SOFA_DIR / "lineups",    RAW_SOFA_DIR / "graph"]:
    d.mkdir(parents=True, exist_ok=True)
for _mk in MERCADOS_ODDS:
    (ODDS_BASE_DIR / f"market={_mk}").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Cache checks
# ---------------------------------------------------------------------------

def _matchlist_cache(data_str):
    return (DAY_CACHE_DIR / f"{data_str}.parquet").exists()


def _odds_cache(data_str, market="max_odds_1x2"):
    return bool(list((ODDS_BASE_DIR / f"market={market}").glob(f"*{data_str}*.parquet")))


def _sofa_json(endpoint, event_id):
    return RAW_SOFA_DIR / endpoint / f"{endpoint}_{event_id}.json"


def _sofa_completo(event_id):
    return all(_sofa_json(ep, event_id).exists() for ep in SOFA_ENDPOINTS)


# ---------------------------------------------------------------------------
# [A] Matchlist Oddspedia
# ---------------------------------------------------------------------------

def _params_matchlist(page_num, start_date, end_date):
    return {
        "excludeSpecialStatus": "0", "sortBy": "default",
        "startDate": start_date, "endDate": end_date,
        "geoCode": "BR", "status": "all",
        "sport": "futebol", "popularLeaguesOnly": "0", "r": "si",
        "page": str(page_num), "perPage": str(PER_PAGE), "language": "br",
    }


def _normalizar_match(raw, page_num, generated_at):
    return {
        "schema_version": "1.0", "data_source": "oddspedia",
        "source_endpoint": "getMatchList", "generated_at": generated_at,
        "collection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "page": page_num,
        "match_id": raw.get("id"), "match_key": raw.get("match_key"),
        "home_team": raw.get("ht"), "away_team": raw.get("at"),
        "home_team_id": raw.get("ht_id"), "away_team_id": raw.get("at_id"),
        "start_time_utc": raw.get("md"),
        "league_id": raw.get("league_id"), "category_id": raw.get("category_id"),
        "league_round": raw.get("league_round_name"),
        "home_score": raw.get("hscore"), "away_score": raw.get("ascore"),
        "status_raw": raw.get("status"), "match_status": raw.get("matchstatus"),
        "winner": raw.get("winner"),
        "is_match_archived": raw.get("is_match_archived"),
        "is_match_current": raw.get("is_match_current"),
    }


def coletar_matchlist_dia(page, data_str):
    start_date = f"{data_str}T00:00:00Z"
    end_date   = f"{data_str}T23:59:59Z"

    todos, pg, total_pages = [], 1, None
    while True:
        resp = fetch_get(page, "/api/v1/getMatchList", _params_matchlist(pg, start_date, end_date))
        if resp.get("status") != 200:
            break
        body = resp.get("body", {})
        if not isinstance(body, dict):
            break  # resposta inesperada (HTML, captcha, rate-limit)
        data = body.get("data", {})
        if not isinstance(data, dict):
            break
        if total_pages is None:
            total_pages = data.get("total_pages", 1)
        generated_at = body.get("generatedAt", "")
        for item in data.get("matchList", []):
            todos.append(_normalizar_match(item, pg, generated_at))
        if pg >= int(total_pages or 1):
            break
        pg += 1
        time.sleep(0.8)

    # Salva sempre (mesmo vazio) para marcar o dia como coletado e evitar re-consulta
    df = pd.DataFrame(todos) if todos else pd.DataFrame(columns=["match_id", "home_team", "away_team", "start_time_utc", "league_id"])
    if not df.empty:
        df["start_time_utc"] = pd.to_datetime(df["start_time_utc"], errors="coerce", utc=True)
    df.to_parquet(DAY_CACHE_DIR / f"{data_str}.parquet", index=False)
    return len(todos)


# ---------------------------------------------------------------------------
# [B] Odds Oddspedia
# ---------------------------------------------------------------------------

def _params_odds(page_num, start_date, end_date, ot="100"):
    return {
        "geoCode": "BR", "bookmakerGeoCode": "BR", "bookmakerGeoState": "",
        "wettsteuer": "0", "startDate": start_date, "endDate": end_date,
        "sport": "futebol", "ot": ot, "excludeSpecialStatus": "0",
        "popularLeaguesOnly": "0", "sortBy": "default", "status": "all",
        "page": str(page_num), "perPage": "50", "r": "si",
        "inplay": "0", "language": "br",
    }


def _limpar_odds_duplicadas(data_str, market="max_odds_1x2"):
    """Mantem apenas o arquivo de odds mais recente para cada data/mercado."""
    mdir = ODDS_BASE_DIR / f"market={market}"
    arquivos = sorted(mdir.glob(f"*{data_str}*.parquet"), key=lambda p: p.stat().st_mtime)
    for antigo in arquivos[:-1]:
        antigo.unlink(missing_ok=True)


def _normalizar_choice_mercado(choice, market):
    """Normaliza choice_name conforme o mercado. Usa tabela _CHOICE_NORMS ou normalizar_choice."""
    norm_map = _CHOICE_NORMS.get(market)
    if norm_map is None:
        return normalizar_choice(choice)
    return norm_map.get(str(choice or "").strip().lower(), str(choice or "").strip().lower()) or None


def coletar_odds_dia(page, data_str, market="max_odds_1x2"):
    """Coleta odds de um mercado especifico para uma data."""
    mdir       = ODDS_BASE_DIR / f"market={market}"
    ot         = MERCADOS_ODDS.get(market, {}).get("ot", "100")
    start_date = f"{data_str}T00:00:00Z"
    end_date   = f"{data_str}T23:59:59Z"
    ts_now     = datetime.now(timezone.utc).isoformat()

    todas, pg, total_pages = [], 1, None
    while True:
        resp = fetch_get(page, "/api/v1/getMaxOddsWithPagination", _params_odds(pg, start_date, end_date, ot))
        http_st = resp.get("status")
        if http_st != 200:
            if market != "max_odds_1x2":
                print(f"    [debug ot={ot}] HTTP {http_st} — codigo provavelmente errado")
            break
        body = resp.get("body", {})
        data = body.get("data", {}) if isinstance(body, dict) else {}
        if not isinstance(data, dict):
            break
        if total_pages is None:
            total_pages = data.get("total_pages", 1)
        meta = {"matches_count", "total_pages", "current_page", "prev_page", "next_page"}
        for match_id, odds_list in data.items():
            if match_id in meta or not isinstance(odds_list, list):
                continue
            for odd in odds_list:
                try:
                    odd_decimal = float(odd.get("value"))
                except (TypeError, ValueError):
                    continue
                choice = odd.get("odd_name")
                todas.append({
                    "schema_version": "1.0", "data_source": "oddspedia",
                    "source_endpoint": "getMaxOddsWithPagination",
                    "collection_timestamp_utc": ts_now, "data_base": data_str,
                    "page": pg, "match_id": int(match_id),
                    "market": market, "market_ot": ot,
                    "choice_name": choice,
                    "choice_norm": _normalizar_choice_mercado(choice, market),
                    "odd_decimal": odd_decimal,
                    "bookmaker": odd.get("bookie"), "bookmaker_slug": odd.get("slug"),
                    "bookmaker_id": odd.get("bid"), "offer_id": odd.get("offerId"),
                    "market_status": odd.get("status"), "link": odd.get("link"),
                })
        if pg >= int(total_pages or 1):
            break
        pg += 1
        time.sleep(1.0)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    df_odds = pd.DataFrame(todas) if todas else pd.DataFrame(
        columns=["match_id", "market", "choice_norm", "odd_decimal", "data_base"])
    df_odds.to_parquet(mdir / f"oddspedia_{market}_{data_str}_{ts}.parquet", index=False)
    if todas:
        _limpar_odds_duplicadas(data_str, market)
    return len(todas)


# ---------------------------------------------------------------------------
# [B2] Odds Sofascore (multi-mercado para eventos mapeados futuros)
# ---------------------------------------------------------------------------

def _frac_to_decimal(fv):
    """Converte odd fracional '7/5' -> 2.40. Retorna None se invalido."""
    try:
        if fv and "/" in str(fv):
            n, d = str(fv).split("/")
            return round(float(n) / float(d) + 1.0, 4)
        return round(float(fv), 4)
    except Exception:
        return None


def _sofa_odds_cache(sofa_event_id):
    return (SOFA_ODDS_DIR / f"odds_sofa_{sofa_event_id}.parquet").exists()


def coletar_odds_sofa_evento(page, sofa_event_id):
    """
    Coleta odds de todos os mercados relevantes do Sofascore para um evento.
    Retorna DataFrame com colunas: sofa_event_id, choice_norm, odd_decimal.
    """
    resp = fetch_get(page, f"/api/v1/event/{sofa_event_id}/odds/1/all", sofascore=True)
    if resp.get("status") != 200:
        return pd.DataFrame()
    body    = resp.get("body", {})
    markets = body.get("markets", []) if isinstance(body, dict) else []
    rows = []
    for mkt in markets:
        mid        = mkt.get("marketId")
        choice_grp = mkt.get("choiceGroup")
        parser     = None
        for p in SOFA_MARKET_PARSERS:
            if p["market_id"] != mid:
                continue
            if "choice_group" in p and choice_grp != p["choice_group"]:
                continue
            parser = p
            break
        if parser is None:
            continue
        for c in mkt.get("choices", []):
            cname = c.get("name", "")
            cnorm = parser["choices"].get(cname)
            if cnorm is None:
                continue
            fv = c.get("fractionalValue") or c.get("decimalValue")
            odd = _frac_to_decimal(fv)
            if odd is None or odd <= 1.0:
                continue
            rows.append({
                "sofa_event_id": sofa_event_id,
                "choice_norm": cnorm,
                "odd_decimal": odd,
            })
    return pd.DataFrame(rows)


def _carregar_match_ids_futuros():
    """
    Retorna DataFrame com {odd_match_id, sofa_event_id} para eventos futuros
    ainda nao finalizados, baseado nos mappings mais recentes.
    """
    hoje_utc = datetime.now(timezone.utc)
    dfs = []
    for csv in sorted(MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv"),
                      key=lambda p: p.stat().st_mtime):
        try:
            df = pd.read_csv(csv, sep=";", encoding="utf-8-sig")
            df = df[df["mapping_status"].isin(["matched", "matched_relaxed"])].copy()
            df = df.dropna(subset=["sofa_event_id", "odd_match_id"])
            if "odd_start_time_utc" in df.columns:
                df["odd_start_time_utc"] = pd.to_datetime(
                    df["odd_start_time_utc"], errors="coerce", utc=True)
                df = df[df["odd_start_time_utc"] >= hoje_utc]
            dfs.append(df[["odd_match_id", "sofa_event_id"]])
        except Exception:
            pass
    if not dfs:
        return pd.DataFrame(columns=["odd_match_id", "sofa_event_id"])
    combined = pd.concat(dfs, ignore_index=True).drop_duplicates("odd_match_id")
    combined["odd_match_id"]  = pd.to_numeric(combined["odd_match_id"],  errors="coerce")
    combined["sofa_event_id"] = pd.to_numeric(combined["sofa_event_id"], errors="coerce")
    return combined.dropna()


# ---------------------------------------------------------------------------
# [C] Mapeamento Sofascore
# ---------------------------------------------------------------------------

def _descobrir_pendentes():
    parquets = list(DAY_CACHE_DIR.glob("*.parquet"))
    if not parquets:
        print("  Nenhum matchlist disponivel para mapeamento.")
        return pd.DataFrame()

    dfs = []
    for p in parquets:
        try:
            df = pd.read_parquet(p)
            if "league_id" in df.columns:
                df = df[df["league_id"] == LEAGUE_ID]
            if not df.empty:
                dfs.append(df)
        except Exception:
            pass

    if not dfs:
        return pd.DataFrame()

    todos = pd.concat(dfs, ignore_index=True)
    todos["match_id"] = pd.to_numeric(todos.get("match_id"), errors="coerce")
    todos["start_time_utc"] = pd.to_datetime(todos.get("start_time_utc"), errors="coerce", utc=True)
    todos = (todos.dropna(subset=["match_id", "home_team", "away_team"])
             .drop_duplicates("match_id").sort_values("start_time_utc"))

    mapped_ids = set()
    for csv in MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv"):
        try:
            mdf = pd.read_csv(csv, sep=";", encoding="utf-8-sig")
            ok = mdf[mdf["mapping_status"].isin(["matched", "matched_relaxed"])]
            mapped_ids.update(ok["odd_match_id"].dropna().astype(float).astype(int))
        except Exception:
            pass

    pendentes = todos[~todos["match_id"].isin(mapped_ids)]
    print(f"  Argentina total: {len(todos)} | mapeados: {len(mapped_ids)} | pendentes: {len(pendentes)}")
    return pendentes.copy()


def _extrair_sofa_evento(e):
    home = e.get("homeTeam", {}) or {}
    away = e.get("awayTeam", {}) or {}
    t    = e.get("tournament", {}) or {}
    cat  = t.get("category", {}) or {}
    ut   = t.get("uniqueTournament", {}) or {}
    st   = e.get("status", {}) or {}
    return {
        "sofa_event_id": e.get("id"), "sofa_slug": e.get("slug"),
        "sofa_start_timestamp": e.get("startTimestamp"),
        "sofa_home_team": home.get("name"), "sofa_away_team": away.get("name"),
        "sofa_home_id": home.get("id"), "sofa_away_id": away.get("id"),
        "sofa_tournament": t.get("name"),
        "sofa_unique_tournament_id": ut.get("id"),
        "sofa_category": cat.get("name"), "sofa_category_slug": cat.get("slug"),
        "sofa_status": st.get("type"),
    }


def _avaliar_candidato(row, e):
    ev = _extrair_sofa_evento(e)
    cat_slug = (ev.get("sofa_category_slug") or "").lower()
    odd_dt   = row.get("start_time_utc")
    sofa_ts  = ev.get("sofa_start_timestamp")
    diff     = None
    if odd_dt is not None and sofa_ts:
        diff = abs((odd_dt - pd.to_datetime(sofa_ts, unit="s", utc=True)).total_seconds()) / 60

    if cat_slug and cat_slug not in ARGENTINA_SLUGS:
        ev.update({"score_direto": 0.0, "score_invertido": 0.0, "match_score": 0.0,
                   "invertido": False, "diff_minutos": diff})
        return ev

    def _aplicar_alias(nome):
        return TEAM_ALIASES.get((nome or "").strip().lower(), nome)

    home_odd = _aplicar_alias(row.get("home_team"))
    away_odd = _aplicar_alias(row.get("away_team"))

    s_hh = similaridade_fuzzy(home_odd, ev["sofa_home_team"])
    s_aa = similaridade_fuzzy(away_odd, ev["sofa_away_team"])
    s_ha = similaridade_fuzzy(home_odd, ev["sofa_away_team"])
    s_ah = similaridade_fuzzy(away_odd, ev["sofa_home_team"])
    s_d  = (s_hh + s_aa) / 2
    s_i  = (s_ha + s_ah) / 2
    ev.update({"score_direto": s_d, "score_invertido": s_i,
               "match_score": max(s_d, s_i), "invertido": s_i > s_d, "diff_minutos": diff})
    return ev


def _validar(c):
    diff  = c.get("diff_minutos")
    score = c.get("match_score") or 0
    if diff is None or diff > MAX_DIFF_MIN:
        return "rejected_time"
    if score >= MIN_SCORE:
        return "matched"
    return "rejected_low_score"


def mapear_pendentes(page, pendentes):
    resultados = []
    cache_sofa = {}

    for _, row in pendentes.iterrows():
        data_base = (row["start_time_utc"].strftime("%Y-%m-%d")
                     if pd.notna(row.get("start_time_utc")) else None)
        if data_base is None:
            continue
        if data_base not in cache_sofa:
            resp = fetch_get(page, f"/api/v1/sport/football/scheduled-events/{data_base}", sofascore=True)
            body = resp.get("body")
            cache_sofa[data_base] = body.get("events", []) if isinstance(body, dict) and resp.get("status") == 200 else []
            time.sleep(1)

        candidatos = sorted(
            [_avaliar_candidato(row, e) for e in cache_sofa[data_base]],
            key=lambda x: (x.get("match_score") or 0), reverse=True,
        )
        melhor = candidatos[0] if candidatos else None
        base = {
            "odd_match_id": row.get("match_id"), "odd_match_key": row.get("match_key"),
            "odd_start_time_utc": row.get("start_time_utc"),
            "odd_home_team": row.get("home_team"), "odd_away_team": row.get("away_team"),
            "odd_league_id": row.get("league_id"), "odd_category_id": row.get("category_id"),
        }
        if melhor:
            melhor["mapping_status"] = _validar(melhor)
            base.update(melhor)
        else:
            base["mapping_status"] = "no_candidates"
        resultados.append(base)

        st  = base.get("mapping_status", "?")
        sc  = base.get("match_score", 0) or 0
        tag = "[OK]" if "matched" in st else "[--]"
        print(f"  {tag} {row.get('home_team')} x {row.get('away_team')} | {st} ({sc:.2f})")

    return resultados


# ---------------------------------------------------------------------------
# [D] Sofascore stats em lote
# ---------------------------------------------------------------------------

def _carregar_todos_matched():
    dfs = []
    # Le tanto os mappings regulares (oddspedia<->sofascore) quanto os sofascore-only (temporadas)
    csvs = sorted(
        list(MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv")) +
        list(MAP_DIR.glob("mapping_sofascore_only_*.csv")),
        key=lambda p: p.stat().st_mtime,
    )
    for csv in csvs:
        try:
            df = pd.read_csv(csv, sep=";", encoding="utf-8-sig")
            df = df[df["mapping_status"].isin(["matched", "matched_relaxed", "sofascore_only"])].copy()
            if "sofa_status" in df.columns:
                df = df[df["sofa_status"].astype(str).str.lower().str.strip()
                        .isin(["finished", "nan", ""])].copy()
            df = df.dropna(subset=["sofa_event_id"]).copy()
            df["sofa_event_id"] = pd.to_numeric(df["sofa_event_id"], errors="coerce")
            df = df.dropna(subset=["sofa_event_id"])
            df["sofa_event_id"] = df["sofa_event_id"].astype(int)
            dfs.append(df)
        except Exception:
            pass
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True).drop_duplicates("sofa_event_id", keep="last")


# ---------------------------------------------------------------------------
# [E] Temporadas historicas do Sofascore (2022, 2023, etc.)
# ---------------------------------------------------------------------------

def _temporada_mapeada(season_id):
    """True se ja existe arquivo de mapping para essa temporada."""
    return bool(list(MAP_DIR.glob(f"mapping_sofascore_only_{season_id}_*.csv")))


def coletar_temporada_sofa(page, season_id):
    """
    Busca todos os eventos finalizados de uma temporada via API do Sofascore.
    Endpoint: /api/v1/unique-tournament/{id}/season/{season_id}/events/last/{page}
    """
    todos = []
    pg = 0
    while True:
        url = f"/api/v1/unique-tournament/{SOFA_TOURNAMENT_ID}/season/{season_id}/events/last/{pg}"
        resp = fetch_get(page, url, sofascore=True)
        if resp.get("status") != 200:
            print(f"  HTTP {resp.get('status')} na pagina {pg} — encerrando.")
            break
        body = resp.get("body") or {}
        eventos = body.get("events", [])
        if not eventos:
            break
        todos.extend(eventos)
        n_finished = sum(1 for e in eventos if (e.get("status") or {}).get("type") == "finished")
        print(f"  Pagina {pg}: {len(eventos)} eventos ({n_finished} finalizados) | total: {len(todos)}")
        if not body.get("hasNextPage", False):
            break
        pg += 1
        time.sleep(1.2)
    return todos


def criar_mapping_sofascore_only(eventos, season_id):
    """
    Cria entradas sinteticas de mapping para eventos sem Oddspedia.
    Aceitas pelo pipeline em 02_processar.py com status 'sofascore_only'.
    """
    rows = []
    for e in eventos:
        status_type = (e.get("status") or {}).get("type", "")
        if status_type != "finished":
            continue
        home = e.get("homeTeam") or {}
        away = e.get("awayTeam") or {}
        t    = e.get("tournament") or {}
        cat  = t.get("category") or {}
        ut   = t.get("uniqueTournament") or {}
        ts   = e.get("startTimestamp")
        start_dt = pd.to_datetime(ts, unit="s", utc=True) if ts else pd.NaT
        rows.append({
            "odd_match_id":             pd.NA,
            "odd_match_key":            pd.NA,
            "odd_start_time_utc":       start_dt,
            "odd_home_team":            home.get("name"),
            "odd_away_team":            away.get("name"),
            "odd_league_id":            LEAGUE_ID,
            "odd_category_id":          pd.NA,
            "sofa_event_id":            e.get("id"),
            "sofa_slug":                e.get("slug"),
            "sofa_start_timestamp":     ts,
            "sofa_home_team":           home.get("name"),
            "sofa_away_team":           away.get("name"),
            "sofa_home_id":             home.get("id"),
            "sofa_away_id":             away.get("id"),
            "sofa_tournament":          t.get("name"),
            "sofa_unique_tournament_id": ut.get("id"),
            "sofa_category":            cat.get("name"),
            "sofa_category_slug":       cat.get("slug"),
            "sofa_status":              "finished",
            "score_direto":             1.0,
            "score_invertido":          0.0,
            "match_score":              1.0,
            "invertido":                False,
            "diff_minutos":             0.0,
            "mapping_status":           "sofascore_only",
            "season_id":                season_id,
        })
    return rows


def coletar_stats_pendentes(page, matched_df, force=False, limite=None):
    pendentes = []
    for _, row in matched_df.iterrows():
        eid = int(row["sofa_event_id"])
        if not _sofa_completo(eid) or force:
            pendentes.append(row)

    if limite:
        pendentes = pendentes[:limite]

    print(f"  {len(pendentes)} eventos sem dados completos")

    coletados = 0
    for row in pendentes:
        eid = int(row["sofa_event_id"])
        algum_novo = False
        for ep_name, template in SOFA_ENDPOINTS.items():
            path = _sofa_json(ep_name, eid)
            if path.exists() and not force:
                continue
            resp = fetch_get_retry(page, template.format(id=eid),
                                   sofascore=True, home_url=SOFASCORE_HOME)
            if resp.get("status") == 200:
                path.write_text(
                    json.dumps({"event_id": eid, "endpoint": ep_name,
                                "collected_at": datetime.now().isoformat(),
                                "data": resp.get("body")},
                               ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                algum_novo = True
            time.sleep(0.8)
        if algum_novo:
            coletados += 1
            print(f"  [OK] evento {eid}")
            time.sleep(1.2)

    return coletados


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inicio",          default=None, help="Data inicio YYYY-MM-DD (modo historico)")
    parser.add_argument("--fim",             default=None, help="Data fim YYYY-MM-DD")
    parser.add_argument("--dias-futuros",    type=int, default=7, help="Dias futuros (padrao: 7)")
    parser.add_argument("--sem-odds",        action="store_true", help="Pula coleta de odds")
    parser.add_argument("--mercados",        default=None,
                        help="Mercados a coletar (csv): max_odds_1x2,dnb,double_chance,over_under_2_5,btts. Default: todos")
    parser.add_argument("--sem-sofascore",   action="store_true", help="Pula mapeamento e stats Sofascore")
    parser.add_argument("--force",            action="store_true", help="Ignora cache e re-coleta tudo")
    parser.add_argument("--limite-sofascore", type=int, default=None, help="Max eventos Sofascore por execucao")
    parser.add_argument("--temporadas-sofa",  default=None,
                        help="IDs de temporadas Sofascore separados por virgula (ex: 40503,48720)")
    parser.add_argument("--odds-historicas",  action="store_true",
                        help="Coleta odds tambem para datas passadas (necessario para backtesting historico)")
    parser.add_argument("--descobrir-liga",   default=None,
                        help="Data YYYY-MM-DD: coleta matchlist e lista league_ids com contagem de jogos")
    parser.add_argument("--descobrir-ot",     default=None,
                        help="Data YYYY-MM-DD: testa codigos ot candidatos e reporta quais retornam dados")
    parser.add_argument("--sofa-odds",        default=None,
                        help="sofa_event_id: inspeciona /api/v1/event/{id}/odds/1/all no Sofascore")
    parser.add_argument("--forcar-odds-sofa", action="store_true",
                        help="Coleta odds Sofascore para TODOS os sofa_event_ids nos mappings (historico)")
    args = parser.parse_args()

    # --- MODO COLETA HISTORICA DE ODDS SOFASCORE ---
    if args.forcar_odds_sofa:
        print(SEP)
        print(" COLETA HISTORICA — Odds Sofascore (todos os eventos mapeados)")
        print(SEP)
        # Carrega todos os sofa_event_ids de todos os mappings (historico + futuro)
        todos_ids = set()
        for csv in sorted(MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv") ,
                          key=lambda p: p.stat().st_mtime):
            try:
                df = pd.read_csv(csv, sep=";", encoding="utf-8-sig")
                df = df[df["mapping_status"].isin(["matched", "matched_relaxed"])].copy()
                ids = pd.to_numeric(df["sofa_event_id"], errors="coerce").dropna().astype(int)
                todos_ids.update(ids.tolist())
            except Exception:
                pass
        for csv in sorted(MAP_DIR.glob("mapping_sofascore_only_*.csv"),
                          key=lambda p: p.stat().st_mtime):
            try:
                df = pd.read_csv(csv, sep=";", encoding="utf-8-sig")
                ids = pd.to_numeric(df["sofa_event_id"], errors="coerce").dropna().astype(int)
                todos_ids.update(ids.tolist())
            except Exception:
                pass

        pendentes = [eid for eid in sorted(todos_ids)
                     if not _sofa_odds_cache(eid) or args.force]
        print(f" Total de events nos mappings : {len(todos_ids)}")
        print(f" Pendentes (sem cache)         : {len(pendentes)}")
        if not pendentes:
            print(" Tudo em cache. Use --force para re-coletar.")
            return

        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser, context = criar_contexto(p, SOFASCORE_AUTH, sofascore=True)
            page = context.new_page()
            page.goto(SOFASCORE_HOME, wait_until="domcontentloaded", timeout=90000)
            resolver_sessao(context, SOFASCORE_AUTH)
            coletados = erros = 0
            for eid in pendentes:
                df_odds = coletar_odds_sofa_evento(page, eid)
                if not df_odds.empty:
                    df_odds.to_parquet(SOFA_ODDS_DIR / f"odds_sofa_{eid}.parquet", index=False)
                    coletados += 1
                else:
                    erros += 1
                if (coletados + erros) % 50 == 0:
                    pct = (coletados + erros) / len(pendentes)
                    print(f"  {coletados + erros}/{len(pendentes)} ({pct:.0%}) — OK:{coletados} Erros:{erros}")
                time.sleep(0.6)
            context.storage_state(path=str(SOFASCORE_AUTH))
            browser.close()
        print(f"\n Concluido: {coletados} coletados, {erros} sem odds (partidas passadas podem nao ter odds).")
        print(SEP)
        return

    # --- MODO INSPECAO DE ODDS SOFASCORE ---
    if args.sofa_odds:
        event_id = args.sofa_odds
        print(SEP)
        print(f" INSPECAO SOFASCORE ODDS — event {event_id}")
        print(SEP)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser, context = criar_contexto(p, SOFASCORE_AUTH, sofascore=True)
            page = context.new_page()
            page.goto(SOFASCORE_HOME, wait_until="domcontentloaded", timeout=90000)
            resolver_sessao(context, SOFASCORE_AUTH)

            resp = fetch_get(page, f"/api/v1/event/{event_id}/odds/1/all", sofascore=True)
            status = resp.get("status")
            body   = resp.get("body", {})
            print(f"HTTP: {status}")
            if status == 200 and isinstance(body, dict):
                markets = body.get("markets", [])
                print(f"\n{'ID':>4}  {'marketName':<28}  {'marketGroup':<20}  choices")
                print("-" * 90)
                for mkt in markets:
                    mid   = mkt.get("marketId", "?")
                    mname = mkt.get("marketName", "?")
                    mgrp  = mkt.get("marketGroup", "?")
                    choices = mkt.get("choices", [])
                    choice_names = [c.get("name","?") for c in choices]
                    # converte fractional para decimal para exibicao
                    odds_dec = []
                    for c in choices:
                        fv = c.get("fractionalValue") or c.get("decimalValue")
                        try:
                            if fv and "/" in str(fv):
                                n, d = str(fv).split("/")
                                odds_dec.append(f"{float(n)/float(d)+1:.2f}")
                            elif fv:
                                odds_dec.append(f"{float(fv):.2f}")
                        except Exception:
                            odds_dec.append("?")
                    choices_str = " | ".join(f"{n}={o}" for n, o in zip(choice_names, odds_dec))
                    print(f"{mid:>4}  {mname:<28}  {mgrp:<20}  {choices_str}")
                    # Para Match goals (id=9): exibe todos os campos para achar o threshold
                    if mid == 9:
                        mkt_fields = {k: v for k, v in mkt.items() if k != "choices"}
                        print(f"       market_raw: {mkt_fields}")
                        for c in choices[:2]:
                            print(f"       choice_raw: {c}")
            else:
                print(f"body: {str(body)[:400]}")
            time.sleep(1)

            context.storage_state(path=str(SOFASCORE_AUTH))
            browser.close()
        print(SEP)
        return

    # --- MODO DESCOBERTA DE LEAGUE_ID Oddspedia ---
    if args.descobrir_liga:
        data_str = args.descobrir_liga
        print(SEP)
        print(f" DESCOBERTA DE LEAGUE_ID — {data_str}")
        print(SEP)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser, context = criar_contexto(p, ODDSPEDIA_AUTH)
            page = context.new_page()
            page.goto(ODDSPEDIA_HOME, wait_until="domcontentloaded", timeout=90000)
            resolver_sessao(context, ODDSPEDIA_AUTH)
            start_date = f"{data_str}T00:00:00Z"
            end_date   = f"{data_str}T23:59:59Z"
            todos, pg, total_pages = [], 1, None
            while True:
                resp = fetch_get(page, "/api/v1/getMatchList", _params_matchlist(pg, start_date, end_date))
                if resp.get("status") != 200:
                    break
                body = resp.get("body", {})
                if not isinstance(body, dict):
                    break
                data = body.get("data", {})
                if not isinstance(data, dict):
                    break
                if total_pages is None:
                    total_pages = data.get("total_pages", 1)
                for item in data.get("matchList", []):
                    todos.append({
                        "league_id": item.get("league_id"),
                        "category_id": item.get("category_id"),
                        "home_team": item.get("ht"),
                        "away_team": item.get("at"),
                    })
                if pg >= int(total_pages or 1):
                    break
                pg += 1
                time.sleep(0.8)
            context.storage_state(path=str(ODDSPEDIA_AUTH))
            browser.close()

        if todos:
            df_disc = pd.DataFrame(todos)
            counts = df_disc.groupby(["league_id", "category_id"]).size().reset_index(name="jogos")
            counts = counts.sort_values("jogos", ascending=False)
            print(f"\n {'league_id':>10}  {'category_id':>12}  {'jogos':>6}")
            print(f"  {'-'*34}")
            for _, row in counts.iterrows():
                print(f"  {int(row.league_id or 0):>10}  {int(row.category_id or 0):>12}  {row.jogos:>6}")
            print(f"\n Total de jogos na matchlist: {len(todos)}")
            print(f" Identifique o league_id da Primera Nacional e atualize LEAGUE_ID neste arquivo.")
        else:
            print(" Nenhum jogo encontrado. Tente outra data ou verifique a sessao Oddspedia.")
        print(SEP)
        return

    # --- MODO DESCOBERTA DE MERCADOS via getOddsAvailableMarkets ---
    if args.descobrir_ot:
        data_str = args.descobrir_ot
        print(SEP)
        print(f" DESCOBERTA DE MERCADOS — {data_str}")
        print(SEP)

        # Carrega um match_key do dia para usar como referencia
        parquet = DAY_CACHE_DIR / f"{data_str}.parquet"
        match_key = None
        match_id  = None
        if parquet.exists():
            df_day = pd.read_parquet(parquet)
            if not df_day.empty:
                row = df_day.dropna(subset=["match_key"]).iloc[0] if "match_key" in df_day.columns else df_day.iloc[0]
                match_key = row.get("match_key")
                match_id  = row.get("match_id")
        print(f" Match de referencia: id={match_id} key={match_key}")

        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser, context = criar_contexto(p, ODDSPEDIA_AUTH)
            page = context.new_page()
            page.goto(ODDSPEDIA_HOME, wait_until="domcontentloaded", timeout=90000)
            resolver_sessao(context, ODDSPEDIA_AUTH)

            # 1. Chama getOddsAvailableMarkets para listar mercados disponiveis
            params_am = {
                "geoCode": "BR", "language": "br", "sport": "futebol",
                "r": "si", "status": "all",
            }
            if match_key:
                params_am["matchKey"] = match_key
            if match_id:
                params_am["matchId"] = str(int(match_id))

            print(f"\n[1] getOddsAvailableMarkets...")
            resp_am = fetch_get(page, "/api/v1/getOddsAvailableMarkets", params_am)
            print(f"  HTTP: {resp_am.get('status')}")
            body_am = resp_am.get("body", {})
            if isinstance(body_am, dict):
                for k, v in body_am.items():
                    print(f"  {k}: {str(v)[:200]}")

            # 2. Testa os ot candidatos via getMaxOddsWithPagination (fallback)
            print(f"\n[2] Testando ot codes via getMaxOddsWithPagination...")
            start_date = f"{data_str}T00:00:00Z"
            end_date   = f"{data_str}T23:59:59Z"
            candidatos = [str(i) for i in list(range(1, 31)) + [40,50,60,70,80,90,100,110,120,130]]
            print(f" {'ot':<6} {'HTTP':>6} {'linhas':>8}  choices")
            print("-" * 65)
            for ot in candidatos:
                resp = fetch_get(page, "/api/v1/getMaxOddsWithPagination",
                                 _params_odds(1, start_date, end_date, ot))
                status = resp.get("status")
                if status != 200:
                    time.sleep(0.3)
                    continue
                body = resp.get("body", {})
                data = body.get("data", {}) if isinstance(body, dict) else {}
                meta = {"matches_count","total_pages","current_page","prev_page","next_page"}
                choices_vistos, n = set(), 0
                for mid, odds_list in (data.items() if isinstance(data, dict) else {}.items()):
                    if mid in meta or not isinstance(odds_list, list):
                        continue
                    for odd in odds_list:
                        choices_vistos.add(odd.get("odd_name", "?"))
                        n += 1
                if n > 0:
                    choices_str = ", ".join(sorted(str(c) for c in choices_vistos)[:6])
                    print(f" {ot:<6} {status:>6} {n:>8}  {choices_str}")
                time.sleep(0.5)

            # 3. Testa getMatchMaxOddsByGroup para o match especifico
            if match_key:
                print(f"\n[3] getMatchMaxOddsByGroup para match_key={match_key}...")
                params_grp = {"geoCode":"BR","language":"br","matchKey": match_key,"r":"si"}
                resp_grp = fetch_get(page, "/api/v1/getMatchMaxOddsByGroup", params_grp)
                print(f"  HTTP: {resp_grp.get('status')}")
                body_grp = resp_grp.get("body", {})
                if isinstance(body_grp, dict):
                    data_grp = body_grp.get("data", body_grp)
                    if isinstance(data_grp, dict):
                        for k, v in list(data_grp.items())[:10]:
                            print(f"  {k}: {str(v)[:150]}")

            context.storage_state(path=str(ODDSPEDIA_AUTH))
            browser.close()
        print(SEP)
        return

    hoje = date.today()

    if args.inicio:
        inicio = datetime.strptime(args.inicio, "%Y-%m-%d").date()
        fim    = datetime.strptime(args.fim, "%Y-%m-%d").date() if args.fim else hoje
    else:
        inicio = hoje
        fim    = hoje + timedelta(days=args.dias_futuros)

    datas_str = [
        (inicio + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range((fim - inicio).days + 1)
    ]
    datas_para_odds = [
        d for d in datas_str
        if not args.sem_odds and (
            args.odds_historicas or
            datetime.strptime(d, "%Y-%m-%d").date() >= hoje
        )
    ]

    matchlist_pendentes = [d for d in datas_str if not _matchlist_cache(d) or args.force]
    odds_pendentes      = [d for d in datas_para_odds if not _odds_cache(d, "max_odds_1x2") or args.force]

    print(SEP)
    print(" 01_COLETAR")
    print(SEP)
    season_ids = [s.strip() for s in (args.temporadas_sofa or "").split(",") if s.strip()]
    temporadas_pendentes = [sid for sid in season_ids
                            if not _temporada_mapeada(sid) or args.force]

    print(f" Periodo:       {datas_str[0]} a {datas_str[-1]} ({len(datas_str)} dias)")
    print(f" Matchlist:     {len(matchlist_pendentes)} a coletar | {len(datas_str) - len(matchlist_pendentes)} em cache")
    print(f" Odds:          {len(odds_pendentes)} a coletar {'(historicas incluidas)' if args.odds_historicas else '(apenas hoje/futuro)'}")
    print(f" Sofascore:     {'sim' if not args.sem_sofascore else 'pulado (--sem-sofascore)'}")
    if season_ids:
        print(f" Temporadas:    {season_ids} ({len(temporadas_pendentes)} pendentes)")
    print(f" Force:         {'sim' if args.force else 'nao'}")

    # ================================================================
    # BLOCO 1: Oddspedia (matchlist + odds) — 1 browser
    # ================================================================
    if matchlist_pendentes or odds_pendentes:
        from playwright.sync_api import sync_playwright
        print(f"\n[Oddspedia] Abrindo browser...")
        with sync_playwright() as p:
            browser, context = criar_contexto(p, ODDSPEDIA_AUTH)
            page = context.new_page()
            page.goto(ODDSPEDIA_HOME, wait_until="domcontentloaded", timeout=90000)
            resolver_sessao(context, ODDSPEDIA_AUTH)

            # [A] Matchlist
            print(f"\n[A] Matchlist ({len(matchlist_pendentes)} dias pendentes)...")
            total_jogos = 0
            for data_str in datas_str:
                if _matchlist_cache(data_str) and not args.force:
                    print(f"  [cache]  {data_str}")
                    continue
                n = coletar_matchlist_dia(page, data_str)
                print(f"  [novo]   {data_str}: {n} jogos")
                total_jogos += n
                time.sleep(0.5)
            print(f"  Total coletado: {total_jogos} jogos em {len(matchlist_pendentes)} dias")

            # [B] Odds — todos os mercados configurados em MERCADOS_ODDS
            mercados_ativos = (
                [m.strip() for m in args.mercados.split(",") if m.strip() in MERCADOS_ODDS]
                if args.mercados else list(MERCADOS_ODDS.keys())
            )
            qualquer_odds_pendente = args.force or (
                any(not _odds_cache(d, mk) for d in datas_para_odds for mk in mercados_ativos)
                if datas_para_odds else False
            )

            if qualquer_odds_pendente:
                print(f"\n[B] Odds ({len(datas_para_odds)} datas, mercados: {', '.join(mercados_ativos)})...")
                for market in mercados_ativos:
                    cfg = MERCADOS_ODDS[market]
                    pendentes_m = [d for d in datas_para_odds if not _odds_cache(d, market) or args.force]
                    if not pendentes_m:
                        print(f"  [{cfg['label']}] tudo em cache.")
                        continue
                    print(f"  [{cfg['label']}] {len(pendentes_m)} datas pendentes...")
                    for data_str in pendentes_m:
                        n = coletar_odds_dia(page, data_str, market)
                        print(f"    [novo] {data_str}: {n} linhas")
                        time.sleep(1)
            else:
                print("\n[B] Odds: tudo em cache ou pulado.")

            context.storage_state(path=str(ODDSPEDIA_AUTH))
            browser.close()
            print("\n[Oddspedia] Browser fechado.")
    else:
        print("\n[A/B] Matchlist e odds em cache. Pulando Oddspedia.")

    # ================================================================
    # BLOCO 2: Sofascore (temporadas + mapeamento + stats) — 1 browser
    # ================================================================
    if not args.sem_sofascore:
        pendentes_map = _descobrir_pendentes()
        todos_matched  = _carregar_todos_matched()

        n_sem_stats = 0
        if not todos_matched.empty:
            n_sem_stats = sum(
                1 for _, row in todos_matched.iterrows()
                if not _sofa_completo(int(row["sofa_event_id"])) or args.force
            )
        if args.limite_sofascore:
            n_sem_stats = min(n_sem_stats, args.limite_sofascore)

        precisa_browser = (
            bool(temporadas_pendentes) or
            not pendentes_map.empty or
            n_sem_stats > 0
        )

        if not precisa_browser:
            print("\n[E/C/D] Tudo em dia. Pulando Sofascore.")
        else:
            from playwright.sync_api import sync_playwright
            print(f"\n[Sofascore] Abrindo browser...")
            with sync_playwright() as p:
                browser, context = criar_contexto(p, SOFASCORE_AUTH, sofascore=True)
                page = context.new_page()
                page.goto(SOFASCORE_HOME, wait_until="domcontentloaded", timeout=90000)
                resolver_sessao(context, SOFASCORE_AUTH)

                # [E] Temporadas historicas
                if temporadas_pendentes:
                    print(f"\n[E] Importando temporadas historicas: {temporadas_pendentes}")
                    for season_id in temporadas_pendentes:
                        if _temporada_mapeada(season_id) and not args.force:
                            print(f"  [cache] temporada {season_id} ja mapeada.")
                            continue
                        print(f"\n  Temporada {season_id} — buscando eventos...")
                        eventos = coletar_temporada_sofa(page, season_id)
                        n_fin = sum(1 for e in eventos
                                    if (e.get("status") or {}).get("type") == "finished")
                        print(f"  Total: {len(eventos)} eventos | {n_fin} finalizados")
                        rows = criar_mapping_sofascore_only(eventos, season_id)
                        if rows:
                            ts_str  = datetime.now().strftime("%Y%m%d_%H%M%S")
                            out_csv = MAP_DIR / f"mapping_sofascore_only_{season_id}_{ts_str}.csv"
                            pd.DataFrame(rows).to_csv(out_csv, sep=";", index=False, encoding="utf-8-sig")
                            print(f"  Salvo: {out_csv.name} ({len(rows)} eventos)")
                    # Recarrega todos_matched apos criar novos mappings
                    todos_matched = _carregar_todos_matched()
                    n_sem_stats = sum(
                        1 for _, row in todos_matched.iterrows()
                        if not _sofa_completo(int(row["sofa_event_id"])) or args.force
                    )
                    if args.limite_sofascore:
                        n_sem_stats = min(n_sem_stats, args.limite_sofascore)
                else:
                    print("\n[E] Temporadas historicas: nenhuma solicitada ou tudo em cache.")

                # [C] Mapeamento Oddspedia -> Sofascore
                if not pendentes_map.empty:
                    print(f"\n[C] Mapeamento ({len(pendentes_map)} jogos pendentes)...")
                    resultados = mapear_pendentes(page, pendentes_map)
                    if resultados:
                        ts_str  = datetime.now().strftime("%Y%m%d_%H%M%S")
                        out_csv = MAP_DIR / f"mapping_oddspedia_sofascore_{ts_str}.csv"
                        df_res  = pd.DataFrame(resultados)
                        df_res.to_csv(out_csv, sep=";", index=False, encoding="utf-8-sig")
                        counts = df_res["mapping_status"].value_counts().to_dict()
                        print(f"  Salvo: {out_csv.name} | {counts}")
                        todos_matched = _carregar_todos_matched()
                else:
                    print("\n[C] Mapeamento: tudo mapeado. Pulando.")

                # [F] Odds Sofascore (multi-mercado para jogos futuros mapeados)
                futuros = _carregar_match_ids_futuros()
                pendentes_sofa_odds = [
                    int(row["sofa_event_id"]) for _, row in futuros.iterrows()
                    if not _sofa_odds_cache(int(row["sofa_event_id"])) or args.force
                ]
                if pendentes_sofa_odds:
                    print(f"\n[F] Odds Sofascore ({len(pendentes_sofa_odds)} eventos futuros)...")
                    coletados_sofa = 0
                    for eid in pendentes_sofa_odds:
                        df_sofa_odds = coletar_odds_sofa_evento(page, eid)
                        if not df_sofa_odds.empty:
                            df_sofa_odds.to_parquet(
                                SOFA_ODDS_DIR / f"odds_sofa_{eid}.parquet", index=False)
                            mercados_ok = df_sofa_odds["choice_norm"].nunique()
                            print(f"  [OK] evento {eid}: {len(df_sofa_odds)} linhas, {mercados_ok} choices")
                            coletados_sofa += 1
                        time.sleep(0.8)
                    print(f"  Total: {coletados_sofa} eventos com odds coletados.")
                else:
                    print("\n[F] Odds Sofascore: tudo em cache ou nenhum jogo futuro mapeado.")

                # [D] Stats Sofascore (inclui sofascore_only das temporadas)
                if not todos_matched.empty and n_sem_stats > 0:
                    print(f"\n[D] Sofascore stats ({n_sem_stats} eventos pendentes)...")
                    coletados = coletar_stats_pendentes(
                        page, todos_matched, args.force, args.limite_sofascore
                    )
                    print(f"  {coletados} eventos coletados.")
                else:
                    print("\n[D] Stats: tudo em cache. Pulando.")

                context.storage_state(path=str(SOFASCORE_AUTH))
                browser.close()
                print("\n[Sofascore] Browser fechado.")
    else:
        print("\n[E/C/D] Sofascore pulado (--sem-sofascore).")

    print(f"\n{SEP}")
    print(" Coleta concluida.")
    print(" Proximo passo: python src/02_processar.py")
    print(SEP)


if __name__ == "__main__":
    main()
