"""
06_elo_jogadores.py

Processa ratings de jogadores (coletados por 05_coletar_ratings.py) em
medias moveis de 5 jogos por jogador, com shift(1) para evitar leakage.

Para cada partida finalizada com lineup coletado, extrai o rating de cada
jogador. Ordena cronologicamente e calcula rolling_rating_5 = media das
ultimas 5 partidas ANTERIORES ao jogo atual (shift garante que o rating
do jogo corrente nao entra na propria previsao).

Saida:
  data/features/elo_jogadores.parquet
  Colunas: player_id, player_name, event_id, game_date, team_side,
           substitute, rating, rolling_rating_5

Uso:
  python src\\06_elo_jogadores.py

Pre-requisito: python src\\05_coletar_ratings.py
Proximo passo: python src\\03_treinar_elo.py  (ou radar_lineups.py)
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
import json
import pandas as pd

BASE_DIR     = Path(__file__).resolve().parents[1]
RAW_SOFA_DIR = BASE_DIR / "data" / "raw" / "sofascore_batch"
MAP_DIR      = BASE_DIR / "data" / "processed" / "mapping"
FEAT_DIR     = BASE_DIR / "data" / "features"

FEAT_DIR.mkdir(parents=True, exist_ok=True)

SEP = "=" * 70
ROLLING_WIN = 5


def _extrair_jogadores_lineup(path):
    """
    Extrai registros de jogador de um lineup JSON com ratings.
    Retorna lista de dicts, vazia se o arquivo nao tem nenhum rating.
    """
    try:
        raw  = json.loads(path.read_text(encoding="utf-8"))
        eid  = raw.get("event_id")
        # Suporta tanto o wrapper {event_id, data: {...}} quanto bare {home: {...}}
        data = raw.get("data", raw)

        rows = []
        for side in ("home", "away"):
            for p in data.get(side, {}).get("players", []):
                stats  = p.get("statistics") or {}
                rating = stats.get("rating")
                if rating is None:
                    continue
                try:
                    rating = float(rating)
                except (TypeError, ValueError):
                    continue
                player = p.get("player") or {}
                rows.append({
                    "event_id":    eid,
                    "player_id":   player.get("id"),
                    "player_name": player.get("name"),
                    "team_side":   side,
                    "substitute":  bool(p.get("substitute", False)),
                    "rating":      rating,
                })
        return rows
    except Exception:
        return []


def _carregar_datas_eventos():
    """
    Retorna dict {sofa_event_id (int) -> game_date (Timestamp UTC)}
    a partir dos mappings CSVs.
    """
    dates = {}
    csvs = sorted(
        list(MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv")) +
        list(MAP_DIR.glob("mapping_sofascore_only_*.csv")),
        key=lambda p: p.stat().st_mtime,
    )
    for csv in csvs:
        try:
            df = pd.read_csv(csv, sep=";", encoding="utf-8-sig")
            if "sofa_event_id" not in df.columns:
                continue
            df["sofa_event_id"] = pd.to_numeric(df["sofa_event_id"], errors="coerce")
            df = df.dropna(subset=["sofa_event_id"])
            df["sofa_event_id"] = df["sofa_event_id"].astype(int)

            if "odd_start_time_utc" in df.columns:
                df["_dt"] = pd.to_datetime(df["odd_start_time_utc"], errors="coerce", utc=True)
            elif "sofa_start_timestamp" in df.columns:
                df["_dt"] = pd.to_datetime(
                    df["sofa_start_timestamp"], unit="s", utc=True, errors="coerce")
            else:
                continue

            for _, row in df.dropna(subset=["_dt"]).iterrows():
                eid = int(row["sofa_event_id"])
                if eid not in dates:
                    dates[eid] = row["_dt"]
        except Exception:
            pass
    return dates


def main():
    print(SEP)
    print(" 06_ELO_JOGADORES — Medias Moveis de Rating por Jogador")
    print(SEP)

    lineup_dir = RAW_SOFA_DIR / "lineups"
    arquivos   = sorted(lineup_dir.glob("lineups_*.json"))

    if not arquivos:
        print(f"\n [ERRO] Nenhum lineup JSON em {lineup_dir}")
        print("  Execute: python src\\01_coletar.py  seguido de  python src\\05_coletar_ratings.py")
        return

    print(f"\n[1/3] Lendo {len(arquivos)} lineups JSONs...")
    all_rows, sem_rating = [], 0
    for path in arquivos:
        rows = _extrair_jogadores_lineup(path)
        if rows:
            all_rows.extend(rows)
        else:
            sem_rating += 1

    if not all_rows:
        print(" Nenhum rating encontrado. Execute 05_coletar_ratings.py primeiro.")
        return

    df = pd.DataFrame(all_rows)
    df = df.dropna(subset=["player_id"])
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce").astype("Int64")
    df["event_id"]  = pd.to_numeric(df["event_id"],  errors="coerce").astype("Int64")
    df = df.dropna(subset=["player_id", "event_id"])

    print(f"  Ratings extraidos : {len(df)} linhas")
    print(f"  Eventos           : {df['event_id'].nunique()}")
    print(f"  Jogadores         : {df['player_id'].nunique()}")
    print(f"  Lineups sem rating: {sem_rating}")

    # [2] Junta datas
    print(f"\n[2/3] Carregando datas dos eventos...")
    datas = _carregar_datas_eventos()
    df["game_date"] = df["event_id"].map(datas)
    n_sem_data = df["game_date"].isna().sum()
    if n_sem_data > 0:
        print(f"  [!] {n_sem_data} linhas sem data — descartadas (evento sem mapping)")
    df = df.dropna(subset=["game_date"])

    print(f"  Eventos com data  : {df['event_id'].nunique()}")

    # [3] Rolling rating_5 por jogador com shift para evitar leakage
    print(f"\n[3/3] Calculando rolling_rating_{ROLLING_WIN} (shift=1)...")
    df = df.sort_values(["player_id", "game_date", "event_id"]).reset_index(drop=True)

    grp     = df.groupby("player_id", group_keys=False)
    shifted = grp["rating"].shift(1)
    g       = shifted.groupby(df["player_id"])
    df["rolling_rating_5"] = (
        g.rolling(window=ROLLING_WIN, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    out = FEAT_DIR / "elo_jogadores.parquet"
    df.to_parquet(out, index=False)

    starters  = df[~df["substitute"]]
    com_roll  = df["rolling_rating_5"].notna().sum()

    print(f"\n{SEP}")
    print(f" Arquivo gerado   : {out.name}")
    print(f" Total linhas     : {len(df)}")
    print(f" Jogadores unicos : {df['player_id'].nunique()}")
    print(f" Eventos cobertos : {df['event_id'].nunique()}")
    print(f" Titulares c/ rating: {len(starters)}")
    print(f" Com rolling_5    : {com_roll} ({com_roll/len(df):.1%})")

    # Rating medio por equipe (referencia — nao saved, apenas impresso)
    starters_com = starters[starters["rolling_rating_5"].notna()]
    if not starters_com.empty:
        media = starters_com["rolling_rating_5"].mean()
        std   = starters_com["rolling_rating_5"].std()
        print(f" rolling_5 titulares: media={media:.2f}  std={std:.2f}")

    print(f"\n Proximo passo: python src\\03_treinar_elo.py")
    print(SEP)


if __name__ == "__main__":
    main()
