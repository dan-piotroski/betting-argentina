"""
core/text.py — Normalização de nomes de times e utilidades de texto.

Uso:
    from core.text import normalizar_nome, jaccard, similaridade_fuzzy, normalizar_choice
"""

import re
import unicodedata
import pandas as pd
from thefuzz import fuzz


_SUBSTITUICOES = {
    "fc": "", "sc": "", "cd": "", "sd": "", "cf": "", "ac": "",
    "club": "", "deportivo": "", "futbol": "", "futebol": "",
    "universitario": "universidad",
    "guayaquil": "",
    "del ecuador": "", "ecuador": "",
    "c.s.d.": "", "csd": "",
    "independiente del valle": "independiente valle",
    "barcelona sc guayaquil": "barcelona",
    "tecnico universitario": "tecnico universidad",
    "mushuc runa sc": "mushuc runa",
    "delfin sc": "delfin",
    "orense sc": "orense",
}

# Stopwords genéricas de futebol removidas antes do fuzzy match
_STOPWORDS_FUTEBOL = {
    "fc", "cs", "cd", "cf", "sd", "ac", "sk", "sv",
    "clube", "club", "desportivo", "deportivo", "atletico", "atletismo",
    "associacao", "esporte", "sport", "real", "city", "united", "athletic",
    "futbol", "futebol", "sociedad",
}

# Aliases manuais para pares conhecidamente problemáticos (chave: nome normalizado Oddspedia)
ALIASES: dict[str, str] = {
    "inependiente del valle": "independiente del valle",
    "clube desportivo emelec": "emelec",
    "cd universidade catolica": "universidad catolica",
    # Cuniburo FC (Oddspedia) = Cumbaya FC (Sofascore) — nomes genuinamente distintos
    "cuniburo": "cumbaya",
}


def normalizar_nome(nome):
    """Remove sufixos genéricos e acentos; retorna tokens normalizados."""
    if pd.isna(nome):
        return ""
    s = str(nome).lower().strip()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    for k, v in _SUBSTITUICOES.items():
        s = s.replace(k, v)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def limpar_nome_time(nome: str) -> str:
    """Remove acentos, pontuação e stopwords genéricas de futebol."""
    if not isinstance(nome, str):
        return ""
    s = unicodedata.normalize("NFKD", nome.lower().strip())
    s = "".join(c for c in s if not unicodedata.combining(c))
    for punct in [",", ".", "-", "'", '"', "(", ")"]:
        s = s.replace(punct, " ")
    palavras = [p for p in s.split() if p not in _STOPWORDS_FUTEBOL]
    return " ".join(palavras)


def similaridade_fuzzy(a: str, b: str) -> float:
    """
    Similaridade entre nomes de times via FuzzyWuzzy token_sort_ratio.
    Aplica aliases manuais e remoção de stopwords antes da comparação.
    Retorna valor em [0.0, 1.0].
    """
    if not isinstance(a, str) or not isinstance(b, str):
        return 0.0
    # Aplica alias na string da Oddspedia (fonte menos padronizada)
    a_norm = limpar_nome_time(a)
    a_norm = ALIASES.get(a_norm, a_norm)
    b_norm = limpar_nome_time(b)
    if not a_norm or not b_norm:
        return 0.0
    return fuzz.token_sort_ratio(a_norm, b_norm) / 100.0


def jaccard(a, b):
    """Similaridade de Jaccard entre tokens dos dois nomes normalizados."""
    ta = set(normalizar_nome(a).split())
    tb = set(normalizar_nome(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def normalizar_choice(x):
    """Mapeia rótulo de outcome para 'home'/'draw'/'away'. Retorna None se inválido."""
    if pd.isna(x):
        return None
    mapa = {
        "casa": "home", "home": "home", "1": "home",
        "x": "draw",   "draw": "draw",  "empate": "draw",
        "fora": "away", "away": "away",  "2": "away",
    }
    return mapa.get(str(x).strip().lower())
