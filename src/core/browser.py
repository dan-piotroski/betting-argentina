"""
core/browser.py — Utilitários compartilhados de Playwright.

Uso:
    from core.browser import criar_contexto, resolver_sessao, fetch_get
"""

import time
import sys

# No Linux (EC2) nao ha display — headless obrigatorio
_HEADLESS_AUTO = sys.platform == "linux"


_FETCH_JS = """
async ({ endpoint, params, xrwHeader }) => {
    const query = params && Object.keys(params).length
        ? new URLSearchParams(params).toString()
        : '';
    const url = `${window.location.origin}${endpoint}` + (query ? `?${query}` : '');
    try {
        const res = await fetch(url, {
            method: "GET",
            credentials: "include",
            headers: {
                "Accept": "application/json, text/plain, */*",
                "X-Requested-With": xrwHeader || "XMLHttpRequest"
            }
        });
        const ct = res.headers.get("content-type") || "";
        const body = ct.includes("application/json") ? await res.json() : await res.text();
        return { ok: res.ok, status: res.status, contentType: ct, url, body };
    } catch (err) {
        return { ok: false, status: 0, error: err.toString(), url };
    }
}
"""

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/148.0.0.0 Safari/537.36"
)

_BROWSER_ARGS = [
    "--disable-blink-features=AutomationControlled",
    "--start-maximized",
]

_BROWSER_ARGS_HEADLESS = [
    "--disable-blink-features=AutomationControlled",
    "--no-sandbox",
    "--disable-dev-shm-usage",
]


def criar_contexto(p, storage_file, headless=False, slow_mo=100, sofascore=False):
    """Lança browser e cria context com configuração padrão. Retorna (browser, context)."""
    use_headless = headless or _HEADLESS_AUTO
    args = _BROWSER_ARGS_HEADLESS if use_headless else _BROWSER_ARGS
    browser = p.chromium.launch(headless=use_headless, slow_mo=slow_mo, args=args)
    context = browser.new_context(
        storage_state=str(storage_file) if storage_file.exists() else None,
        locale="pt-BR",
        timezone_id="America/Sao_Paulo",
        viewport={"width": 1400, "height": 900},
        user_agent=_USER_AGENT,
        extra_http_headers={"Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7"},
    )
    return browser, context


def resolver_sessao(context, storage_file, wait_seconds=3):
    """Salva sessão nova ou reutiliza existente. Pausa para evitar Cloudflare."""
    if not storage_file.exists():
        input("\nSe aparecer Cloudflare, resolva. Depois pressione ENTER...")
        context.storage_state(path=str(storage_file))
        print("Sessao salva:", storage_file)
    else:
        print("Usando sessao salva:", storage_file)
        time.sleep(wait_seconds)


def fetch_get(page, endpoint, params=None, sofascore=False):
    """GET autenticado via fetch do browser. Retorna dict {status, body, ok, url}."""
    return page.evaluate(
        _FETCH_JS,
        {
            "endpoint": endpoint,
            "params": params or {},
            "xrwHeader": "079ff6" if sofascore else "XMLHttpRequest",
        },
    )


def fetch_get_com_retry(page, endpoint, params=None, sofascore=False,
                        home_url=None, max_retries=2):
    """
    fetch_get com re-navegação automática quando o contexto JS é destruído
    (ex: Cloudflare redirect, sessão expirada). Tenta até max_retries vezes.
    """
    for attempt in range(max_retries + 1):
        try:
            return fetch_get(page, endpoint, params, sofascore)
        except Exception as e:
            if "Execution context was destroyed" in str(e) and attempt < max_retries:
                print(f"\n  ⚠ Contexto destruído (tentativa {attempt + 1}/{max_retries}) — re-navegando...")
                if home_url:
                    page.goto(home_url, wait_until="domcontentloaded", timeout=90000)
                time.sleep(5)
            else:
                raise
