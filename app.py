"""
Assistente da Coordenadoria de Gestão de Suprimentos - TJCE

- Login validado em planilha do Google Sheets (nome, usuario, senha, cargo, setor, ativo)
- Respostas baseadas exclusivamente em documento do Google Docs
- IA da OpenAI (embeddings para busca + modelo de chat para resposta)
"""

import csv
import hashlib
import hmac
import io
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime

import httpx
import numpy as np
import requests
import streamlit as st
from openai import BadRequestError, OpenAI, OpenAIError

# Redes corporativas com inspeção SSL: usa o repositório de certificados do
# sistema operacional (onde o certificado do proxy do tribunal já está instalado).
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Configuração geral
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Assistente de Suprimentos - TJCE",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_TITLE = "Assistente de Suprimentos"
APP_ORG = "Coordenadoria de Gestão de Suprimentos"
APP_ORG_FULL = "Tribunal de Justiça do Estado do Ceará"
APP_VERSION = "1.0"

CHUNK_SIZE = 2000          # caracteres por trecho
CHUNK_OVERLAP = 250        # sobreposição entre trechos da mesma seção
TOP_K = 14                 # trechos enviados à IA quando o documento é grande
DOC_CACHE_TTL = 600
USERS_CACHE_TTL = 60
MAX_HISTORY_TURNS = 6
MAX_QUESTION_CHARS = 2000

SESSION_TIMEOUT_SECONDS = 60 * 60   # encerra a sessão após 60 min sem uso
REVALIDATE_SECONDS = 120            # reconfere se o usuário continua ativo
MAX_LOGIN_ATTEMPTS = 5
LOCK_SECONDS = 300

REQUIRED_COLUMNS = ["nome", "usuario", "senha", "cargo", "setor", "ativo"]

SYSTEM_PROMPT = """Você é o assistente virtual da Coordenadoria de Gestão de Suprimentos \
do Tribunal de Justiça do Estado do Ceará (TJCE).

Regras:
1. Responda SOMENTE com base no documento oficial da coordenadoria fornecido no CONTEXTO.
2. Leia todo o contexto com atenção antes de responder. Informações sobre o mesmo assunto podem \
estar em mais de uma seção: reúna todas.
3. Seja completo e fiel ao documento: inclua todas as etapas, condições, exceções, prazos, valores, \
documentos exigidos e responsáveis que o documento trouxer sobre o assunto. Preserve números, \
códigos, nomes de sistemas e siglas exatamente como estão no documento.
4. Se a informação não constar no contexto, diga claramente que não consta no documento e oriente \
o usuário a procurar a Coordenadoria de Gestão de Suprimentos. Nunca invente nem complete lacunas \
com conhecimento externo.
5. Se houver informações divergentes entre seções, apresente ambas e indique as seções.
6. Ao final da resposta, indique em uma linha a(s) seção(ões) do documento de onde a informação \
foi extraída, quando for identificável (ex.: "Seção: Título da seção").
7. Responda em português do Brasil, em linguagem clara, objetiva e institucional. Use listas \
numeradas para procedimentos passo a passo.
8. Se a pergunta for ambígua, faça uma única pergunta de esclarecimento.
9. Não use emojis nem ícones.
10. Se perguntarem sobre a tecnologia, o modelo ou o fornecedor da IA, responda apenas que você \
é o assistente virtual da Coordenadoria de Gestão de Suprimentos."""


def get_config(name: str, default: str = "") -> str:
    """Lê configuração de st.secrets e, em seguida, de variáveis de ambiente."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, default)


OPENAI_API_KEY = get_config("OPENAI_API_KEY")
OPENAI_MODEL = get_config("OPENAI_MODEL", "gpt-4.1")
REWRITE_MODEL = get_config("REWRITE_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = get_config("EMBEDDING_MODEL", "text-embedding-3-large")
try:
    # Documentos até esse tamanho (em caracteres) são enviados inteiros à IA.
    FULL_DOC_LIMIT = int(get_config("FULL_DOC_CHAR_LIMIT", "150000"))
except ValueError:
    FULL_DOC_LIMIT = 150000
GOOGLE_DOC = get_config("GOOGLE_DOC_ID")
GOOGLE_SHEET = get_config("GOOGLE_SHEET_ID")
SHEET_NAME = get_config("SHEET_NAME", "Usuarios")
APPS_SCRIPT_URL = get_config("APPS_SCRIPT_URL")
APPS_SCRIPT_TOKEN = get_config("APPS_SCRIPT_TOKEN")
ADMIN_USERS = {u.strip().lower() for u in get_config("ADMIN_USUARIOS").split(",") if u.strip()}
DOC_HEADING_STYLE = "HEADING_1"   # estilo do título de cada conhecimento adicionado (HEADING_1, HEADING_2...)
MAX_KNOWLEDGE_RAW = 6000
MAX_KNOWLEDGE_BODY = 8000
CONTACT_INFO = get_config("CONTATO_SUPORTE", "Coordenadoria de Gestão de Suprimentos")
CA_BUNDLE = get_config("CA_BUNDLE")
DISABLE_SSL_VERIFY = get_config("DISABLE_SSL_VERIFY").lower() == "true"


def ssl_verify():
    if DISABLE_SSL_VERIFY:
        return False
    if CA_BUNDLE:
        return CA_BUNDLE
    return True


# ---------------------------------------------------------------------------
# Estilo
# ---------------------------------------------------------------------------
CSS = """
<style>
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], .stDeployButton,
[data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] { display: none !important; }

html { font-size: 17px; }
html, body, [class*="css"] { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
.stApp { background: #EEF2F7; }

/* Tela cheia */
.block-container {
  max-width: 100% !important;
  padding: 1.4rem 3.5rem 3rem 3.5rem !important;
}

/* Cabeçalho institucional */
.topbar {
  background: linear-gradient(110deg, #0B1B38 0%, #12264A 45%, #1F3A5F 100%);
  border-bottom: 4px solid #B08D57;
  border-radius: 10px;
  padding: 34px 44px;
  margin-bottom: 22px;
  box-shadow: 0 4px 14px rgba(11, 27, 56, .25);
}
.topbar .t1 { color: #FFFFFF; font-size: 2.1rem; font-weight: 700; letter-spacing: .3px; }
.topbar .t2 { color: #C9D3E3; font-size: 1.05rem; margin-top: 6px; }

/* Cartões */
.st-key-login_card, .st-key-obs_card, .st-key-ask_card {
  background: #FFFFFF; border: 1px solid #D0D8E4; border-radius: 10px;
  padding: 30px 34px; box-shadow: 0 2px 8px rgba(18, 38, 74, .08);
}
.st-key-login_card [data-testid="stForm"],
.st-key-ask_card [data-testid="stForm"] { border: none; padding: 0; }
.card-title { font-size: 1.4rem; font-weight: 700; color: #0B1B38; margin-bottom: 4px; }
.card-sub { color: #566275; font-size: 1rem; margin-bottom: 18px; }

/* Observações em duas colunas */
.obs { column-count: 2; column-gap: 48px; }
.obs h4 { color: #0B1B38; font-size: 1.05rem; margin: 0 0 6px 0; padding-top: 14px;
  break-after: avoid; border-top: 2px solid #E3E8F0; }
.obs p, .obs li { color: #2B3645; font-size: 1rem; line-height: 1.65; }
.obs ul { padding-left: 1.2rem; }
.obs > h4:first-child { border-top: none; padding-top: 0; }
@media (max-width: 900px) { .obs { column-count: 1; } }

/* Mensagens */
div[class*="st-key-msg_user"], div[class*="st-key-msg_assistant"] {
  background: #FFFFFF; border: 1px solid #D0D8E4; border-radius: 10px;
  padding: 20px 28px; margin-bottom: 14px; box-shadow: 0 1px 4px rgba(18, 38, 74, .06);
}
div[class*="st-key-msg_user"] { border-left: 5px solid #8FA3BF; background: #F7F9FC; }
div[class*="st-key-msg_assistant"] { border-left: 5px solid #12264A; }
div[class*="st-key-msg_user"] p, div[class*="st-key-msg_assistant"] p,
div[class*="st-key-msg_user"] li, div[class*="st-key-msg_assistant"] li {
  font-size: 1.05rem; line-height: 1.7; color: #1B2430;
}
.msg-label { font-size: .8rem; font-weight: 700; letter-spacing: 1px;
  text-transform: uppercase; color: #566275; margin-bottom: 6px; }

/* Barra de ações */
.hello { color: #2B3645; font-size: 1.15rem; padding-top: 10px; }
.hello b { color: #0B1B38; }

/* Botões: azul escuro */
.stButton > button, .stFormSubmitButton > button,
button[data-testid="stBaseButton-secondary"], button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-secondaryFormSubmit"], button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: #12264A !important; border: 1px solid #12264A !important;
  color: #FFFFFF !important; border-radius: 8px; font-weight: 600;
  min-height: 3rem; padding: .55rem 1.8rem; font-size: 1rem;
  transition: background .15s ease;
}
.stButton > button p, .stFormSubmitButton > button p { color: #FFFFFF !important; font-size: 1rem; }
.stButton > button:hover, .stFormSubmitButton > button:hover {
  background: #1F3A5F !important; border-color: #1F3A5F !important; color: #FFFFFF !important;
}
.stButton > button:focus, .stFormSubmitButton > button:focus {
  box-shadow: 0 0 0 3px rgba(31, 58, 95, .3) !important; color: #FFFFFF !important;
}
section[data-testid="stSidebar"] .stButton > button { width: 100%; }
.st-key-login_card .stFormSubmitButton > button { width: 100%; }

/* Campos */
.stTextInput input, .stTextArea textarea {
  font-size: 1.05rem !important; border: 1px solid #B9C4D4 !important; border-radius: 8px !important;
}
.stTextInput input { min-height: 3rem; }
.stTextInput label p, .stTextArea label p { font-size: 1rem !important; font-weight: 600; color: #0B1B38; }
.stTextArea textarea:focus, .stTextInput input:focus {
  border-color: #12264A !important; box-shadow: 0 0 0 2px rgba(18, 38, 74, .2) !important;
}

/* Abas */
.stTabs [data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 600; color: #0B1B38; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #12264A; height: 3px; }
.stTabs [data-baseweb="tab-list"] { gap: 28px; margin-bottom: 10px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #D0D8E4; min-width: 340px !important; }
section[data-testid="stSidebar"] > div { padding-top: 1.6rem; }
.user-card { background: #EEF2F7; border: 1px solid #D0D8E4; border-left: 5px solid #12264A;
  border-radius: 8px; padding: 18px 20px; margin-bottom: 20px; }
.user-card .n { font-weight: 700; color: #0B1B38; font-size: 1.15rem; }
.user-card .d { color: #566275; font-size: .95rem; margin-top: 3px; }

.empty-state { text-align: center; color: #566275; padding: 56px 10px; font-size: 1.1rem; }
.footnote { color: #7A8597; font-size: .85rem; text-align: center; margin-top: 24px; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def render_banner(subtitle: str | None = None):
    sub = subtitle or f"{APP_ORG} &middot; {APP_ORG_FULL}"
    st.markdown(
        f'<div class="topbar"><div class="t1">{APP_TITLE}</div><div class="t2">{sub}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.strip().lower()


def extract_id(value: str, kind: str) -> str:
    """Aceita o ID puro ou a URL completa (kind: 'document' ou 'spreadsheets')."""
    match = re.search(rf"/{kind}/d/([a-zA-Z0-9_-]+)", value)
    return match.group(1) if match else value.strip()


# ---------------------------------------------------------------------------
# Google Sheets (usuários)
# ---------------------------------------------------------------------------
class SheetError(Exception):
    pass


def service_account_info() -> dict | None:
    try:
        if "gcp_service_account" in st.secrets:
            return dict(st.secrets["gcp_service_account"])
    except Exception:
        pass
    return None


def fetch_sheet_rows(sheet_id: str) -> list[list[str]]:
    info = service_account_info()

    # Modo seguro: planilha privada acessada por conta de serviço
    if info:
        try:
            from google.auth.transport.requests import AuthorizedSession, Request
            from google.oauth2 import service_account
        except ImportError as exc:
            raise SheetError("Dependência 'google-auth' não instalada.") from exc

        creds = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/spreadsheets.readonly"]
        )
        base = requests.Session()
        base.verify = ssl_verify()
        session = AuthorizedSession(creds, auth_request=Request(session=base))
        session.verify = ssl_verify()
        range_name = f"'{SHEET_NAME}'!A:Z"
        url = f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values/{requests.utils.quote(range_name)}"
        try:
            resp = session.get(url, timeout=30)
        except requests.RequestException as exc:
            raise SheetError(f"Falha de conexão com o Google Sheets: {exc}") from exc
        if resp.status_code != 200:
            raise SheetError(
                "Não foi possível ler a planilha de usuários. Verifique se ela foi "
                "compartilhada com o e-mail da conta de serviço e se o nome da aba está correto."
            )
        return resp.json().get("values", [])

    # Modo simples: planilha compartilhada por link
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq"
    params = {"tqx": "out:csv"}
    if SHEET_NAME:
        params["sheet"] = SHEET_NAME
    try:
        resp = requests.get(url, params=params, timeout=30, verify=ssl_verify())
    except requests.RequestException as exc:
        raise SheetError(f"Falha de conexão com o Google Sheets: {exc}") from exc
    if resp.status_code != 200 or "text/html" in resp.headers.get("Content-Type", ""):
        raise SheetError(
            "Não foi possível ler a planilha de usuários. Verifique o ID, o nome da aba "
            "e o compartilhamento."
        )
    text = resp.content.decode("utf-8", errors="replace").lstrip("\ufeff")
    return list(csv.reader(io.StringIO(text)))


@st.cache_data(ttl=USERS_CACHE_TTL, show_spinner=False)
def load_users(sheet_id: str) -> list[dict]:
    rows = fetch_sheet_rows(sheet_id)
    if not rows:
        raise SheetError("A planilha de usuários está vazia.")

    headers = [normalize(h) for h in rows[0]]
    missing = [c for c in REQUIRED_COLUMNS if c not in headers]
    if missing:
        raise SheetError(f"Colunas ausentes na planilha: {', '.join(missing)}.")

    users = []
    for row in rows[1:]:
        if not any(str(c).strip() for c in row):
            continue
        padded = list(row) + [""] * (len(headers) - len(row))
        record = {h: str(v).strip() for h, v in zip(headers, padded)}
        users.append(record)
    return users


def is_active(value: str) -> bool:
    return normalize(value) == "sim"


def verify_password(stored: str, provided: str) -> bool:
    """Aceita senha em texto ou hash no formato 'sha256:<hex>'."""
    if stored.lower().startswith("sha256:"):
        digest = hashlib.sha256(provided.encode("utf-8")).hexdigest()
        return hmac.compare_digest(stored[7:].strip().lower(), digest)
    return hmac.compare_digest(stored.encode("utf-8"), provided.encode("utf-8"))


# ---------------------------------------------------------------------------
# Controle de tentativas e sessão
# ---------------------------------------------------------------------------
@st.cache_resource
def attempts_store() -> dict:
    return {}


def lock_remaining(username: str) -> int:
    rec = attempts_store().get(username)
    if rec and rec["until"] > time.time():
        return int(rec["until"] - time.time())
    return 0


def register_failure(username: str):
    rec = attempts_store().setdefault(username, {"count": 0, "until": 0})
    rec["count"] += 1
    if rec["count"] >= MAX_LOGIN_ATTEMPTS:
        rec["until"] = time.time() + LOCK_SECONDS
        rec["count"] = 0


def clear_failures(username: str):
    attempts_store().pop(username, None)


def authenticate(usuario: str, senha: str) -> tuple[dict | None, str | None]:
    key = usuario.strip().lower()
    if not key or not senha:
        return None, "Informe usuário e senha."

    remaining = lock_remaining(key)
    if remaining:
        return None, f"Muitas tentativas incorretas. Tente novamente em {remaining // 60 + 1} minuto(s)."

    try:
        users = load_users(extract_id(GOOGLE_SHEET, "spreadsheets"))
    except SheetError as exc:
        return None, str(exc)

    found = next((u for u in users if u["usuario"].strip().lower() == key), None)
    if not found or not verify_password(found["senha"], senha):
        register_failure(key)
        return None, "Usuário ou senha inválidos."
    if not is_active(found["ativo"]):
        return None, "Seu acesso está desativado. Procure a administração do sistema."

    clear_failures(key)
    is_admin = key in ADMIN_USERS or normalize(found.get("perfil", "")) in ("admin", "administrador")
    return {
        "nome": found["nome"],
        "usuario": found["usuario"],
        "cargo": found["cargo"],
        "setor": found["setor"],
        "admin": is_admin,
    }, None


def logout(reason: str | None = None):
    for k in ("user", "messages", "show_menu", "show_obs", "last_activity", "last_check"):
        st.session_state.pop(k, None)
    if reason:
        st.session_state["login_notice"] = reason


def session_is_valid() -> bool:
    """Confere expiração por inatividade e se o usuário continua ativo."""
    now = time.time()
    if now - st.session_state.get("last_activity", now) > SESSION_TIMEOUT_SECONDS:
        logout("Sessão encerrada por inatividade. Faça login novamente.")
        return False

    if now - st.session_state.get("last_check", 0) > REVALIDATE_SECONDS:
        try:
            users = load_users(extract_id(GOOGLE_SHEET, "spreadsheets"))
            key = st.session_state["user"]["usuario"].strip().lower()
            found = next((u for u in users if u["usuario"].strip().lower() == key), None)
            if not found or not is_active(found["ativo"]):
                logout("Seu acesso foi desativado.")
                return False
        except SheetError:
            pass  # mantém a sessão se a planilha estiver temporariamente indisponível
        st.session_state["last_check"] = now

    st.session_state["last_activity"] = now
    return True


# ---------------------------------------------------------------------------
# Google Docs (base de conhecimento)
# ---------------------------------------------------------------------------
class DocumentError(Exception):
    pass


def fetch_export(doc_id: str, fmt: str) -> str | None:
    url = f"https://docs.google.com/document/d/{doc_id}/export?format={fmt}"
    try:
        resp = requests.get(url, timeout=60, verify=ssl_verify())
    except requests.exceptions.SSLError as exc:
        raise DocumentError(
            "Erro de certificado SSL, provavelmente causado pelo proxy da rede. "
            f"Detalhe: {exc}"
        ) from exc
    except requests.RequestException as exc:
        raise DocumentError(f"Falha de conexão com o Google Docs: {exc}") from exc

    if resp.status_code != 200 or "text/html" in resp.headers.get("Content-Type", ""):
        return None
    text = resp.content.decode("utf-8", errors="replace").lstrip("\ufeff")
    return text if text.strip() else None


def clean_markdown(text: str) -> str:
    text = re.sub(r"^\[image\d+\]:.*$", "", text, flags=re.M)          # imagens embutidas
    text = re.sub(r"!\[[^\]]*\]\[image\d+\]|!\[[^\]]*\]\(data:[^)]*\)", "", text)
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|>~<])", r"\1", text)       # remove escapes
    return text


@st.cache_data(ttl=DOC_CACHE_TTL, show_spinner=False)
def load_google_doc(doc_id: str) -> dict:
    """Lê o documento preferindo Markdown (preserva títulos e tabelas)."""
    raw = fetch_export(doc_id, "md")
    structured = raw is not None
    if raw is None:
        raw = fetch_export(doc_id, "txt")
    if raw is None:
        raise DocumentError(
            "Não foi possível ler o documento. Verifique o ID e se o compartilhamento "
            "está como 'Qualquer pessoa com o link pode ler'."
        )

    text = clean_markdown(raw) if structured else raw
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        raise DocumentError("O documento está vazio.")
    return {"text": text, "loaded_at": datetime.now().strftime("%d/%m/%Y às %H:%M")}


# ---------------------------------------------------------------------------
# Divisão por seções, busca híbrida (semântica + palavras-chave)
# ---------------------------------------------------------------------------
HEADING_MD = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
HEADING_NUM = re.compile(r"^((\d+(\.\d+)*)[\.\)]?|[IVXLC]+[\.\)]|CAP[ÍI]TULO|SE[ÇC][ÃA]O)\s+\S", re.I)
STOPWORDS = set(
    "a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sobre entre e ou "
    "que se ao aos ser sao foi como qual quais quando onde quem mais menos ja nao sim ha ter tem "
    "isso isto esse essa este esta seu sua seus suas pelo pela pelos pelas".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", normalize(text)) if len(t) > 1 and t not in STOPWORDS]


def heading_info(line: str, has_md: bool) -> tuple[int, str] | None:
    line = line.strip()
    m = HEADING_MD.match(line)
    if m:
        return len(m.group(1)), re.sub(r"[*_`]", "", m.group(2)).strip()
    if has_md or not line or len(line) > 100 or line.endswith((".", ";", ",", ":")):
        return None
    if line.isupper() and len(line) > 3:
        return 1, line
    n = HEADING_NUM.match(line)
    if n:
        number = n.group(2) or ""
        return min(1 + number.count("."), 4), line
    return None


def split_into_sections(text: str) -> list[tuple[str, list[str]]]:
    lines = text.split("\n")
    has_md = any(HEADING_MD.match(l.strip()) for l in lines)
    sections, stack, body = [], [], []

    def flush():
        if any(b.strip() for b in body):
            sections.append((" > ".join(t for _, t in stack), [b for b in body if b.strip()]))

    for line in lines:
        info = heading_info(line, has_md)
        if info:
            flush()
            body = []
            level, title = info
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            body.append(line)
    flush()
    return sections


def split_into_chunks(text: str) -> list[str]:
    chunks = []
    for path, lines in split_into_sections(text):
        prefix = f"[Seção: {path}]\n" if path else "[Início do documento]\n"
        current = ""
        for para in (l.strip() for l in lines):
            while len(para) > CHUNK_SIZE:
                cut = para.rfind(" ", 0, CHUNK_SIZE)
                cut = cut if cut > 0 else CHUNK_SIZE
                piece, para = para[:cut], para[cut:].strip()
                if current:
                    chunks.append(prefix + current)
                    current = ""
                chunks.append(prefix + piece)
            if len(current) + len(para) + 1 <= CHUNK_SIZE:
                current = f"{current}\n{para}".strip()
            else:
                chunks.append(prefix + current)
                tail = current[-CHUNK_OVERLAP:] if CHUNK_OVERLAP else ""
                current = f"{tail}\n{para}".strip()
        if current:
            chunks.append(prefix + current)
    return [c for c in chunks if c.strip()]


def embed_texts(client: OpenAI, texts: list[str]) -> np.ndarray:
    vectors = []
    for i in range(0, len(texts), 100):
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts[i : i + 100])
        vectors.extend(item.embedding for item in resp.data)
    arr = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


@st.cache_data(ttl=DOC_CACHE_TTL * 6, show_spinner=False)
def build_index(_client: OpenAI, text_hash: str, model: str, text: str) -> dict:
    chunks = split_into_chunks(text)
    tfs = [Counter(tokenize(c)) for c in chunks]
    df = Counter()
    for tf in tfs:
        df.update(tf.keys())
    lengths = [sum(tf.values()) for tf in tfs]
    return {
        "chunks": chunks,
        "vectors": embed_texts(_client, chunks),
        "tfs": tfs,
        "df": df,
        "lengths": lengths,
        "avgdl": (sum(lengths) / max(len(lengths), 1)) or 1.0,
    }


def bm25_scores(index: dict, query_tokens: list[str], k1: float = 1.4, b: float = 0.75) -> np.ndarray:
    n_docs = len(index["chunks"])
    scores = np.zeros(n_docs)
    for term in set(query_tokens):
        n = index["df"].get(term, 0)
        if not n:
            continue
        idf = math.log(1 + (n_docs - n + 0.5) / (n + 0.5))
        for i, tf in enumerate(index["tfs"]):
            f = tf.get(term, 0)
            if f:
                denom = f + k1 * (1 - b + b * index["lengths"][i] / index["avgdl"])
                scores[i] += idf * f * (k1 + 1) / denom
    return scores


def rewrite_queries(client: OpenAI, history: list[dict], question: str) -> list[str]:
    """Gera consultas de busca autônomas (resolve 'e o prazo disso?') e variações."""
    convo = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in history[-4:])
    prompt = (
        "Você prepara consultas de busca em um documento institucional sobre gestão de suprimentos "
        "de um tribunal. Com base na conversa e na última pergunta, gere de 2 a 4 consultas curtas "
        "em português, autossuficientes, com termos-chave e sinônimos que provavelmente aparecem "
        'no documento. Responda apenas JSON: {"queries": ["...", "..."]}.\n\n'
        f"Conversa:\n{convo or '(início)'}\n\nÚltima pergunta: {question}"
    )
    try:
        resp = client.chat.completions.create(
            model=REWRITE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        data = json.loads(resp.choices[0].message.content)
        extra = [q.strip() for q in data.get("queries", []) if isinstance(q, str) and q.strip()]
    except Exception:  # noqa: BLE001
        extra = []
    return [question] + extra[:4]


def retrieve(client: OpenAI, index: dict, queries: list[str]) -> list[str]:
    qvecs = embed_texts(client, queries)
    fused: dict[int, float] = defaultdict(float)
    for qi, q in enumerate(queries):
        dense = index["vectors"] @ qvecs[qi]
        for rank, i in enumerate(np.argsort(dense)[::-1][:30]):
            fused[int(i)] += 1 / (60 + rank)
        bm = bm25_scores(index, tokenize(q))
        for rank, i in enumerate(np.argsort(bm)[::-1][:30]):
            if bm[i] > 0:
                fused[int(i)] += 1 / (60 + rank)

    ranked = sorted(fused, key=fused.get, reverse=True)
    top = ranked[:TOP_K]
    selected = set(top)
    for i in top[:3]:  # inclui o trecho seguinte dos melhores, para não cortar listas e etapas
        if i + 1 < len(index["chunks"]):
            selected.add(i + 1)
    return [index["chunks"][i] for i in sorted(selected)]


def build_context(client: OpenAI, doc_text: str, index: dict | None, history: list[dict], question: str) -> str:
    if index is None:
        return f"CONTEXTO - DOCUMENTO COMPLETO DA COORDENADORIA:\n\n{doc_text}"
    passages = retrieve(client, index, rewrite_queries(client, history, question))
    return (
        "CONTEXTO - TRECHOS DO DOCUMENTO DA COORDENADORIA mais relacionados à pergunta "
        "(cada trecho indica a seção de origem; se a resposta não estiver nestes trechos, "
        "diga que não consta no documento):\n\n" + "\n\n---\n\n".join(passages)
    )


# ---------------------------------------------------------------------------
# Resposta
# ---------------------------------------------------------------------------
def stream_answer(client: OpenAI, context: str, history: list[dict], question: str, user: dict):
    user_info = (
        f"Usuário atual: {user['nome']} (cargo: {user['cargo']}; setor: {user['setor']}). "
        "Use essas informações apenas para adequar o tratamento, sem inventar nada além do documento."
    )
    # O contexto vem antes do histórico para aproveitar o cache de prompt da OpenAI.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": context},
        {"role": "system", "content": user_info},
    ]
    messages.extend(history[-(MAX_HISTORY_TURNS * 2):])
    messages.append({"role": "user", "content": question})

    kwargs = dict(model=OPENAI_MODEL, messages=messages, stream=True)
    try:
        stream = client.chat.completions.create(temperature=0.1, **kwargs)
    except BadRequestError:  # alguns modelos não aceitam o parâmetro temperature
        stream = client.chat.completions.create(**kwargs)

    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def friendly_error(exc: Exception) -> str:
    name = type(exc).__name__
    if name == "AuthenticationError":
        return "Falha de autenticação do serviço de IA. Contate o administrador do sistema."
    if name == "RateLimitError":
        return "Limite de uso do serviço de IA atingido. Tente novamente em alguns instantes."
    if name in ("APIConnectionError", "APITimeoutError"):
        return "Falha de conexão com o serviço de IA. Tente novamente."
    return f"Erro ao consultar o serviço de IA: {exc}"


# ---------------------------------------------------------------------------
# Cadastro de conhecimento (escrita no Google Docs)
# ---------------------------------------------------------------------------
KNOWLEDGE_PROMPT = """Você redige conteúdo para o documento oficial da Coordenadoria de Gestão de \
Suprimentos do Tribunal de Justiça do Estado do Ceará (TJCE). Receberá um assunto e um texto bruto \
e deve produzir uma seção profissional pronta para o documento.

Regras:
1. Use SOMENTE as informações fornecidas. Não invente fatos, números, prazos, valores, normas, \
nomes ou responsáveis. Se algo estiver incompleto, mantenha como está, sem completar.
2. Preserve integralmente números, datas, valores, siglas, nomes de sistemas e referências normativas.
3. Linguagem formal, clara, objetiva e impessoal, em português do Brasil, com ortografia e \
gramática corretas.
4. Estruture o texto: um título objetivo; parágrafos curtos; itens em lista com "- " no início da \
linha; procedimentos em passos numerados ("1. ", "2. ", ...).
5. Sem emojis, sem negrito, sem markdown além de "- " e "1. ".
Responda apenas JSON no formato: {"titulo": "...", "corpo": "..."}. O corpo deve usar quebras de \
linha entre parágrafos, itens e passos."""


def draft_knowledge(client: OpenAI, titulo: str, texto: str) -> dict:
    messages = [
        {"role": "system", "content": KNOWLEDGE_PROMPT},
        {"role": "user", "content": f"Assunto informado: {titulo or '(não informado)'}\n\nTexto bruto:\n{texto}"},
    ]
    kwargs = dict(model=OPENAI_MODEL, messages=messages, response_format={"type": "json_object"})
    try:
        resp = client.chat.completions.create(temperature=0.2, **kwargs)
    except BadRequestError:
        resp = client.chat.completions.create(**kwargs)
    data = json.loads(resp.choices[0].message.content)
    result = {"titulo": str(data.get("titulo", "")).strip(), "corpo": str(data.get("corpo", "")).strip()}
    if not result["corpo"]:
        raise ValueError("A IA não retornou conteúdo.")
    return result


def u16len(text: str) -> int:
    """Tamanho em unidades UTF-16 (índices usados pela API do Google Docs)."""
    return len(text.encode("utf-16-le")) // 2


def parse_body(body: str) -> list[tuple[str, str]]:
    items = []
    for line in body.splitlines():
        line = re.sub(r"\*\*|__|`", "", line).strip()
        if not line:
            continue
        if re.match(r"^[-•*]\s+", line):
            items.append(("b", re.sub(r"^[-•*]\s+", "", line)))
        elif re.match(r"^\d+[\.\)]\s+", line):
            items.append(("n", re.sub(r"^\d+[\.\)]\s+", "", line)))
        else:
            items.append(("p", line))
    return items


def build_doc_requests(insert_at: int, title: str, body: str, meta: str) -> list[dict]:
    """Monta as requisições da API do Docs para acrescentar uma seção ao final."""
    paragraphs = [("title", title)] + parse_body(body) + [("meta", meta)]
    full_text = "\n" + "\n".join(t for _, t in paragraphs)

    ranges, pos = [], insert_at + 1
    for kind, text in paragraphs:
        end = pos + u16len(text)
        ranges.append((kind, pos, end))
        pos = end + 1
    whole = {"startIndex": ranges[0][1], "endIndex": ranges[-1][2]}

    reqs = [
        {"insertText": {"location": {"index": insert_at}, "text": full_text}},
        {"deleteParagraphBullets": {"range": whole}},
        {"updateParagraphStyle": {"range": whole, "paragraphStyle": {"namedStyleType": "NORMAL_TEXT"},
                                  "fields": "namedStyleType"}},
        {"updateTextStyle": {"range": whole, "textStyle": {},
                             "fields": "bold,italic,underline,strikethrough,fontSize,foregroundColor,backgroundColor"}},
        {"updateParagraphStyle": {"range": {"startIndex": ranges[0][1], "endIndex": ranges[0][2]},
                                  "paragraphStyle": {"namedStyleType": DOC_HEADING_STYLE},
                                  "fields": "namedStyleType"}},
    ]

    # Listas: agrupa itens consecutivos do mesmo tipo
    i = 0
    while i < len(ranges):
        kind, start, end = ranges[i]
        if kind in ("b", "n"):
            j = i
            while j + 1 < len(ranges) and ranges[j + 1][0] == kind:
                j += 1
            preset = "BULLET_DISC_CIRCLE_SQUARE" if kind == "b" else "NUMBERED_DECIMAL_ALPHA_ROMAN"
            reqs.append({"createParagraphBullets": {
                "range": {"startIndex": start, "endIndex": ranges[j][2]}, "bulletPreset": preset}})
            i = j
        i += 1

    _, m_start, m_end = ranges[-1]
    reqs.append({"updateTextStyle": {
        "range": {"startIndex": m_start, "endIndex": m_end},
        "textStyle": {"italic": True, "fontSize": {"magnitude": 9, "unit": "PT"},
                      "foregroundColor": {"color": {"rgbColor": {"red": .4, "green": .4, "blue": .4}}}},
        "fields": "italic,fontSize,foregroundColor"}})
    return reqs


def docs_session():
    info = service_account_info()
    if not info:
        raise DocumentError(
            "Escrita no Google Docs não configurada. Defina a conta de serviço "
            "(gcp_service_account) nos secrets e compartilhe o documento com ela como Editor."
        )
    try:
        from google.auth.transport.requests import AuthorizedSession, Request
        from google.oauth2 import service_account
    except ImportError as exc:
        raise DocumentError("Dependência 'google-auth' não instalada.") from exc

    creds = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/documents"]
    )
    base = requests.Session()
    base.verify = ssl_verify()
    session = AuthorizedSession(creds, auth_request=Request(session=base))
    session.verify = ssl_verify()
    return session, info.get("client_email", "a conta de serviço")


def docs_error(resp, email: str) -> DocumentError:
    try:
        detail = resp.json().get("error", {}).get("message", "")
    except ValueError:
        detail = ""
    if resp.status_code in (403, 404):
        return DocumentError(
            f"Sem permissão para editar o documento. Compartilhe o Google Docs com {email} como "
            f"Editor e confirme que a Google Docs API está ativada no projeto. ({detail})"
        )
    return DocumentError(f"Erro do Google Docs ({resp.status_code}): {detail}")


def meta_line(user: dict) -> str:
    return (
        f"Registrado em {datetime.now().strftime('%d/%m/%Y')} por {user['nome']} "
        f"({user['cargo']}, {user['setor']})."
    )


def append_via_docs_api(doc_id: str, title: str, body: str, user: dict):
    session, email = docs_session()
    base_url = f"https://docs.googleapis.com/v1/documents/{doc_id}"
    try:
        resp = session.get(base_url, params={"fields": "body(content(endIndex))"}, timeout=30)
        if resp.status_code != 200:
            raise docs_error(resp, email)
        insert_at = resp.json()["body"]["content"][-1]["endIndex"] - 1

        reqs = build_doc_requests(insert_at, title, body, meta_line(user))
        resp = session.post(f"{base_url}:batchUpdate", json={"requests": reqs}, timeout=60)
        if resp.status_code != 200:
            raise docs_error(resp, email)
    except requests.RequestException as exc:
        raise DocumentError(f"Falha de conexão com o Google Docs: {exc}") from exc


def append_via_apps_script(title: str, body: str, user: dict):
    """Envia o conteúdo a um Google Apps Script (executa como dono do documento)."""
    payload = {
        "token": APPS_SCRIPT_TOKEN,
        "titulo": title,
        "itens": [{"tipo": k, "texto": t} for k, t in parse_body(body)],
        "meta": meta_line(user),
    }
    try:
        resp = requests.post(APPS_SCRIPT_URL, json=payload, timeout=90, verify=ssl_verify())
    except requests.exceptions.SSLError as exc:
        raise DocumentError(f"Erro de certificado SSL ao acessar o Google Apps Script: {exc}") from exc
    except requests.RequestException as exc:
        raise DocumentError(f"Falha de conexão com o Google Apps Script: {exc}") from exc

    try:
        data = resp.json()
    except ValueError as exc:
        raise DocumentError(
            "Resposta inválida do Apps Script. Confirme a implantação como aplicativo da Web, "
            "executando como você e com acesso para 'Qualquer pessoa'."
        ) from exc
    if not data.get("ok"):
        raise DocumentError(data.get("erro") or "O Apps Script não conseguiu gravar no documento.")


def append_knowledge(doc_id: str, title: str, body: str, user: dict):
    if APPS_SCRIPT_URL:
        append_via_apps_script(title, body, user)
    else:
        append_via_docs_api(doc_id, title, body, user)


def set_kn_message(kind: str, text: str):
    st.session_state["kn_msg"] = (kind, text)


def generate_draft():
    titulo = st.session_state.get("kn_title", "").strip()
    raw = st.session_state.get("kn_raw", "").strip()
    if len(raw) < 20:
        set_kn_message("error", "Descreva o conhecimento com mais detalhes (mínimo de 20 caracteres).")
        return
    try:
        draft = draft_knowledge(get_client(), titulo, raw)
    except OpenAIError as exc:
        set_kn_message("error", friendly_error(exc))
        return
    except Exception:  # noqa: BLE001
        set_kn_message("error", "Não foi possível gerar o texto. Tente novamente.")
        return
    st.session_state["kn_draft_title"] = draft["titulo"] or titulo
    st.session_state["kn_draft_body"] = draft["corpo"]
    st.session_state["kn_has_draft"] = True
    st.session_state["kn_confirm"] = False


def discard_draft():
    st.session_state["kn_has_draft"] = False
    st.session_state["kn_confirm"] = False


def publish_knowledge():
    user = st.session_state.get("user", {})
    if not user.get("admin"):
        set_kn_message("error", "Você não tem permissão para adicionar conhecimento.")
        return
    title = st.session_state.get("kn_draft_title", "").strip()
    body = st.session_state.get("kn_draft_body", "").strip()
    if not title or not body:
        set_kn_message("error", "Título e conteúdo são obrigatórios.")
        return

    doc_id = extract_id(GOOGLE_DOC, "document")
    try:
        append_knowledge(doc_id, title, body, user)
    except DocumentError as exc:
        set_kn_message("error", str(exc))
        return

    # Renova a base para o assistente já usar o novo conteúdo
    load_google_doc.clear()
    build_index.clear()
    time.sleep(1.5)
    try:
        fresh = load_google_doc(doc_id)
        found = normalize(title) in normalize(fresh["text"])
    except DocumentError:
        found = False

    for key in ("kn_title", "kn_raw", "kn_draft_title", "kn_draft_body"):
        st.session_state[key] = ""
    st.session_state["kn_has_draft"] = False
    st.session_state["kn_confirm"] = False
    if found:
        set_kn_message("success", "Conhecimento publicado no documento e já disponível para o assistente.")
    else:
        set_kn_message(
            "warning",
            "Conhecimento publicado no documento. A leitura pode levar alguns instantes; "
            "se necessário, use 'Atualizar base de conhecimento' no menu.",
        )


def render_knowledge_form(user: dict):
    msg = st.session_state.pop("kn_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])

    st.markdown(
        '<div class="card-sub">Informe o conteúdo em linguagem simples. O sistema redige o texto de forma '
        "profissional, você revisa e, ao publicar, ele é acrescentado ao documento oficial. "
        "O assistente passa a usar a nova informação imediatamente.</div>",
        unsafe_allow_html=True,
    )

    if not (APPS_SCRIPT_URL or service_account_info()):
        st.error(
            "Para publicar no Google Docs, configure APPS_SCRIPT_URL e APPS_SCRIPT_TOKEN "
            "(Google Apps Script) ou a conta de serviço (gcp_service_account) nos secrets."
        )
        return

    st.text_input("Assunto", key="kn_title", max_chars=150,
                  placeholder="Ex.: Prazo para solicitação de material de expediente")
    st.text_area("Conteúdo", key="kn_raw", height=200, max_chars=MAX_KNOWLEDGE_RAW,
                 placeholder="Escreva aqui a informação, orientação ou procedimento que deve constar no documento.")
    st.button("Gerar texto profissional", key="kn_generate", on_click=generate_draft)

    if st.session_state.get("kn_has_draft"):
        st.divider()
        st.markdown('<div class="card-title">Revisão do texto</div>'
                    '<div class="card-sub">Ajuste o que for necessário. Use "- " para itens e "1. " '
                    "para passos numerados.</div>", unsafe_allow_html=True)
        st.text_input("Título", key="kn_draft_title", max_chars=200)
        st.text_area("Texto", key="kn_draft_body", height=300, max_chars=MAX_KNOWLEDGE_BODY)
        st.checkbox("Revisei o texto e confirmo a publicação no documento oficial.", key="kn_confirm")
        b1, b2, _ = st.columns([1.3, 1, 4])
        with b1:
            st.button("Publicar no documento", key="kn_publish", on_click=publish_knowledge,
                      disabled=not st.session_state.get("kn_confirm", False))
        with b2:
            st.button("Descartar", key="kn_discard", on_click=discard_draft)


# ---------------------------------------------------------------------------
# Telas
# ---------------------------------------------------------------------------
@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=OPENAI_API_KEY,
        timeout=60,
        max_retries=2,
        http_client=httpx.Client(verify=ssl_verify(), timeout=60),
    )


def render_login():
    render_banner()
    _, col, _ = st.columns([1, 1.1, 1])
    with col:
        notice = st.session_state.pop("login_notice", None)
        if notice:
            st.warning(notice)
        with st.container(key="login_card"):
            st.markdown(
                '<div class="card-title">Acesso ao sistema</div>'
                '<div class="card-sub">Informe suas credenciais para continuar.</div>',
                unsafe_allow_html=True,
            )
            with st.form("login"):
                usuario = st.text_input("Usuário")
                senha = st.text_input("Senha", type="password")
                entrar = st.form_submit_button("Entrar", type="primary")
            if entrar:
                user, error = authenticate(usuario, senha)
                if error:
                    st.error(error)
                else:
                    st.session_state["user"] = user
                    st.session_state["last_activity"] = time.time()
                    st.session_state["last_check"] = time.time()
                    st.session_state["messages"] = []
                    st.rerun()
        st.markdown(
            f'<div class="footnote">{APP_ORG} &middot; {APP_ORG_FULL}</div>',
            unsafe_allow_html=True,
        )


def toggle(key: str):
    st.session_state[key] = not st.session_state.get(key, False)


def refresh_knowledge():
    load_google_doc.clear()
    build_index.clear()


def clear_chat():
    st.session_state["messages"] = []


def render_sidebar(user: dict):
    with st.sidebar:
        st.markdown(
            f'<div class="user-card"><div class="n">{user["nome"]}</div>'
            f'<div class="d">{user["cargo"]}</div><div class="d">{user["setor"]}</div></div>',
            unsafe_allow_html=True,
        )
        st.button("Atualizar base de conhecimento", key="sb_refresh", on_click=refresh_knowledge)
        st.button("Limpar conversa", key="sb_clear", on_click=clear_chat)
        st.button("Sair do sistema", key="sb_logout", on_click=logout)
        st.divider()
        st.button("Fechar menu", key="sb_close", on_click=toggle, args=("show_menu",))


def render_info(doc: dict):
    st.markdown(
        f"""
<div class="obs">
<h4>Sobre o assistente</h4>
<p>Assistente virtual da {APP_ORG}, criado para apoiar servidores e colaboradores
com dúvidas sobre rotinas, procedimentos e orientações da coordenadoria.</p>

<h4>Como as respostas são geradas</h4>
<p>O assistente consulta o documento institucional da coordenadoria e responde somente com base
no conteúdo dele. Quando a informação não consta no documento, o assistente informa isso e orienta
a procurar a coordenadoria, sem inventar dados, prazos ou procedimentos.</p>

<h4>Base de conhecimento</h4>
<p>Documento institucional mantido pela coordenadoria. A leitura é renovada automaticamente a cada
10 minutos. Extensão aproximada: <b>{max(1, round(len(doc["text"]) / 3000))} páginas</b>. Última leitura: <b>{doc["loaded_at"]}</b>.</p>

<h4>Boas práticas de uso</h4>
<ul>
<li>Formule perguntas claras e específicas para obter respostas mais precisas.</li>
<li>Confirme informações importantes com a coordenadoria antes de tomar decisões.</li>
<li>Não informe dados pessoais, sigilosos ou números de processos nas perguntas.</li>
<li>As respostas não substituem normas, portarias e orientações formais do tribunal.</li>
</ul>

<h4>Privacidade e acesso</h4>
<p>O acesso é restrito a usuários cadastrados e ativos. As perguntas são processadas por um serviço
de inteligência artificial externo para gerar as respostas.</p>

<h4>Versão e suporte</h4>
<p>Versão {APP_VERSION}. Em caso de dúvidas ou problemas, contate: {CONTACT_INFO}.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_observations(doc: dict, user: dict):
    with st.container(key="obs_card"):
        st.markdown(
            '<div class="card-title">Observações</div>'
            '<div class="card-sub">Informações sobre o funcionamento do assistente.</div>',
            unsafe_allow_html=True,
        )
        if user.get("admin"):
            tab_info, tab_add = st.tabs(["Informações do assistente", "Adicionar conhecimento"])
            with tab_info:
                render_info(doc)
            with tab_add:
                render_knowledge_form(user)
        else:
            render_info(doc)
        st.button("Fechar observações", key="obs_close", on_click=toggle, args=("show_obs",))


def render_message(role: str, content: str, key: str):
    label = "Você" if role == "user" else "Assistente"
    with st.container(key=key):
        st.markdown(f'<div class="msg-label">{label}</div>', unsafe_allow_html=True)
        st.markdown(content)


def render_app():
    user = st.session_state["user"]

    if not OPENAI_API_KEY or not GOOGLE_DOC:
        render_banner()
        st.error("Configuração incompleta. Defina OPENAI_API_KEY e GOOGLE_DOC_ID.")
        st.stop()

    client = get_client()

    render_banner()

    # Barra de ações
    c1, c2, c3 = st.columns([6, 1.2, 1])
    with c1:
        first_name = user["nome"].split()[0] if user["nome"] else user["usuario"]
        st.markdown(
            f'<div class="hello">Olá, <b>{first_name}</b>. Como posso ajudar?</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.button("Observações", key="btn_obs", on_click=toggle, args=("show_obs",))
    with c3:
        st.button("Menu", key="btn_menu", on_click=toggle, args=("show_menu",))

    if st.session_state.get("show_menu"):
        render_sidebar(user)

    # Documento
    try:
        with st.spinner("Carregando base de conhecimento..."):
            doc = load_google_doc(extract_id(GOOGLE_DOC, "document"))
    except DocumentError as exc:
        st.error(str(exc))
        st.stop()

    doc_text = doc["text"]
    index = None
    if len(doc_text) > FULL_DOC_LIMIT:
        try:
            with st.spinner("Preparando base de conhecimento (pode levar alguns instantes)..."):
                text_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()
                index = build_index(client, text_hash, EMBEDDING_MODEL, doc_text)
        except OpenAIError as exc:
            st.error(friendly_error(exc))
            st.stop()

    if st.session_state.get("show_obs"):
        render_observations(doc, user)

    st.session_state.setdefault("messages", [])
    history_area = st.container()

    with st.container(key="ask_card"):
        with st.form("pergunta", clear_on_submit=True):
            question = st.text_area(
                "Digite sua pergunta",
                height=150,
                max_chars=MAX_QUESTION_CHARS,
                placeholder="Ex.: Qual o procedimento para solicitar a aquisição de material de consumo?",
            )
            enviar = st.form_submit_button("Enviar", type="primary")

    with history_area:
        messages = st.session_state["messages"]
        if not messages and not (enviar and question.strip()):
            st.markdown(
                '<div class="empty-state">Nenhuma pergunta ainda. '
                "Digite sua dúvida no campo abaixo para começar.</div>",
                unsafe_allow_html=True,
            )
        for i, msg in enumerate(messages):
            render_message(msg["role"], msg["content"], key=f"msg_{msg['role']}_{i}")

        if enviar and question.strip():
            question = question.strip()
            render_message("user", question, key="msg_user_live")
            with st.container(key="msg_assistant_live"):
                st.markdown('<div class="msg-label">Assistente</div>', unsafe_allow_html=True)
                placeholder = st.empty()
                try:
                    answer = ""
                    with placeholder.container():
                        with st.spinner("Consultando o documento..."):
                            context = build_context(client, doc_text, index, messages, question)
                            gen = stream_answer(client, context, messages, question, user)
                            first = next(gen, "")
                    answer = first
                    for piece in gen:
                        answer += piece
                        placeholder.markdown(answer)
                    placeholder.markdown(answer)

                    messages.append({"role": "user", "content": question})
                    messages.append({"role": "assistant", "content": answer})
                except OpenAIError as exc:
                    placeholder.error(friendly_error(exc))
                except Exception as exc:  # noqa: BLE001
                    placeholder.error(f"Erro inesperado: {exc}")
        elif enviar:
            st.warning("Digite uma pergunta antes de enviar.")

    st.markdown(
        f'<div class="footnote">As respostas são geradas por inteligência artificial com base no '
        f"documento institucional e devem ser conferidas. &middot; {APP_ORG} &middot; {APP_ORG_FULL}</div>",
        unsafe_allow_html=True,
    )


def main():
    inject_css()

    if not GOOGLE_SHEET:
        render_banner()
        st.error("Configuração incompleta. Defina GOOGLE_SHEET_ID nos secrets.")
        st.stop()

    if "user" not in st.session_state or not session_is_valid():
        render_login()
        return

    render_app()


main()