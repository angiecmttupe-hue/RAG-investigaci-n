# -*- coding: utf-8 -*-
"""
RAG INVESTIGACIÓN — Conectividad y seguridad ciudadana (Nariño 2019-2023)
Versión para Streamlit Cloud (autenticación con cuenta de servicio).
"""

import os, re, gc, json, time, warnings, ctypes
from pathlib import Path
from collections import defaultdict
from threading import RLock
from io import BytesIO

warnings.filterwarnings("ignore")

import numpy as np
import torch
import streamlit as st
import fitz
import faiss
from tqdm.auto import tqdm
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# -------------------- CONFIGURACIÓN --------------------
BASE_DIR = Path("/tmp/rag_chat")
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_FILE = CACHE_DIR / "biblioteca.json"

# Se puede sobrescribir desde st.secrets["DRIVE_FOLDER_ID"]
DRIVE_FOLDER_ID_DEFAULT = "1H4A1tUiUJDosnifmpHWY2TFTzNDTf1TQ"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

CHUNK_SIZE = 140
CHUNK_OVERLAP = 25
TOP_K_SEMANTIC = 6
TOP_K_BM25 = 6
TOP_K_FINAL = 4
MAX_INPUT_TOKENS = 1536
MAX_NEW_TOKENS = 220

def liberar_memoria():
    """Fuerza al recolector de basura y devuelve memoria libre al sistema operativo."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    try:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
    except Exception:
        pass

TEXT_EXTENSIONS = {".py", ".txt", ".md", ".csv", ".r", ".json"}


def obtener_folder_id():
    try:
        return st.secrets.get("DRIVE_FOLDER_ID", DRIVE_FOLDER_ID_DEFAULT)
    except Exception:
        return DRIVE_FOLDER_ID_DEFAULT


# -------------------- ESTADO (persistente entre reruns) --------------------
class RAGSystem:
    def __init__(self):
        self.drive = None
        self.embedder = None
        self.tokenizer = None
        self.model = None
        self.index = None
        self.bm25 = None
        self.documents = []
        self.model_loaded = False
        self.index_loaded = False
        self.lock = RLock()
        self.model_lock = RLock()
        self.last_sync = None
        self.auto_sync_done = False
        self.stats = {"pdf_files": 0, "text_files": 0, "chunks": 0, "pages": 0, "ocr_pages": 0, "subjects": 0}


@st.cache_resource(show_spinner=False)
def get_rag():
    # Streamlit re-ejecuta el script en cada interacción; cache_resource
    # conserva el objeto (índices, modelos) entre ejecuciones.
    return RAGSystem()


RAG = get_rag()


# -------------------- DRIVE --------------------
def conectar_drive():
    if RAG.drive is not None:
        return RAG.drive
    if "gcp_service_account" not in st.secrets:
        raise RuntimeError(
            "Falta el secreto 'gcp_service_account'. Configúralo en Manage app → Settings → Secrets."
        )
    info = dict(st.secrets["gcp_service_account"])
    creds = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    RAG.drive = build("drive", "v3", credentials=creds, cache_discovery=False)
    return RAG.drive


def listar_archivos_drive():
    service = conectar_drive()
    archivos = []

    def explorar(carpeta_id):
        page_token = None
        while True:
            resultado = service.files().list(
                q=f"'{carpeta_id}' in parents and trashed=false",
                fields="nextPageToken,files(id,name,mimeType,size,modifiedTime)",
                pageSize=1000,
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            ).execute()

            for archivo in resultado.get("files", []):
                mime = archivo.get("mimeType", "")
                nombre = archivo.get("name", "")
                nombre_lower = nombre.lower()

                if mime == "application/vnd.google-apps.folder":
                    explorar(archivo["id"])
                    continue

                es_pdf = (
                    mime == "application/pdf"
                    or nombre_lower.endswith(".pdf")
                    or "pdf" in mime.lower()
                )
                if es_pdf:
                    archivos.append({**archivo, "tipo": "pdf"})
                    continue

                ext = Path(nombre_lower).suffix
                if ext in TEXT_EXTENSIONS or mime.startswith("text/"):
                    archivos.append({**archivo, "tipo": "texto"})

            page_token = resultado.get("nextPageToken")
            if not page_token:
                break

    explorar(obtener_folder_id())
    return archivos


def descargar_archivo(file_id):
    service = conectar_drive()
    request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    buffer = BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buffer.getvalue()


# -------------------- EXTRACCIÓN --------------------
def extraer_texto_pdf(pdf_bytes):
    textos, paginas, paginas_ocr = [], 0, 0
    documento = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for pagina in documento:
            paginas += 1
            texto = pagina.get_text("text").strip()
            if len(texto) < 40 and OCR_AVAILABLE:
                try:
                    pix = pagina.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    imagen = Image.open(BytesIO(pix.tobytes("png")))
                    texto_ocr = pytesseract.image_to_string(imagen, lang="spa+eng").strip()
                    if len(texto_ocr) > len(texto):
                        texto = texto_ocr
                        paginas_ocr += 1
                    del pix, imagen
                except Exception:
                    pass
            if texto:
                textos.append({"page": paginas, "text": texto})
    finally:
        documento.close()
    return textos, paginas, paginas_ocr


def extraer_texto_plano(contenido_bytes, nombre_archivo):
    try:
        try:
            texto = contenido_bytes.decode("utf-8")
        except UnicodeDecodeError:
            texto = contenido_bytes.decode("latin-1", errors="ignore")
        texto = texto.strip()
        if not texto:
            return [], 0, 0

        if nombre_archivo.lower().endswith((".py", ".r")):
            encabezado = (
                f"CÓDIGO FUENTE DE LA INVESTIGACIÓN\n"
                f"Archivo: {nombre_archivo}\n"
                f"Título: Conectividad y seguridad ciudadana: efecto de la penetración de internet fijo "
                f"sobre la tasa de homicidios en los municipios del departamento de Nariño (2019-2023)\n\n"
            )
            texto = encabezado + texto

        return [{"page": 1, "text": texto}], 1, 0
    except Exception as e:
        print(f"Error leyendo {nombre_archivo}: {e}")
        return [], 0, 0


def limpiar_texto(texto):
    texto = texto.replace("\x00", " ")
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def fragmentar_texto(texto):
    palabras = limpiar_texto(texto).split()
    if not palabras:
        return []
    fragmentos = []
    paso = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
    for inicio in range(0, len(palabras), paso):
        fin = inicio + CHUNK_SIZE
        fragmento = " ".join(palabras[inicio:fin]).strip()
        if len(fragmento) >= 50:
            fragmentos.append(fragmento)
        if fin >= len(palabras):
            break
    return fragmentos


# -------------------- CACHÉ --------------------
def cargar_cache():
    if not CACHE_FILE.exists():
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def guardar_cache(data):
    temporal = CACHE_FILE.with_suffix(".tmp")
    with open(temporal, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    temporal.replace(CACHE_FILE)


# -------------------- EMBEDDINGS E ÍNDICES --------------------
def cargar_embedder():
    if RAG.embedder is not None:
        return RAG.embedder
    RAG.embedder = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
    return RAG.embedder


def construir_indices():
    if not RAG.documents:
        RAG.index = RAG.bm25 = None
        RAG.index_loaded = False
        return

    textos = [d["text"] for d in RAG.documents]
    embedder = cargar_embedder()
    embeddings = embedder.encode(
        textos,
        batch_size=64 if DEVICE == "cuda" else 16,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    indice = faiss.IndexFlatIP(embeddings.shape[1])
    indice.add(embeddings)

    tokenized = [re.findall(r"\w+", t.lower()) for t in textos]
    RAG.index = indice
    RAG.bm25 = BM25Okapi(tokenized)
    RAG.index_loaded = True
    RAG.stats["chunks"] = len(textos)
    del embeddings, tokenized
    liberar_memoria()


def aplicar_cache_a_estado(cache):
    documentos = []
    total_paginas = total_ocr = n_pdf = n_texto = 0
    for item in cache.values():
        documentos.extend(item.get("chunks", []))
        total_paginas += item.get("pages", 0)
        total_ocr += item.get("ocr_pages", 0)
        if item.get("tipo") == "pdf":
            n_pdf += 1
        else:
            n_texto += 1

    RAG.documents = documentos
    RAG.stats = {
        "pdf_files": n_pdf,
        "text_files": n_texto,
        "chunks": len(documentos),
        "pages": total_paginas,
        "ocr_pages": total_ocr,
        "subjects": len({d["file_id"] for d in documentos}),
    }
    return n_pdf, n_texto, len(documentos)


def cargar_desde_cache_local():
    """Reconstruye índices desde la caché en disco, sin tocar Drive."""
    with RAG.lock:
        if RAG.index_loaded:
            return
        cache = cargar_cache()
        if cache:
            aplicar_cache_a_estado(cache)
            construir_indices()


# -------------------- SINCRONIZACIÓN --------------------
def sincronizar_documentos():
    with RAG.lock:
        archivos = listar_archivos_drive()

        cache = cargar_cache()
        hubo_cambios = False
        ids_actuales = {a["id"] for a in archivos}

        for file_id in list(cache.keys()):
            if file_id not in ids_actuales:
                del cache[file_id]
                hubo_cambios = True

        for archivo in tqdm(archivos, desc="Procesando documentos"):
            file_id = archivo["id"]
            nombre = archivo["name"]
            modified = archivo.get("modifiedTime", "")
            size = str(archivo.get("size", ""))
            tipo = archivo.get("tipo", "pdf")

            anterior = cache.get(file_id)
            if (anterior is not None
                    and anterior.get("modifiedTime") == modified
                    and str(anterior.get("size")) == size):
                continue

            try:
                contenido = descargar_archivo(file_id)
                if tipo == "pdf":
                    paginas_texto, n_paginas, n_ocr = extraer_texto_pdf(contenido)
                else:
                    paginas_texto, n_paginas, n_ocr = extraer_texto_plano(contenido, nombre)

                fragmentos_archivo = []
                for pagina in paginas_texto:
                    for fragmento in fragmentar_texto(pagina["text"]):
                        fragmentos_archivo.append({
                            "text": fragmento,
                            "source": nombre,
                            "file_id": file_id,
                            "page": pagina["page"],
                            "tipo": tipo,
                        })

                del contenido
                cache[file_id] = {
                    "name": nombre,
                    "modifiedTime": modified,
                    "size": size,
                    "chunks": fragmentos_archivo,
                    "pages": n_paginas,
                    "ocr_pages": n_ocr,
                    "tipo": tipo,
                }
                hubo_cambios = True

            except Exception as e:
                print(f"Error procesando {nombre}: {e}")

        guardar_cache(cache)
        n_pdf, n_texto, n_chunks = aplicar_cache_a_estado(cache)

        if hubo_cambios or not RAG.index_loaded:
            construir_indices()

        RAG.last_sync = time.strftime("%Y-%m-%d %H:%M:%S")
        del cache
        liberar_memoria()
        return f"Biblioteca actualizada: {n_pdf} PDF + {n_texto} archivos de texto, {n_chunks} fragmentos."


# -------------------- BÚSQUEDA --------------------
def buscar_semantico(consulta, k=TOP_K_SEMANTIC):
    if RAG.index is None:
        return []
    vector = cargar_embedder().encode([consulta], convert_to_numpy=True, normalize_embeddings=True)
    vector = np.asarray(vector, dtype=np.float32)
    scores, indices = RAG.index.search(vector, min(k, len(RAG.documents)))
    return [{"index": int(idx), "score": float(score)} for score, idx in zip(scores[0], indices[0]) if idx >= 0]


def buscar_bm25(consulta, k=TOP_K_BM25):
    if RAG.bm25 is None:
        return []
    tokens = re.findall(r"\w+", consulta.lower())
    if not tokens:
        return []
    scores = RAG.bm25.get_scores(tokens)
    indices = np.argsort(scores)[::-1][:k]
    return [{"index": int(idx), "score": float(scores[idx])} for idx in indices if scores[idx] > 0]


def busqueda_hibrida(consulta):
    if not RAG.index_loaded:
        return []
    semanticos = buscar_semantico(consulta)
    lexicales = buscar_bm25(consulta)
    rrf = defaultdict(float)
    for rango, r in enumerate(semanticos, 1):
        rrf[r["index"]] += 1 / (60 + rango)
    for rango, r in enumerate(lexicales, 1):
        rrf[r["index"]] += 1 / (60 + rango)
    ordenados = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
    return [{**RAG.documents[idx], "rrf_score": float(score)} for idx, score in ordenados[:TOP_K_FINAL]]


# -------------------- MODELO --------------------
def cargar_modelo():
    with RAG.model_lock:
        if RAG.model_loaded:
            return True
        RAG.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=False)
        if RAG.tokenizer.pad_token is None:
            RAG.tokenizer.pad_token = RAG.tokenizer.eos_token
        RAG.tokenizer.truncation_side = "left"

        if DEVICE == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            RAG.model = AutoModelForCausalLM.from_pretrained(
                LLM_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True
            ).to("cuda")
        else:
            # bfloat16 reduce el modelo de ~2 GB a ~1 GB de RAM
            RAG.model = AutoModelForCausalLM.from_pretrained(
                LLM_MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
            ).to("cpu")

        RAG.model.eval()
        RAG.model_loaded = True
        liberar_memoria()
        return True


def construir_contexto(resultados):
    bloques = []
    for i, doc in enumerate(resultados, 1):
        tipo = "Código/Texto" if doc.get("tipo") == "texto" else "PDF"
        bloques.append(
            f"[FUENTE {i} — {tipo}]\nArchivo: {doc['source']}\nPágina/Sección: {doc['page']}\nContenido:\n{doc['text'][:1100]}"
        )
    return "\n\n".join(bloques)


def generar_respuesta(consulta, contexto, historial):
    cargar_modelo()
    system_prompt = """
Eres un asistente de investigación especializado en el análisis del efecto de la conectividad
(penetración de internet fijo) sobre la seguridad ciudadana, específicamente sobre la tasa de homicidios.

Trabajas exclusivamente con la base documental de la investigación:
“Conectividad y seguridad ciudadana: efecto de la penetración de internet fijo sobre la tasa de
homicidios en los municipios del departamento de Nariño (2019-2023)”.

Reglas estrictas:
- Responde siempre en español académico, claro y preciso.
- Usa ÚNICAMENTE la evidencia de los fragmentos documentales proporcionados (papers, informes y el código de estimación).
- NO inventes coeficientes, p-valores, errores estándar, resultados de modelos, autores ni años.
- Si la información no está en el contexto, dilo claramente.
- Cuando uses información del código de estimación (.py), indícalo explícitamente.
- Cita siempre el documento y la página (o la sección del código).
- Sé cuidadoso con la interpretación causal del efecto de la penetración de internet fijo.
"""
    user_prompt = f"""
CONTEXTO DOCUMENTAL:

{contexto[:5200]}

PREGUNTA DEL INVESTIGADOR:

{consulta}

Responde de forma rigurosa utilizando solo la evidencia disponible.
"""
    mensajes = [{"role": "system", "content": system_prompt}]
    for m in historial[-2:]:
        if isinstance(m, dict) and m.get("role") in ["user", "assistant"] and isinstance(m.get("content"), str):
            mensajes.append({"role": m["role"], "content": m["content"][:700]})
    mensajes.append({"role": "user", "content": user_prompt})

    prompt = RAG.tokenizer.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)
    entrada = RAG.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)
    entrada = {k: v.to(DEVICE) for k, v in entrada.items()}

    with RAG.model_lock:
        with torch.inference_mode():
            salida = RAG.model.generate(
                input_ids=entrada["input_ids"],
                attention_mask=entrada["attention_mask"],
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                repetition_penalty=1.05,
                pad_token_id=RAG.tokenizer.pad_token_id,
                eos_token_id=RAG.tokenizer.eos_token_id,
            )

    respuesta = RAG.tokenizer.decode(salida[0, entrada["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    del entrada, salida
    liberar_memoria()
    return respuesta or "No fue posible generar una respuesta."


def responder_chat(mensaje, historial):
    if not mensaje or not mensaje.strip():
        return historial or [], ""
    historial = list(historial or [])
    try:
        if not RAG.index_loaded:
            respuesta = "La biblioteca aún no está indexada. Primero pulsa «Actualizar documentos»."
        else:
            resultados = busqueda_hibrida(mensaje)
            if not resultados:
                respuesta = "No encontré fragmentos suficientemente relacionados con tu pregunta."
            else:
                contexto = construir_contexto(resultados)
                respuesta = generar_respuesta(mensaje, contexto, historial)
                fuentes = []
                for d in resultados:
                    tipo = "código/texto" if d.get("tipo") == "texto" else "PDF"
                    ref = f"- {d['source']} ({tipo}), pág./sec. {d['page']}"
                    if ref not in fuentes:
                        fuentes.append(ref)
                respuesta += "\n\n**Fuentes documentales recuperadas:**\n" + "\n".join(fuentes)

        historial += [{"role": "user", "content": mensaje}, {"role": "assistant", "content": respuesta}]
        return historial, ""
    except Exception as e:
        historial += [{"role": "user", "content": mensaje}, {"role": "assistant", "content": f"Error: {e}"}]
        return historial, ""


def estado_biblioteca():
    return f"""
| Indicador | Resultado |
|-----------|----------:|
| Archivos PDF | {RAG.stats['pdf_files']} |
| Archivos de texto | {RAG.stats['text_files']} |
| Fragmentos | {RAG.stats['chunks']} |
| Páginas | {RAG.stats['pages']} |
| Índice disponible | {"Sí" if RAG.index_loaded else "No"} |
| Modelo | {"Cargado" if RAG.model_loaded else "Pendiente"} |
| Última sincronización | {RAG.last_sync or "Sin sincronizar"} |
"""


def actualizar_biblioteca():
    try:
        resultado = sincronizar_documentos()
        return resultado, True
    except Exception as e:
        return f"Error: {e}", False


# -------------------- INTERFAZ STREAMLIT --------------------
def main():
    st.set_page_config(
        page_title="RAG Investigación Nariño",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("RAG Investigación — Conectividad y seguridad ciudadana")
    st.caption("Nariño 2019-2023 · Efecto de la penetración de internet fijo sobre la tasa de homicidios")

    # Si ya hay caché en disco, reconstruye índices sin pedir Drive
    if not RAG.index_loaded:
        with st.spinner("Cargando biblioteca desde la caché..."):
            cargar_desde_cache_local()

    # Tras un reinicio la caché en /tmp se pierde: sincroniza solo una vez automáticamente
    if not RAG.index_loaded and not RAG.auto_sync_done:
        RAG.auto_sync_done = True
        with st.spinner("Sincronizando Google Drive por primera vez (puede tardar unos minutos)..."):
            resultado, ok = actualizar_biblioteca()
        if not ok:
            st.warning(f"No se pudo sincronizar automáticamente. {resultado}")

    with st.sidebar:
        st.header("Biblioteca documental")

        if st.button("🔄 Actualizar documentos", use_container_width=True):
            with st.spinner("Sincronizando Google Drive y reconstruyendo índices..."):
                resultado, ok = actualizar_biblioteca()
            (st.success if ok else st.error)(resultado)

        st.markdown("---")
        st.markdown(estado_biblioteca())
        st.markdown("---")
        st.caption("Fuentes: papers + código de estimación desde Google Drive")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Pregunta sobre el efecto de internet fijo, metodología, resultados, código..."):
        historial_previo = [
            {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
        ]
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Buscando en la biblioteca y generando respuesta..."):
                nuevo_historial, _ = responder_chat(prompt, historial_previo)
                respuesta = nuevo_historial[-1]["content"] if nuevo_historial else "No se pudo generar respuesta."
                st.markdown(respuesta)

        st.session_state.messages.append({"role": "assistant", "content": respuesta})

    if st.session_state.messages:
        if st.button("🗑️ Nueva conversación"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
