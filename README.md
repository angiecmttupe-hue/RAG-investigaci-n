# RAG Investigación — Conectividad y seguridad ciudadana (Nariño 2019-2023)

Aplicación de **Generación Aumentada por Recuperación (RAG)** con interfaz de chat en Streamlit. Permite consultar la base documental de la investigación:

> *Conectividad y seguridad ciudadana: efecto de la penetración de internet fijo sobre la tasa de homicidios en los municipios del departamento de Nariño (2019-2023)*

La base documental (PDFs, papers, informes y código de estimación) se sincroniza desde una carpeta de Google Drive mediante una cuenta de servicio.

---

## Características

- **Sincronización con Google Drive**: explora la carpeta de forma recursiva y detecta PDFs y archivos de texto/código (`.py`, `.txt`, `.md`, `.csv`, `.r`, `.json`).
- **Sincronización incremental**: usa una caché (`biblioteca.json`) y solo reprocesa archivos nuevos o modificados (según `modifiedTime` y `size`).
- **Arranque rápido**: si ya existe la caché en disco, reconstruye los índices sin conectarse a Drive.
- **Extracción de PDFs con OCR**: usa PyMuPDF y, si una página tiene menos de 40 caracteres, aplica Tesseract (`spa+eng`).
- **Búsqueda híbrida**: combina búsqueda semántica (FAISS) y léxica (BM25) mediante *Reciprocal Rank Fusion* (RRF).
- **Generación local**: respuestas con `Qwen/Qwen2.5-0.5B-Instruct`, restringidas a la evidencia recuperada.
- **Citación de fuentes**: cada respuesta lista los documentos y páginas/secciones recuperados.

---

## Archivos del proyecto

| Archivo | Función |
|---------|---------|
| `app.py` | Aplicación Streamlit (RAG completo) |
| `requirements.txt` | Dependencias de Python |
| `packages.txt` | Paquetes del sistema (Tesseract para OCR) |
| `secrets.toml.ejemplo` | Plantilla de los secretos (no subir las credenciales reales a GitHub) |
| `README.md` | Esta documentación |

---

## Arquitectura

```
Google Drive ──► Descarga ──► Extracción de texto (PyMuPDF / OCR)
                                      │
                                      ▼
                          Fragmentación (140 palabras, solape 25)
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
        Embeddings (MiniLM-L6-v2)                  Índice BM25
              + FAISS (IP)                                │
                    └─────────────────┬─────────────────┘
                                      ▼
                         Fusión RRF (top 4 fragmentos)
                                      ▼
                    Qwen2.5-0.5B-Instruct (con prompt estricto)
                                      ▼
                       Respuesta + fuentes en Streamlit
```

---

## Despliegue en Streamlit Cloud

### 1. Cuenta de servicio de Google
1. En [Google Cloud Console](https://console.cloud.google.com/) crea un proyecto.
2. Activa la **Google Drive API**.
3. Crea una **cuenta de servicio** y descarga su clave en formato JSON.

### 2. Compartir la carpeta de Drive
Abre la carpeta con los documentos, pulsa **Compartir** y agrega el `client_email` de la cuenta de servicio con permiso de **lector**.

### 3. Subir el proyecto a GitHub
Sube `app.py`, `requirements.txt` y `packages.txt` al repositorio. **No subas** el JSON de la cuenta de servicio.

### 4. Configurar los secretos
En Streamlit Cloud: **Manage app → Settings → Secrets**. Pega el contenido de `secrets.toml.ejemplo` reemplazando los valores con los de tu JSON:

```toml
DRIVE_FOLDER_ID = "ID_DE_TU_CARPETA"

[gcp_service_account]
type = "service_account"
project_id = "..."
private_key_id = "..."
private_key = "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n"
client_email = "nombre@proyecto.iam.gserviceaccount.com"
client_id = "..."
auth_uri = "https://accounts.google.com/o/oauth2/auth"
token_uri = "https://oauth2.googleapis.com/token"
auth_provider_x509_cert_url = "https://www.googleapis.com/oauth2/v1/certs"
client_x509_cert_url = "https://www.googleapis.com/robot/v1/metadata/x509/..."
```

`DRIVE_FOLDER_ID` es opcional; si se omite se usa el ID por defecto definido en `app.py`.

### 5. Usar la aplicación
1. Abre la app y pulsa **🔄 Actualizar documentos** en la barra lateral para sincronizar e indexar.
2. Escribe preguntas en el chat sobre metodología, resultados o código de estimación.

### Ejecución local
```bash
pip install -r requirements.txt
# crear .streamlit/secrets.toml con el contenido de secrets.toml.ejemplo
streamlit run app.py
```
Para el OCR local instala además Tesseract (`tesseract-ocr`, `tesseract-ocr-spa`, `tesseract-ocr-eng`).

---

## Parámetros de configuración

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `DRIVE_FOLDER_ID_DEFAULT` | `1H4A1tUiUJDosnifmpHWY2TFTzNDTf1TQ` | Carpeta de Drive por defecto |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Modelo de embeddings |
| `LLM_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Modelo generador |
| `CHUNK_SIZE` | 140 | Palabras por fragmento |
| `CHUNK_OVERLAP` | 25 | Palabras de solape |
| `TOP_K_SEMANTIC` | 6 | Candidatos de búsqueda semántica |
| `TOP_K_BM25` | 6 | Candidatos de búsqueda BM25 |
| `TOP_K_FINAL` | 4 | Fragmentos enviados al modelo |
| `MAX_INPUT_TOKENS` | 1536 | Límite de tokens de entrada |
| `MAX_NEW_TOKENS` | 220 | Límite de tokens generados |
| `CACHE_DIR` | `/tmp/rag_chat/cache` | Ubicación de la caché de la biblioteca |

---

## Estructura del código

| Sección | Funciones principales |
|---------|-----------------------|
| Estado | `RAGSystem`, `get_rag` (con `st.cache_resource`) |
| Drive | `conectar_drive`, `listar_archivos_drive`, `descargar_archivo` |
| Extracción | `extraer_texto_pdf`, `extraer_texto_plano`, `limpiar_texto`, `fragmentar_texto` |
| Caché | `cargar_cache`, `guardar_cache`, `cargar_desde_cache_local` |
| Índices | `cargar_embedder`, `construir_indices` |
| Sincronización | `sincronizar_documentos` |
| Búsqueda | `buscar_semantico`, `buscar_bm25`, `busqueda_hibrida` |
| Modelo | `cargar_modelo`, `construir_contexto`, `generar_respuesta` |
| Chat / UI | `responder_chat`, `estado_biblioteca`, `actualizar_biblioteca`, `main` |

---

## Reglas del asistente

El *system prompt* obliga al modelo a:

- Responder en español académico.
- Usar **únicamente** la evidencia de los fragmentos recuperados.
- **No inventar** coeficientes, p-valores, errores estándar, autores ni años.
- Indicar cuando la información no está en el contexto.
- Señalar explícitamente cuando use información del código de estimación.
- Citar documento y página/sección.
- Ser cuidadoso con la interpretación causal.

---

## Solución de problemas

| Síntoma | Causa probable | Solución |
|---------|----------------|----------|
| `ModuleNotFoundError: google.colab` | Se está usando una versión antigua de `app.py` | Usar la versión actual, que no depende de Colab |
| `Falta el secreto 'gcp_service_account'` | Secretos no configurados | Pegar los secretos en Settings → Secrets |
| Drive devuelve 0 archivos | Carpeta no compartida con la cuenta de servicio | Compartirla con el `client_email` como lector |
| La app se reinicia al preguntar | Memoria insuficiente (~2.7 GB en el plan gratuito) | Cargar el modelo en `bfloat16` o usar un plan con más RAM |
| OCR no funciona | Falta `packages.txt` en el repositorio | Subir `packages.txt` y reiniciar la app |

---

## Limitaciones

- El modelo de 0.5B parámetros es ligero; puede resumir de forma imprecisa, por lo que conviene verificar siempre las fuentes citadas.
- El historial usa solo los últimos 2 mensajes y se trunca a 700 caracteres por mensaje.
- El contexto se limita a ~5200 caracteres y la entrada a 1536 tokens.
- La caché vive en `/tmp`, que en Streamlit Cloud se pierde al reiniciar la app; tras un reinicio hay que pulsar **Actualizar documentos** de nuevo.
