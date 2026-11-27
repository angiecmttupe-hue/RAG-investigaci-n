# RAG Investigación — Conectividad y seguridad ciudadana (Nariño 2019-2023)

Aplicación de **Generación Aumentada por Recuperación (RAG)** con interfaz de chat en Streamlit. Permite consultar la base documental de la investigación:

> *Conectividad y seguridad ciudadana: efecto de la penetración de internet fijo sobre la tasa de homicidios en los municipios del departamento de Nariño (2019-2023)*

La base documental (PDFs, papers, informes y código de estimación) se sincroniza desde una carpeta de Google Drive.

---

## Características

- **Sincronización con Google Drive**: explora la carpeta de forma recursiva y detecta PDFs y archivos de texto/código (`.py`, `.txt`, `.md`, `.csv`, `.r`, `.json`).
- **Sincronización incremental**: usa una caché (`biblioteca.json`) y solo reprocesa archivos nuevos o modificados (según `modifiedTime` y `size`).
- **Extracción de PDFs con OCR**: usa PyMuPDF y, si una página tiene menos de 40 caracteres, aplica Tesseract (`spa+eng`).
- **Búsqueda híbrida**: combina búsqueda semántica (FAISS) y léxica (BM25) mediante *Reciprocal Rank Fusion* (RRF).
- **Generación local**: respuestas con `Qwen/Qwen2.5-0.5B-Instruct`, restringidas a la evidencia recuperada.
- **Citación de fuentes**: cada respuesta lista los documentos y páginas/secciones recuperados.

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

## Parámetros de configuración

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `DRIVE_FOLDER_ID` | `1H4A1tUiUJDosnifmpHWY2TFTzNDTf1TQ` | Carpeta de Drive con los documentos |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Modelo de embeddings |
| `LLM_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Modelo generador |
| `CHUNK_SIZE` | 140 | Palabras por fragmento |
| `CHUNK_OVERLAP` | 25 | Palabras de solape |
| `TOP_K_SEMANTIC` | 6 | Candidatos de búsqueda semántica |
| `TOP_K_BM25` | 6 | Candidatos de búsqueda BM25 |
| `TOP_K_FINAL` | 4 | Fragmentos enviados al modelo |
| `MAX_INPUT_TOKENS` | 1536 | Límite de tokens de entrada |
| `MAX_NEW_TOKENS` | 220 | Límite de tokens generados |

---

## Dependencias

Ver `requirements.txt`. Además, el OCR requiere los paquetes del sistema:

```bash
apt-get install -y tesseract-ocr tesseract-ocr-spa tesseract-ocr-eng
```

---

## Uso

> El script fue exportado desde Google Colab y usa `google.colab.auth` para autenticarse en Drive, por lo que está pensado para ejecutarse en Colab.

1. Sube `app.py` a Colab (o ejecútalo como celda).
2. Autoriza el acceso a Google Drive cuando se solicite.
3. Lanza la aplicación:
   ```bash
   streamlit run app.py
   ```
4. En la barra lateral, pulsa **🔄 Actualizar documentos** para sincronizar e indexar la biblioteca.
5. Escribe preguntas en el chat sobre metodología, resultados o código de estimación.

---

## Estructura del código

| Sección | Funciones principales |
|---------|-----------------------|
| Drive | `conectar_drive`, `listar_archivos_drive`, `descargar_archivo` |
| Extracción | `extraer_texto_pdf`, `extraer_texto_plano`, `limpiar_texto`, `fragmentar_texto` |
| Caché | `cargar_cache`, `guardar_cache` |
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

## Limitaciones

- El modelo de 0.5B parámetros es ligero; puede resumir de forma imprecisa, por lo que conviene verificar siempre las fuentes citadas.
- El historial usa solo los últimos 2 mensajes y se trunca a 700 caracteres por mensaje.
- El contexto se limita a ~5200 caracteres y la entrada a 1536 tokens.
- La dependencia de `google.colab` impide ejecutar el script tal cual fuera de Colab.
- Al inicio del script se borra la caché en `/content/rag_chat/cache`, forzando una reindexación completa en cada ejecución.
