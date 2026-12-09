# ✦ Vekthor AI — Asistente de Inteligencia Artificial Multi-Proveedor & RAG Adaptativo

> **Asistente web de inteligencia artificial resiliente con enrutamiento multi-proveedor en tiempo real, memoria semántica RAG interna en Turso (libSQL), análisis multimodal de imágenes y despliegue serverless sin espera en Vercel.**

[![Demo en Vivo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=flat&logo=vercel&logoColor=white)](https://vekthorai.vercel.app/)
[![Node.js](https://img.shields.io/badge/Node.js-%3E%3D22.0-339933.svg?style=flat&logo=node.js&logoColor=white)](https://nodejs.org)
[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178C6.svg?style=flat&logo=typescript&logoColor=white)](https://www.typescriptlang.org)
[![Express](https://img.shields.io/badge/Express-5.3-000000.svg?style=flat&logo=express&logoColor=white)](https://expressjs.com)
[![Turso](https://img.shields.io/badge/Database-Turso%20libSQL-4FF8D2.svg?style=flat&logo=turso&logoColor=black)](https://turso.tech)
[![Google Gemini](https://img.shields.io/badge/Gemini-Vision%20%26%20Chat-4285F4.svg?style=flat&logo=googlegemini&logoColor=white)](https://ai.google.dev)
[![Groq](https://img.shields.io/badge/Groq-Fast%20Inference-F55036.svg?style=flat)](https://groq.com)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-Multi--Model-6366F1.svg?style=flat)](https://openrouter.ai)

---

## 🎯 Descripción del Proyecto

**Vekthor AI** es una plataforma web Full-Stack construida con principios de ingeniería de producción para resolver los retos clave de las aplicaciones LLM modernas: **disponibilidad ante límites de cuota (`429`/`503`)**, **verificación web contra alucinaciones** y **una experiencia visual minimalista orientada al usuario final**.

En lugar de depender de un único proveedor, Vekthor AI opera como un **enrutador inteligente** que:
- Entrega respuestas en tiempo real mediante **Server-Sent Events (SSE)** con conmutación automática (*failover*) transparente entre **Gemini**, **Groq** y **OpenRouter**.
- Aplica un sistema **100% interno de memoria evolutiva (RAG)** respaldado por embeddings vectoriales (`768d`), búsqueda léxica `FTS5` en Turso, verificación web en vivo y un juez LLM secundario.
- Soporta **análisis multimodal de imágenes** (hasta 5 MB en Base64) con reintentos exponenciales y fallback dedicado.
- Ofrece una interfaz **Vórtice Vekthor** (órbita elíptica contra-rotatoria que reacciona al escribir), **rail lateral colapsable de `56px`** y conversación **Editorial Flotante** sin paneles técnicos expuestos.

🌐 **Instancia en vivo:** [https://vekthorai.vercel.app/](https://vekthorai.vercel.app/)

---

## 🏗️ Arquitectura del Sistema

```text
┌────────────────────────────────────────────────────────────────────────────┐
│            FRONTEND SPA (Vórtice Vekthor · Editorial Flotante)             │
│  Canvas 60fps · Rail Colapsable 56px · Marked + DOMPurify + Highlight.js   │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ HTTPS + HttpOnly Cookie vekthor_sid (HMAC)
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│              EXPRESS 5 SERVERLESS API (api/index.ts · server.ts)           │
│      CORS Whitelist · Rate Limiting · Payload Guard · CSP / HSTS           │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │
        ┌───────────────────────┴────────────────────────┐
        │                                                │
        ▼                                                ▼
┌───────────────────────────────┐        ┌───────────────────────────────────┐
│   INTERNAL RAG & VERIFICATION │        │     MULTI-PROVIDER ROUTER         │
│   (src/critical, search,      │        │         (src/router.ts)           │
│    judge, embeddings)         │        │                                   │
│                               │        │  [Texto / Código]                 │
│ 1. Detección de correcciones  │        │   OpenRouter                      │
│ 2. Vector 768d + FTS5 Prefilt │───────►│     └─► Google Gemini             │
│ 3. Búsqueda Web en vivo       │        │           └─► Groq                │
│ 4. Pre-Triage + LLM Judge     │        │                                   │
│ 5. Destilación asíncrona      │        │  [Visión Multimodal]              │
└───────────────┬───────────────┘        │   Gemini Flash (retries + fallback)│
                │                        └───────────────┬───────────────────┘
                └───────────────────────┬────────────────┘
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                      TURSO CLOUD (libSQL / SQLite Edge)                    │
│  chat_sessions · chat_messages · knowledge_entries · knowledge_fts (FTS5)  │
└────────────────────────────────────────────────────────────────────────────┘
```

### Aspectos Clave de Ingeniería
- **Persistencia en la nube sin *cold sleep*:** Desplegado en **Vercel** (`framework: null`, estáticos en `public/` + serverless en `api/index.ts`) conectado a **Turso (`@libsql/client`)** para historial aislado por usuario (`vekthor_sid` firmado con HMAC-SHA256) y memoria RAG persistente.
- **Seguridad desde el diseño:** Claves de proveedores exclusivamente en variables de entorno del servidor, sanitización XSS *fail-closed* con `DOMPurify`, defensa contra *prompt injection* en fuentes web (`<untrusted_source>`), rate limiting y cabeceras estrictas CSP/HSTS.
- **Pruebas automatizadas:** Suite determinista con `node:test` + `tsx` (`20/20` tests cubriendo capa crítica, deduplicación semántica, FTS5, Turso y cadena de fallback multimodal).

---

## 🛠️ Stack Tecnológico

| Capa | Tecnología | Propósito |
|---|---|---|
| **Runtime** | Node.js `>= 22.0` (ESM nativo) | Ejecución serverless y local de baja latencia |
| **Backend** | Express `5.3` + TypeScript `7.0` | API REST, SSE Streaming, cookies HMAC y rate limiting |
| **Base de Datos** | Turso (`@libsql/client`) | Persistencia distribuida, sesiones, caché y FTS5 |
| **Proveedores IA** | `@google/genai`, `groq-sdk`, OpenRouter | Inferencia multi-modelo, embeddings `768d` y visión |
| **Frontend** | HTML5 · CSS3 · ES2022 · Canvas 2D | Interfaz ligera sin overhead de bundler |
| **Markdown & Código** | `marked` + `DOMPurify` + `Highlight.js` | Renderizado seguro y resaltado de sintaxis |
| **Despliegue** | Vercel | Hosting global instantáneo (`0s` de espera) |

---

## 🚀 Ejecución Local

```bash
git clone https://github.com/nuveneqra007-rgb/Vekthor.ai.git
cd Vekthor.ai
npm install
cp .env.example .env
```

Variables de entorno principales (`.env` o Vercel Environment Variables):
- `TURSO_DATABASE_URL` y `TURSO_AUTH_TOKEN` *(opcional en local; usa `:memory:` si se omiten)*
- `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`
- `SESSION_SECRET` *(recomendada para firmar `vekthor_sid`)*

```bash
# Tests unitarios (20 tests)
npm run test:critical

# Build de producción y arranque local
npm run build
npm start
```

---

## 👨‍💻 Autor

Desarrollado por **Alexander López** ([@nuveneqra007-rgb](https://github.com/nuveneqra007-rgb))  
*Full-Stack Software Engineer · República Dominicana* 🇩🇴
