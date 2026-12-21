<div align="center">

<a href="https://vekthor.devs.surf/" target="_blank">
  <img src="docs/vekthor-readme-banner.png" width="100%" alt="Vekthor AI — Asistente Multimodal, Memoria RAG y Modelo Propio Vekthor-1" />
</a>

<br/>

<p align="center">
  <a href="https://vekthor.devs.surf/" target="_blank">
    <img src="https://img.shields.io/badge/ABRIR_EN_VIVO-vekthor.devs.surf-7C3AED?style=for-the-badge&labelColor=0B0D17" alt="Vekthor AI Live"/>
  </a>
  &nbsp;
  <a href="https://huggingface.co/alexanderlopez768/vekthor-1-3b" target="_blank">
    <img src="https://img.shields.io/badge/MODELO_PROPIO-Vekthor--1_v1.2-F59E0B?style=for-the-badge&labelColor=0B0D17&logo=huggingface&logoColor=F59E0B" alt="Vekthor-1 Hugging Face"/>
  </a>
  &nbsp;
  <a href="https://huggingface.co/alexanderlopez768/vekthor-1-3b-Q4_K_M-GGUF" target="_blank">
    <img src="https://img.shields.io/badge/GGUF_Q4__K__M-LISTO_PARA_GPU/CPU-38BDF8?style=for-the-badge&labelColor=0B0D17" alt="Vekthor-1 GGUF"/>
  </a>
  &nbsp;
  <a href="https://github.com/nuveneqra007-rgb/Vekthor.ai/actions/workflows/vekthor-ci-automation.yml" target="_blank">
    <img src="https://img.shields.io/badge/TESTS_CRÍTICOS-33/33_PASS-10B981?style=for-the-badge&labelColor=0B0D17&logo=githubactions&logoColor=10B981" alt="CI Tests"/>
  </a>
</p>

<p align="center">
  <strong>Asistente de IA multimodal en español con respuestas instantáneas por SSE, notas de voz, visión de imágenes, memoria RAG adaptativa en Turso y motor propio <code>Vekthor-1</code> entrenado con QLoRA en GPU NVIDIA.</strong>
</p>

</div>

---

## Arquitectura de Dos Motores

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>✦ Vekthor-1 (v1.2 — Modelo Propio)</h3>
      <p>Modelo de lenguaje entrenado y ajustado con <strong>QLoRA</strong> (<code>r=32</code>, <code>lora_alpha=64</code>, 5 épocas) sobre <strong>150 conversaciones curadas en español</strong> enfocadas en identidad propia, desarrollo Full-Stack, AppSec senior y defensa firme contra <em>prompt injection</em>.</p>
      <ul>
        <li><strong>Pesos 16-bit:</strong> <a href="https://huggingface.co/alexanderlopez768/vekthor-1-3b"><code>alexanderlopez768/vekthor-1-3b</code></a></li>
        <li><strong>Cuantizado GGUF:</strong> <a href="https://huggingface.co/alexanderlopez768/vekthor-1-3b-Q4_K_M-GGUF"><code>vekthor-1-3b-Q4_K_M-GGUF</code></a></li>
        <li><strong>Streaming SSE nativo</strong> vía API OpenAI-compatible (<code>/v1/chat/completions</code>) y servidor 1-clic en Colab T4 + Cloudflare Tunnel.</li>
        <li><strong>Fallback transparente:</strong> si el nodo de inferencia está apagado o la consulta requiere imagen o búsqueda web en vivo, deriva automáticamente a <code>Vekthor Auto</code> sin interrumpir el chat.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>⚡ Vekthor Auto (Orquestador Inteligente)</h3>
      <p>Motor principal por defecto diseñado para latencia mínima, verificación con fuentes y soporte multimodal completo con <strong>cero exposición de proveedores externos</strong> en la UI ni en el stream SSE.</p>
      <ul>
        <li><strong>Chat instantáneo:</strong> streaming SSE con TTFT sub-segundo y caché semántica.</li>
        <li><strong>Notas de voz:</strong> grabación desde el navegador + transcripción en <code>POST /api/transcribe</code> con validación estricta de MIME de audio, Base64 y tope de 4 MB.</li>
        <li><strong>Visión multimodal:</strong> análisis de imágenes adjuntas con cadena de respaldo automática.</li>
        <li><strong>Memoria RAG adaptativa:</strong> índice híbrido vectorial + FTS5 en <strong>Turso (libSQL)</strong> con acotamiento de 350 ms para no bloquear el primer token.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Stack Tecnológico

<div align="center">

<p align="center">
  <img src="https://img.shields.io/badge/TypeScript-0B0D17?style=for-the-badge&logo=typescript&logoColor=3178C6" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Node.js_22-0B0D17?style=for-the-badge&logo=nodedotjs&logoColor=5FA04E" alt="Node.js 22" />
  <img src="https://img.shields.io/badge/Express_5-0B0D17?style=for-the-badge&logo=express&logoColor=FFFFFF" alt="Express 5" />
  <img src="https://img.shields.io/badge/Turso_libSQL-0B0D17?style=for-the-badge&logo=turso&logoColor=4FF8D2" alt="Turso libSQL" />
  <img src="https://img.shields.io/badge/Python_QLoRA-0B0D17?style=for-the-badge&logo=python&logoColor=3776AB" alt="Python QLoRA" />
  <img src="https://img.shields.io/badge/Hugging_Face-0B0D17?style=for-the-badge&logo=huggingface&logoColor=F59E0B" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/GitHub_Actions-0B0D17?style=for-the-badge&logo=githubactions&logoColor=2088FF" alt="GitHub Actions" />
  <img src="https://img.shields.io/badge/Vercel-0B0D17?style=for-the-badge&logo=vercel&logoColor=FFFFFF" alt="Vercel" />
</p>

</div>

---

## Seguridad y Hardening (Grade A+)

Desplegado en **`vekthor.devs.surf`** y auditado en producción con cabeceras estrictas en [`vercel.json`](vercel.json) y blindaje en servidor en [`server.ts`](server.ts) y [`src/router.ts`](src/router.ts):

| Capa | Protección verificada en producción |
| :--- | :--- |
| **Cabeceras HTTP** | `Content-Security-Policy` estricto (`object-src 'none'`, `frame-ancestors 'none'`, `upgrade-insecure-requests`), `Strict-Transport-Security` (`max-age=63072000; includeSubDomains; preload`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `COOP/CORP: same-origin` y `Permissions-Policy: microphone=(self)`. |
| **Integridad (SRI) & XSS** | Hashes `integrity="sha384-..."` + `crossorigin="anonymous"` en todos los assets CDN (`DOMPurify`, `marked`, `highlight.js`). Todo Markdown pasa por `DOMPurify.sanitize` antes del DOM. |
| **Anti-SSRF & Allowlists** | Validación estricta de `engine` (`'auto' \| 'vekthor-1'`), bloqueo de IPs privadas/loopback/metadata (`isSafePublicUrl`) y lectura de `VEKTHOR1_API_URL` exclusivamente desde variables de entorno del servidor. |
| **Rate Limiting & Secretos** | Límite global (`120 req/min` por IP) y en `/api/chat` + `/api/transcribe` (`20 req/min` por IP/usuario). Cero API keys en el cliente y enmascaramiento total de proveedores en eventos SSE públicos. |
| **Automatización CI/CD** | [`vekthor-ci-automation.yml`](.github/workflows/vekthor-ci-automation.yml) ejecuta `tsc --noEmit`, **33/33 tests críticos**, `ml/validate_dataset.py` y la purga semanal del RAG en Turso (`npm run db:maintain`). |

---

## Pipeline de Entrenamiento e Inferencia (`ml/`)

| Archivo | Propósito |
| :--- | :--- |
| [`ml/dataset/vekthor1_train.jsonl`](ml/dataset/vekthor1_train.jsonl) | Dataset curado `v1.2` con **150 conversaciones ChatML** validadas (identidad, AppSec, anti-injection, ingeniería Full-Stack). |
| [`ml/validate_dataset.py`](ml/validate_dataset.py) | Validador automático ejecutado en cada push por GitHub Actions (estructura, duplicados, roles). |
| [`ml/train_vekthor1_colab.ipynb`](ml/train_vekthor1_colab.ipynb) | Notebook 1-clic en Google Colab (GPU T4/L4 + Unsloth QLoRA `r=32`) con 5 pruebas automáticas y publicación a Hugging Face (16-bit + GGUF `Q4_K_M`). |
| [`ml/serve_vekthor1_colab.ipynb`](ml/serve_vekthor1_colab.ipynb) | Servidor 1-clic en Colab T4 con Ollama + `Modelfile` nativo + Cloudflare Tunnel (`trycloudflare.com`) listo para conectar a `VEKTHOR1_API_URL`. |

---

## Desarrollo Local

```bash
npm install
cp .env.example .env      # Configura tus claves en servidor (nunca las subas a Git)
npm run dev               # Servidor local en http://localhost:3000
```

### Comandos útiles

```bash
npm run lint                       # Verificación estricta de TypeScript (tsc --noEmit)
npm run test:critical              # Suite crítica (33 tests: router, SSE, seguridad, RAG)
npm run db:maintain                # Limpieza de entradas RAG vencidas en Turso
python3 ml/validate_dataset.py     # Valida el dataset QLoRA de Vekthor-1
```

---

<div align="center">
  <sub>Diseñado, entrenado y blindado por <strong>Alexander López</strong> · Santo Domingo, República Dominicana · <a href="https://alexanderlopez.devs.surf">alexanderlopez.devs.surf</a></sub>
</div>
