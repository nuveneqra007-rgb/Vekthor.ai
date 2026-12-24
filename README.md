<div align="center">

<a href="https://vekthor.devs.surf/" target="_blank">
  <img src="docs/vekthor-obsidian-hero.png" width="100%" alt="Vekthor AI — Inteligencia propia. Al instante." />
</a>

<br/>

<p align="center">
  <a href="https://vekthor.devs.surf/" target="_blank">
    <img src="https://img.shields.io/badge/LIVE-vekthor.devs.surf-18181C?style=for-the-badge&labelColor=09090B&logo=vercel&logoColor=F4F4F5" alt="Vekthor AI Live"/>
  </a>
  &nbsp;
  <a href="https://huggingface.co/alexanderlopez768/vekthor-1-3b" target="_blank">
    <img src="https://img.shields.io/badge/VEKTHOR--1_v1.2-16--BIT_QLoRA-18181C?style=for-the-badge&labelColor=09090B&logo=huggingface&logoColor=A78BFA" alt="Vekthor-1 16-bit"/>
  </a>
  &nbsp;
  <a href="https://huggingface.co/alexanderlopez768/vekthor-1-3b-Q4_K_M-GGUF" target="_blank">
    <img src="https://img.shields.io/badge/GGUF-Q4__K__M-18181C?style=for-the-badge&labelColor=09090B" alt="Vekthor-1 GGUF"/>
  </a>
  &nbsp;
  <a href="https://github.com/nuveneqra007-rgb/Vekthor.ai/actions/workflows/vekthor-ci-automation.yml" target="_blank">
    <img src="https://img.shields.io/badge/CI_CRÍTICO-33/33_PASS-18181C?style=for-the-badge&labelColor=09090B&logo=githubactions&logoColor=34D399" alt="CI Tests"/>
  </a>
</p>

</div>

---

## Arquitectura en Tiempo Real

<div align="center">
  <img src="docs/vekthor-architecture.svg" width="100%" alt="Arquitectura de flujo Vekthor AI" />
</div>

<br/>

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>✦ Vekthor-1 (v1.2 — Modelo Propio)</strong><br/><br/>
      Fine-tuning real con <strong>QLoRA</strong> (<code>r=32</code>, <code>lora_alpha=64</code>, 5 épocas) sobre el modelo base <strong>Qwen2.5-3B-Instruct</strong> con <strong>150 conversaciones curadas en español</strong>: identidad propia, Full-Stack Web, AppSec senior y resistencia a extracción de prompt.<br/><br/>
      · <a href="https://huggingface.co/alexanderlopez768/vekthor-1-3b"><code>alexanderlopez768/vekthor-1-3b</code></a> (pesos 16-bit)<br/>
      · <a href="https://huggingface.co/alexanderlopez768/vekthor-1-3b-Q4_K_M-GGUF"><code>vekthor-1-3b-Q4_K_M-GGUF</code></a> (cuantizado para <strong>Ollama</strong> + <strong>Cloudflare Tunnel</strong>)<br/>
      · Fallback automático a <code>Vekthor Auto</code> si el nodo GPU está apagado o la consulta requiere imagen o web en vivo.
    </td>
    <td width="50%" valign="top">
      <strong>⚡ Vekthor Auto (Orquestador Multi-LLM)</strong><br/><br/>
      Router de servidor con failover automático entre proveedores de IA reales, optimizado para latencia mínima y alta disponibilidad:<br/><br/>
      · <strong>Google Gemini API</strong>: razonamiento multimodal, visión de imágenes con failover actualizado y grounding web<br/>
      · <strong>Groq API</strong>: inferencia ultrarrápida (LLaMA) + transcripción de voz (<strong>Whisper</strong>) en <code>POST /api/transcribe</code><br/>
      · <strong>OpenRouter API</strong>: respaldo automático ante límites de cuota o caídas<br/>
      · <strong>Turso (libSQL)</strong>: memoria RAG híbrida (FTS5 + vectores, cap 350 ms) · interfaz limpia con selector desplegable de motor y respuestas flotantes.
    </td>
  </tr>
</table>

---

## Stack & Proveedores de IA

<div align="center">
  <img src="https://img.shields.io/badge/TypeScript-09090B?style=for-the-badge&logo=typescript&logoColor=3178C6" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Node.js_22-09090B?style=for-the-badge&logo=nodedotjs&logoColor=5FA04E" alt="Node.js 22" />
  <img src="https://img.shields.io/badge/Express_5-09090B?style=for-the-badge&logo=express&logoColor=F4F4F5" alt="Express 5" />
  <img src="https://img.shields.io/badge/Google_Gemini-09090B?style=for-the-badge&logo=googlegemini&logoColor=8E75B2" alt="Google Gemini" />
  <img src="https://img.shields.io/badge/Groq_API-09090B?style=for-the-badge&logoColor=F55036" alt="Groq API" />
  <img src="https://img.shields.io/badge/OpenRouter-09090B?style=for-the-badge&logoColor=A78BFA" alt="OpenRouter" />
  <img src="https://img.shields.io/badge/Ollama-09090B?style=for-the-badge&logo=ollama&logoColor=F4F4F5" alt="Ollama" />
  <img src="https://img.shields.io/badge/Turso_libSQL-09090B?style=for-the-badge&logo=turso&logoColor=4FF8D2" alt="Turso libSQL" />
  <img src="https://img.shields.io/badge/Python_QLoRA-09090B?style=for-the-badge&logo=python&logoColor=3776AB" alt="Python QLoRA" />
  <img src="https://img.shields.io/badge/Hugging_Face-09090B?style=for-the-badge&logo=huggingface&logoColor=F59E0B" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/GitHub_Actions-09090B?style=for-the-badge&logo=githubactions&logoColor=2088FF" alt="GitHub Actions" />
  <img src="https://img.shields.io/badge/Vercel-09090B?style=for-the-badge&logo=vercel&logoColor=F4F4F5" alt="Vercel" />
</div>

---

## Seguridad (Grade A+) & Pipeline ML

| Capa | Implementación verificada |
| :--- | :--- |
| **Cabeceras & SRI** | `CSP` estricta (`frame-ancestors 'none'`, `object-src 'none'`), `HSTS preload` (2 años), `X-Frame-Options: DENY`, `nosniff`, `COOP/CORP`, `Permissions-Policy: microphone=(self)` y hashes `integrity="sha384-..."` en los 4 assets CDN. |
| **Anti-XSS / SSRF** | Todo Markdown sanitizado con `DOMPurify.sanitize`. Validación allowlist `engine: 'auto' \| 'vekthor-1'`, bloqueo de IPs privadas/loopback/metadata (`isSafePublicUrl`) y `VEKTHOR1_API_URL` solo en servidor. |
| **Rate Limit & SSE** | Global `120 req/min` por IP + `20 req/min` en `/api/chat` y `/api/transcribe`. Enmascaramiento completo de proveedores en eventos SSE públicos (`0` nombres de terceros). |
| **CI & RAG Turso** | [`vekthor-ci-automation.yml`](.github/workflows/vekthor-ci-automation.yml) valida `tsc --noEmit`, **33/33 tests críticos**, [`ml/validate_dataset.py`](ml/validate_dataset.py) y ejecuta purga semanal del RAG (`npm run db:maintain`). |
| **Notebooks GPU** | [`ml/train_vekthor1_colab.ipynb`](ml/train_vekthor1_colab.ipynb) (entrena `v1.2` + sube 16-bit y GGUF) · [`ml/serve_vekthor1_colab.ipynb`](ml/serve_vekthor1_colab.ipynb) (Ollama + `Modelfile` limpio + Cloudflare Tunnel). |

---

## Desarrollo Local

```bash
npm install
cp .env.example .env      # Secretos solo en servidor
npm run dev               # http://localhost:3000
npm run lint && npm run test:critical
```

<div align="center">
  <sub><strong>Alexander López</strong> · Santo Domingo, República Dominicana · <a href="https://alexanderlopez.devs.surf">alexanderlopez.devs.surf</a></sub>
</div>
