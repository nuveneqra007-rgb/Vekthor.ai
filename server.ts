import 'dotenv/config';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash, createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import express from 'express';
import cors from 'cors';
import Groq, { toFile } from 'groq-sdk';
import {
  initDb,
  saveMessage,
  getHistory,
  getSessions,
  deleteSession,
  clearAllUserSessions,
  isValidId,
} from './src/memory.ts';
import {
  DEFAULT_VISION_PROMPT,
  maskPublicProviderName,
  parseDataUrl,
  RAG_LOOKUP_TIMEOUT_MS,
  routeAndStream,
  sanitizePublicSseEvent,
  validateChatEngine,
  withTimeoutFallback,
  type ByokKeys,
} from './src/router.ts';
import { isValidTimeZone } from './src/context.ts';
import { getDbMode } from './src/db.ts';
import { getKnowledgeStore, initKnowledgeDb } from './src/knowledge.ts';
import { telemetry } from './src/telemetry.ts';
import { validateTranscribePayload } from './src/transcribe.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.DEFAULT_APP_PORT
  ? Number(process.env.DEFAULT_APP_PORT)
  : Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';

app.disable('x-powered-by');
app.set('trust proxy', 1);

// ── Security Headers (Express fallback fuera de Vercel) ──────────────────────
app.use((_req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  res.setHeader(
    'Permissions-Policy',
    'camera=(), microphone=(self), geolocation=(), payment=(), usb=()'
  );
  next();
});

// ── CORS Estricto ─────────────────────────────────────────────────────────────
const allowedOrigins = new Set<string>([
  'https://vekthor.devs.surf',
  'https://vekthorai.vercel.app',
  'https://vekthor-ai.vercel.app',
  'https://novaai-bay.vercel.app',
  'https://nova-ai.vercel.app',
  'http://localhost:3000',
  'http://127.0.0.1:3000',
  'http://localhost:8000',
  'http://127.0.0.1:8000',
]);
if (process.env.VERCEL_URL) {
  allowedOrigins.add(`https://${process.env.VERCEL_URL.trim()}`);
}
const extraOrigins = process.env.ALLOWED_ORIGINS || '';
if (extraOrigins) {
  for (const origin of extraOrigins.split(',')) {
    const trimmed = origin.trim();
    if (trimmed) allowedOrigins.add(trimmed);
  }
}

app.use((req, res, next) => {
  const requestHost = (req.headers['x-forwarded-host'] || req.headers.host || '').toString().split(',')[0].trim();
  cors({
    origin: (origin, callback) => {
      if (!origin) return callback(null, true);
      if (allowedOrigins.has(origin)) {
        return callback(null, true);
      }
      if (requestHost) {
        try {
          if (new URL(origin).host === requestHost) {
            return callback(null, true);
          }
        } catch {
          // Invalid origin URL
        }
      }
      return callback(new Error('Origen no permitido por CORS'), false);
    },
    credentials: true,
    methods: ['GET', 'POST', 'DELETE', 'OPTIONS'],
    allowedHeaders: [
      'Content-Type',
      'Authorization',
      'X-Requested-With',
      'x-gemini-key',
      'x-groq-key',
      'x-openrouter-key',
    ],
  })(req, res, (err) => {
    if (err) {
      res.status(403).json({ error: 'Origen no permitido por política CORS.' });
      return;
    }
    next();
  });
});

app.use(express.json({ limit: '24mb' }));

app.use((err: unknown, _req: express.Request, res: express.Response, next: express.NextFunction) => {
  if (
    err &&
    typeof err === 'object' &&
    'type' in err &&
    (err as { type?: string }).type === 'entity.too.large'
  ) {
    if (!res.headersSent) {
      res.status(413).json({
        detail: 'El tamaño de la carga útil supera el límite permitido (máx. 5 MB por imagen).',
      });
    }
    return;
  }
  next(err);
});

// ── Signed HttpOnly Session Cookie (Anti-IDOR) ───────────────────────────────
const SESSION_COOKIE_NAME = 'vekthor_sid';
const USER_ID_REGEX = /^usr_[a-f0-9]{16,32}$/;
const MAX_IMAGE_BASE64_LENGTH = 7_200_000; // ~5 MB binario por imagen en Base64

export function resolveSessionSecret(
  env: NodeJS.ProcessEnv = process.env,
  warn: (message: string) => void = console.warn
): string {
  const explicit = (env.SESSION_SECRET || '').trim();
  if (explicit) return explicit;

  const isProduction = Boolean(env.VERCEL) || env.NODE_ENV === 'production';
  if (isProduction) {
    warn(
      '[Security] SESSION_SECRET no está configurada en producción. Usando un secreto criptográfico efímero generado al iniciar; configura SESSION_SECRET en las variables de entorno de Vercel.'
    );
    return randomBytes(32).toString('hex');
  }

  return createHash('sha256')
    .update('vekthor_session_hmac::vekthor-local-dev-secret')
    .digest('hex');
}

const SESSION_SECRET = resolveSessionSecret();

function signUserId(userId: string): string {
  const sig = createHmac('sha256', SESSION_SECRET).update(userId).digest('hex');
  return `${userId}.${sig}`;
}

function verifySignedToken(token: string): string | null {
  const dotIdx = token.indexOf('.');
  if (dotIdx <= 0) return null;
  const userId = token.slice(0, dotIdx);
  const sigHex = token.slice(dotIdx + 1);
  if (!USER_ID_REGEX.test(userId) || !/^[a-f0-9]{64}$/.test(sigHex)) {
    return null;
  }
  const expectedHex = createHmac('sha256', SESSION_SECRET).update(userId).digest('hex');
  const a = Buffer.from(sigHex, 'hex');
  const b = Buffer.from(expectedHex, 'hex');
  if (a.length !== b.length || !timingSafeEqual(a, b)) {
    return null;
  }
  return userId;
}

function parseCookies(cookieHeader: string | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(';')) {
    const eqIdx = part.indexOf('=');
    if (eqIdx <= 0) continue;
    const key = part.slice(0, eqIdx).trim();
    const val = part.slice(eqIdx + 1).trim();
    if (key) {
      try {
        out[key] = decodeURIComponent(val);
      } catch {
        out[key] = val;
      }
    }
  }
  return out;
}

function resolveAuthenticatedUser(req: express.Request, res: express.Response): string {
  const cookies = parseCookies(req.headers.cookie);
  const rawToken = cookies[SESSION_COOKIE_NAME];
  if (rawToken) {
    const verified = verifySignedToken(rawToken);
    if (verified) return verified;
  }

  const newUserId = `usr_${randomBytes(12).toString('hex')}`;
  const signed = signUserId(newUserId);
  const isHttps =
    req.secure ||
    req.headers['x-forwarded-proto'] === 'https' ||
    Boolean(process.env.VERCEL);

  const cookieParts = [
    `${SESSION_COOKIE_NAME}=${encodeURIComponent(signed)}`,
    'Path=/',
    'HttpOnly',
    'SameSite=Lax',
    'Max-Age=31536000',
  ];
  if (isHttps) {
    cookieParts.push('Secure');
  }
  res.setHeader('Set-Cookie', cookieParts.join('; '));
  return newUserId;
}

// ── Rate Limiter (Sliding Window acotado en memoria) ─────────────────────────
interface RateBucket {
  count: number;
  resetAt: number;
}
const rateBuckets = new Map<string, RateBucket>();
const MAX_RATE_BUCKETS = 5000;

function checkRateLimit(key: string, maxRequests: number, windowMs: number): boolean {
  const now = Date.now();
  if (rateBuckets.size > MAX_RATE_BUCKETS) {
    for (const [k, b] of rateBuckets.entries()) {
      if (now >= b.resetAt) rateBuckets.delete(k);
    }
    while (rateBuckets.size > MAX_RATE_BUCKETS) {
      const oldest = rateBuckets.keys().next().value;
      if (!oldest) break;
      rateBuckets.delete(oldest);
    }
  }

  const existing = rateBuckets.get(key);
  if (!existing || now >= existing.resetAt) {
    rateBuckets.set(key, { count: 1, resetAt: now + windowMs });
    return true;
  }
  if (existing.count >= maxRequests) {
    return false;
  }
  existing.count += 1;
  return true;
}

function getClientIp(req: express.Request): string {
  // Priorizar cabeceras confiables establecidas por el edge proxy (Vercel) sobre X-Forwarded-For falsificable
  const vercelIp = req.headers['x-vercel-forwarded-for'];
  if (typeof vercelIp === 'string' && vercelIp.trim()) {
    return vercelIp.split(',')[0].trim().slice(0, 64);
  }
  const realIp = req.headers['x-real-ip'];
  if (typeof realIp === 'string' && realIp.trim()) {
    return realIp.trim().slice(0, 64);
  }
  const forwarded = req.headers['x-forwarded-for'];
  if (typeof forwarded === 'string' && forwarded.trim()) {
    const parts = forwarded.split(',').map((p) => p.trim()).filter(Boolean);
    if (parts.length > 0) return parts[parts.length - 1].slice(0, 64);
  }
  return (req.ip || 'unknown').slice(0, 64);
}

// ── Middleware BYOK (Claves solo en memoria de la petición HTTP) ───────────────
function readHeaderKey(raw: string | string[] | undefined): string | undefined {
  const val = Array.isArray(raw) ? raw[0] : raw;
  if (typeof val !== 'string') return undefined;
  const trimmed = val.trim();
  if (!trimmed || trimmed.length > 512) return undefined;
  return trimmed;
}

export function extractByokKeys(req: express.Request): ByokKeys {
  const geminiKey =
    readHeaderKey(req.headers['x-gemini-key']) ||
    (process.env.GEMINI_API_KEY || '').trim() ||
    undefined;
  const groqKey =
    readHeaderKey(req.headers['x-groq-key']) ||
    (process.env.GROQ_API_KEY || '').trim() ||
    undefined;
  const openrouterKey =
    readHeaderKey(req.headers['x-openrouter-key']) ||
    (process.env.OPENROUTER_API_KEY || '').trim() ||
    undefined;

  return { geminiKey, groqKey, openrouterKey };
}

export function byokMiddleware(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  res.locals.byokKeys = extractByokKeys(req);
  next();
}

// ── API Router ────────────────────────────────────────────────────────────────
const apiRouter = express.Router();

apiRouter.use(byokMiddleware);

apiRouter.use((req, res, next) => {
  const ip = getClientIp(req);
  if (!checkRateLimit(`global:${ip}`, 120, 60_000)) {
    res.status(429).json({ detail: 'Demasiadas solicitudes. Intenta nuevamente en un minuto.' });
    return;
  }
  next();
});

apiRouter.get('/health', (_req, res) => {
  if (process.env.NODE_ENV === 'production') {
    res.json({ status: 'online' });
    return;
  }
  const keys = (res.locals.byokKeys || {}) as ByokKeys;
  res.json({
    status: 'online',
    database: getDbMode(),
    providers_configured: {
      gemini: Boolean(keys.geminiKey),
      groq: Boolean(keys.groqKey),
      openrouter: Boolean(keys.openrouterKey),
    },
  });
});

function safeTokenEqual(a: string, b: string): boolean {
  const bufA = Buffer.from(a);
  const bufB = Buffer.from(b);
  if (bufA.length !== bufB.length) return false;
  return timingSafeEqual(bufA, bufB);
}

apiRouter.get('/telemetry', (req, res) => {
  if (process.env.NODE_ENV === 'production') {
    const adminToken = (process.env.ADMIN_TELEMETRY_TOKEN || '').trim();
    const provided = readHeaderKey(req.headers['x-admin-token']);
    if (!adminToken || !provided || !safeTokenEqual(provided, adminToken)) {
      res.status(403).json({ error: 'Acceso restringido' });
      return;
    }
  }
  res.json(telemetry.getSummary());
});

apiRouter.get('/sessions', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const query = typeof req.query.q === 'string' ? req.query.q.slice(0, 100) : '';
  const sessions = (await getSessions(userId, query)).map((s) => ({
    ...s,
    last_provider: maskPublicProviderName(s.last_provider),
  }));
  res.json({ sessions });
});

apiRouter.get('/history', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const sessionId =
    typeof req.query.session_id === 'string'
      ? req.query.session_id.trim()
      : typeof req.query.chat_id === 'string'
      ? req.query.chat_id.trim()
      : '';

  if (!sessionId || !isValidId(sessionId)) {
    res.status(400).json({ detail: 'session_id inválido o requerido' });
    return;
  }
  const history = (await getHistory(sessionId, userId)).map((entry) => ({
    ...entry,
    provider: maskPublicProviderName(entry.provider),
  }));
  res.json({ history, session_id: sessionId });
});

apiRouter.delete('/sessions', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  await clearAllUserSessions(userId);
  res.json({ success: true, message: 'Historial vaciado correctamente' });
});

apiRouter.delete('/sessions/:id', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const sessionId = (req.params.id || '').trim();
  if (!sessionId || !isValidId(sessionId)) {
    res.status(400).json({ detail: 'id inválido o requerido' });
    return;
  }
  await deleteSession(userId, sessionId);
  res.json({ success: true, session_id: sessionId });
});

apiRouter.post('/chat', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const ip = getClientIp(req);
  // Límite por IP independiente de la cookie (previene bypass por rotación de cookie anónima)
  if (!checkRateLimit(`chat:ip:${ip}`, 20, 60_000) || !checkRateLimit(`chat:${ip}:${userId}`, 20, 60_000)) {
    res.status(429).json({ detail: 'Límite de consultas por minuto alcanzado. Espera unos segundos.' });
    return;
  }

  // Presupuesto diario compartido en Turso indexado por IP (no reiniciable descartando cookies)
  if (ip && ip !== 'unknown') {
    try {
      const ipKey = `ip_${createHash('sha256').update(ip).digest('hex').slice(0, 16)}`;
      const store = getKnowledgeStore();
      const ipBudget = await store.getBudgetStatus(ipKey, false);
      if (ipBudget.judgeCallsUsed >= 80) {
        res.status(429).json({ detail: 'Límite diario de consultas alcanzado para esta dirección IP.' });
        return;
      }
      await store.consumeBudget(ipKey, 'judge_calls_used', 1);
    } catch {
      // No bloquear el chat si falla la telemetría de cuota IP en modo local
    }
  }

  const body = req.body as {
    message?: unknown;
    mode?: unknown;
    engine?: unknown;
    session_id?: unknown;
    chat_id?: unknown;
    images?: unknown;
    timezone?: unknown;
    locale?: unknown;
  };

  const rawMessage = typeof body?.message === 'string' ? body.message : '';
  let userMsg = rawMessage.trim();

  let images: string[] | null = null;
  if (body?.images !== undefined && body?.images !== null) {
    if (!Array.isArray(body.images) || body.images.length > 3) {
      res.status(400).json({ detail: 'Máximo 3 imágenes permitidas por solicitud.' });
      return;
    }
    const validatedImages: string[] = [];
    for (const item of body.images) {
      const parsedImage =
        typeof item === 'string' && item.length <= MAX_IMAGE_BASE64_LENGTH
          ? parseDataUrl(item)
          : null;
      if (!parsedImage) {
        res.status(400).json({
          detail: 'Imagen adjunta inválida o corrupta. Adjunta una imagen PNG, JPEG o WEBP válida (máx. 5 MB).',
        });
        return;
      }
      validatedImages.push(parsedImage.normalizedUrl);
    }
    images = validatedImages;
  }

  if ((!userMsg || userMsg.length < 2) && images && images.length > 0) {
    userMsg = DEFAULT_VISION_PROMPT;
  }

  if (userMsg.length < 1 || userMsg.length > 4000) {
    res.status(400).json({ detail: 'message debe tener entre 1 y 4000 caracteres.' });
    return;
  }

  const allowedModes = new Set(['auto', 'reasoning', 'speed', 'code', 'deep']);
  const mode = typeof body?.mode === 'string' && allowedModes.has(body.mode) ? body.mode : 'auto';

  const engineValidation = validateChatEngine(body?.engine);
  if (!engineValidation.ok) {
    res.status(400).json({ detail: engineValidation.detail });
    return;
  }
  const engine = engineValidation.engine;

  const rawSessionId =
    typeof body?.session_id === 'string' && body.session_id.trim()
      ? body.session_id.trim()
      : typeof body?.chat_id === 'string' && body.chat_id.trim()
      ? body.chat_id.trim()
      : 'default';

  if (!isValidId(rawSessionId)) {
    res.status(400).json({ detail: 'session_id inválido.' });
    return;
  }

  const rawTimezone = typeof body?.timezone === 'string' ? body.timezone.trim() : '';
  const timezone = isValidTimeZone(rawTimezone) ? rawTimezone : 'UTC';
  const rawLocale = typeof body?.locale === 'string' ? body.locale.trim() : '';
  const locale =
    /^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8})*$/.test(rawLocale) && rawLocale.length <= 24
      ? rawLocale
      : 'es-DO';

  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders();

  const abortController = new AbortController();
  res.on('close', () => {
    if (!res.writableEnded) {
      abortController.abort();
    }
  });

  const keys = (res.locals.byokKeys || {}) as ByokKeys;
  let finalText = '';
  let usedProvider = 'Unknown';
  let totalLatency = 0.0;
  let streamCompleted = false;

  try {
    // Iniciar lectura de historial acotada a 350ms para paralelizarla con RAG sin bloquear el inicio del stream SSE
    const historyPromise = withTimeoutFallback(
      getHistory(rawSessionId, userId, 6),
      RAG_LOOKUP_TIMEOUT_MS,
      []
    );
    for await (const event of routeAndStream({
      prompt: userMsg,
      mode,
      engine,
      historyPromise,
      images,
      timezone,
      locale,
      userId,
      isAuthenticated: false,
      keys,
      signal: abortController.signal,
      maskPublicEvents: true,
    })) {
      if (abortController.signal.aborted) break;
      const publicEvent = sanitizePublicSseEvent(event);
      if (publicEvent.type === 'chunk' && publicEvent.text) {
        finalText += publicEvent.text;
      } else if (publicEvent.type === 'done') {
        if (publicEvent.full_text) finalText = publicEvent.full_text;
        usedProvider = maskPublicProviderName(publicEvent.provider);
        totalLatency = publicEvent.latency_ms ?? 0.0;
      }
      res.write(`data: ${JSON.stringify(publicEvent)}\n\n`);
    }
    streamCompleted = !abortController.signal.aborted;
  } catch (err) {
    console.error('[Chat API] Error interno:', err instanceof Error ? err.message : err);
    if (!abortController.signal.aborted) {
      res.write(
        `data: ${JSON.stringify({ type: 'error', message: 'Error interno al procesar la consulta.' })}\n\n`
      );
    }
  } finally {
    if (!res.writableEnded) {
      res.end();
    }
  }

  // Persistir en Turso justo después de cerrar el stream SSE (no antes)
  if (streamCompleted && finalText.trim()) {
    try {
      await saveMessage({
        userId,
        sessionId: rawSessionId,
        message: userMsg,
        response: finalText,
        provider: usedProvider,
        latencyMs: totalLatency,
      });
    } catch (saveErr) {
      console.error(
        '[Chat API] Error guardando historial en Turso:',
        saveErr instanceof Error ? saveErr.message : saveErr
      );
    }
  }
});

// ── Transcripción de Notas de Voz en Memoria (/api/transcribe) ───────────────

apiRouter.post('/transcribe', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const ip = getClientIp(req);
  if (!checkRateLimit(`chat:${ip}:${userId}`, 20, 60_000)) {
    res
      .status(429)
      .json({ detail: 'Límite de solicitudes por minuto alcanzado. Espera unos segundos.' });
    return;
  }

  const validation = validateTranscribePayload(req.body);
  if (!validation.ok) {
    res.status(validation.status).json({ detail: validation.detail });
    return;
  }

  const keys = (res.locals.byokKeys || {}) as ByokKeys;
  const groqApiKey = (keys.groqKey || process.env.GROQ_API_KEY || '').trim();
  if (!groqApiKey) {
    res.status(503).json({
      code: 'MISSING_GROQ_KEY',
      detail: 'GROQ_API_KEY no configurada para transcripción de voz en el servidor.',
    });
    return;
  }

  const startedAt = Date.now();
  try {
    const groq = new Groq({ apiKey: groqApiKey });
    // Procesar audio estrictamente en memoria (sin escritura a disco)
    const audioFile = await toFile(validation.buffer, `voice.${validation.extension}`, {
      type: validation.mimeType,
    });
    const transcription = await groq.audio.transcriptions.create({
      file: audioFile,
      model: 'whisper-large-v3-turbo',
      language: validation.language,
    });

    const text = typeof transcription?.text === 'string' ? transcription.text.trim() : '';
    const latencyMs = Math.round((Date.now() - startedAt) * 10) / 10;
    res.json({ text, latencyMs });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const isAuthOrQuota = /\b(401|403|429)\b/.test(msg);
    console.error('[Transcribe API] Error:', msg.replace(/gsk_[0-9A-Za-z_-]{12,}/g, '[REDACTED]'));
    res.status(isAuthOrQuota ? 503 : 502).json({
      code: isAuthOrQuota ? 'GROQ_TRANSCRIBE_UNAVAILABLE' : 'TRANSCRIBE_FAILED',
      detail: 'No se pudo transcribir el audio en este momento. Intenta de nuevo.',
    });
  }
});

// ── Memoria Evolutiva API (/api/knowledge) ───────────────────────────────────

apiRouter.get('/knowledge', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const store = getKnowledgeStore();
  const rawFilter = typeof req.query.filter === 'string' ? req.query.filter : 'all';
  const allowedFilters = new Set(['all', 'web_verified', 'user_correction', 'disputed']);
  const filter = allowedFilters.has(rawFilter)
    ? (rawFilter as 'all' | 'web_verified' | 'user_correction' | 'disputed')
    : 'all';
  const query = typeof req.query.q === 'string' ? req.query.q.slice(0, 100) : '';
  const data = await store.listKnowledge({
    userId,
    isAuthenticated: false,
    filter,
    query,
  });
  res.json(data);
});

apiRouter.post('/knowledge/:id/resolve', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const keys = (res.locals.byokKeys || {}) as ByokKeys;
  const entryId = (req.params.id || '').trim();
  if (!entryId || !isValidId(entryId)) {
    res.status(400).json({ detail: 'id de conocimiento inválido' });
    return;
  }
  const action = (req.body as { action?: unknown })?.action;
  if (action !== 'confirm_user' && action !== 'accept_web') {
    res.status(400).json({ detail: 'action debe ser confirm_user o accept_web' });
    return;
  }
  const updated = await getKnowledgeStore().resolveDispute(userId, entryId, action, keys.geminiKey);
  if (!updated) {
    res.status(404).json({ detail: 'Entrada no encontrada' });
    return;
  }
  res.json({ success: true, entry: updated });
});

apiRouter.delete('/knowledge/:id', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const entryId = (req.params.id || '').trim();
  if (!entryId || !isValidId(entryId)) {
    res.status(400).json({ detail: 'id de conocimiento inválido' });
    return;
  }
  const deleted = await getKnowledgeStore().deleteEntry(userId, entryId);
  if (!deleted) {
    res.status(404).json({ detail: 'Entrada no encontrada' });
    return;
  }
  res.json({ success: true, id: entryId });
});

apiRouter.delete('/knowledge', async (req, res) => {
  const userId = resolveAuthenticatedUser(req, res);
  const removedCount = await getKnowledgeStore().clearUserEntries(userId);
  res.json({ success: true, removed_count: removedCount });
});

apiRouter.use(
  (err: unknown, _req: express.Request, res: express.Response, _next: express.NextFunction) => {
    console.error('[API Error]', err instanceof Error ? err.message : err);
    if (!res.headersSent) {
      res.status(500).json({ detail: 'Error interno procesando la solicitud.' });
    }
  }
);

const dbReadyPromise = Promise.all([initDb(), initKnowledgeDb()]).catch((err) => {
  console.error(
    '[Startup] Error inicializando esquema Turso/libSQL:',
    err instanceof Error ? err.message : err
  );
});

// Garantizar inicialización de Turso antes del primer request en Serverless
app.use('/api', async (_req, _res, next) => {
  await dbReadyPromise;
  next();
});

// Montar API únicamente bajo /api
app.use('/api', apiRouter);

// ── Static Frontend ───────────────────────────────────────────────────────────

const frontendDir = path.join(__dirname, 'frontend');
const publicDir = path.join(__dirname, 'public');

app.use('/css', express.static(path.join(frontendDir, 'css')));
app.use('/js', express.static(path.join(frontendDir, 'js')));
app.use(express.static(frontendDir));
app.use(express.static(publicDir));

app.get('/', (_req, res) => {
  res.sendFile(path.join(frontendDir, 'index.html'));
});

if (!process.env.VERCEL) {
  app.listen(PORT, HOST, () => {
    console.log(`Vekthor AI Engine listening on http://${HOST}:${PORT}`);
  });
}

export default app;
