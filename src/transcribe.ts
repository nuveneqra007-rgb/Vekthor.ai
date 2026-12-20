export const ALLOWED_AUDIO_MIME_TYPES = [
  'audio/webm',
  'audio/mp4',
  'audio/mpeg',
  'audio/ogg',
  'audio/wav',
] as const;

export type AllowedAudioMimeType = (typeof ALLOWED_AUDIO_MIME_TYPES)[number];

export const MAX_AUDIO_BYTES = 4 * 1024 * 1024; // 4 MB binario decodificado
const MAX_AUDIO_BASE64_CHARS = Math.ceil((MAX_AUDIO_BYTES * 4) / 3) + 16;

const ALLOWED_MIME_SET = new Set<string>(ALLOWED_AUDIO_MIME_TYPES);
const MIME_TO_EXT: Record<AllowedAudioMimeType, string> = {
  'audio/webm': 'webm',
  'audio/mp4': 'mp4',
  'audio/mpeg': 'mp3',
  'audio/ogg': 'ogg',
  'audio/wav': 'wav',
};

const DATA_URL_PREFIX_RE = /^data:([^;,]+)(?:;codecs=[a-z0-9.,\s_-]{1,40})?;base64,/i;
const STRICT_BASE64_RE = /^[A-Za-z0-9+/]+={0,2}$/;

export function normalizeAudioMimeType(rawMime: unknown): AllowedAudioMimeType | null {
  if (typeof rawMime !== 'string') return null;
  const trimmed = rawMime.trim().toLowerCase();
  if (!trimmed || trimmed.length > 80) return null;

  const parts = trimmed.split(';').map((p) => p.trim());
  const baseMime = parts[0];
  if (!ALLOWED_MIME_SET.has(baseMime)) {
    return null;
  }

  // Solo permitir el parámetro opcional codecs=... sin caracteres peligrosos
  if (parts.length > 2) return null;
  if (parts.length === 2) {
    const codecParam = parts[1];
    if (!/^codecs=[a-z0-9.,\s_-]{1,40}$/i.test(codecParam)) {
      return null;
    }
  }

  return baseMime as AllowedAudioMimeType;
}

export function normalizeTranscribeLanguage(rawLanguage: unknown): string {
  if (typeof rawLanguage !== 'string') return 'es';
  const trimmed = rawLanguage.trim().toLowerCase();
  const match = trimmed.match(/^([a-z]{2})(?:-[a-z0-9]{2,8})?$/);
  return match ? match[1] : 'es';
}

export type TranscribeValidationResult =
  | {
      ok: true;
      buffer: Buffer;
      mimeType: AllowedAudioMimeType;
      extension: string;
      language: string;
    }
  | {
      ok: false;
      status: number;
      detail: string;
    };

export function validateTranscribePayload(body: unknown): TranscribeValidationResult {
  if (!body || typeof body !== 'object') {
    return { ok: false, status: 400, detail: 'Cuerpo de solicitud inválido.' };
  }

  const record = body as {
    audioBase64?: unknown;
    mimeType?: unknown;
    language?: unknown;
  };

  const mimeType = normalizeAudioMimeType(record.mimeType);
  if (!mimeType) {
    return {
      ok: false,
      status: 400,
      detail:
        'mimeType no permitido. Usa audio/webm, audio/mp4, audio/mpeg, audio/ogg o audio/wav.',
    };
  }

  if (typeof record.audioBase64 !== 'string' || !record.audioBase64.trim()) {
    return { ok: false, status: 400, detail: 'audioBase64 es requerido.' };
  }

  let rawBase64 = record.audioBase64.trim();
  const dataPrefixMatch = rawBase64.match(DATA_URL_PREFIX_RE);
  if (dataPrefixMatch) {
    const prefixMime = normalizeAudioMimeType(dataPrefixMatch[1]);
    if (!prefixMime) {
      return {
        ok: false,
        status: 400,
        detail: 'El prefijo data URL del audio tiene un tipo MIME no permitido.',
      };
    }
    rawBase64 = rawBase64.slice(dataPrefixMatch[0].length);
  }

  const cleanBase64 = rawBase64.replace(/\s+/g, '');
  if (!cleanBase64) {
    return { ok: false, status: 400, detail: 'El audio enviado está vacío.' };
  }

  if (cleanBase64.length > MAX_AUDIO_BASE64_CHARS) {
    return {
      ok: false,
      status: 413,
      detail: 'El audio supera el límite máximo permitido de 4 MB.',
    };
  }

  if (cleanBase64.length % 4 !== 0 || !STRICT_BASE64_RE.test(cleanBase64)) {
    return { ok: false, status: 400, detail: 'audioBase64 no tiene un formato Base64 válido.' };
  }

  const buffer = Buffer.from(cleanBase64, 'base64');
  if (buffer.length === 0) {
    return { ok: false, status: 400, detail: 'El audio decodificado está vacío.' };
  }
  if (buffer.length > MAX_AUDIO_BYTES) {
    return {
      ok: false,
      status: 413,
      detail: 'El audio supera el límite máximo permitido de 4 MB.',
    };
  }

  return {
    ok: true,
    buffer,
    mimeType,
    extension: MIME_TO_EXT[mimeType],
    language: normalizeTranscribeLanguage(record.language),
  };
}
