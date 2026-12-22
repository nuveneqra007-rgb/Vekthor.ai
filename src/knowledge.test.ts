import test from 'node:test';
import assert from 'node:assert/strict';
import type { InValue } from '@libsql/client';
import { KnowledgeStore, VECTOR_SCAN_MAX_ENTRIES, VECTOR_SCAN_WARNING_THRESHOLD } from './knowledge.ts';
import { applySchemaToClient, createLibsqlClient } from './db.ts';
import { buildSystemInstruction, classifyPrompt } from './context.ts';
import { ThinkingLevel } from '@google/genai';
import { SEARCH_TIMEOUTS_MS } from './search.ts';
import {
  buildGroqRequestOptions,
  buildOpenRouterRequestMessages,
  DEFAULT_VISION_PROMPT,
  executeGeminiModelChain,
  extractOpenRouterFreeVisionModels,
  GEMINI_TOTAL_STREAM_TIMEOUT_MS,
  getGeminiCandidateModels,
  getProviderChainOrder,
  getRetryBackoffDelayMs,
  getVisionCandidateModels,
  INVALID_IMAGE_ERROR_MESSAGE,
  normalizeVisionPrompt,
  OPENROUTER_VISION_MODELS,
  OPENROUTER_VISION_SYSTEM_PROMPT,
  parseDataUrl,
  RAG_LOOKUP_TIMEOUT_MS,
  resolveGroqCandidateModels,
  resolveOpenRouterVisionModels,
  resolveThinkingLevel,
  shouldRunInlineJudge,
  shouldRunSecondSearchPass,
  supportsThinkingLevel,
  TTFT_TIMEOUT_MS,
  VISION_FALLBACK_MODELS,
  VISION_TTFT_TIMEOUT_MS,
  withTimeoutFallback,
} from './router.ts';

test('KnowledgeStore applies _migrations table and enforces FTS5 INSERT/UPDATE/DELETE triggers', async () => {
  const store = new KnowledgeStore(':memory:');
  try {
    const migrations = await store.getAppliedMigrations();
    assert.equal(migrations.length, 1);
    assert.equal(migrations[0].version, 1);
    assert.equal(migrations[0].name, 'initial_turso_schema');

    // 1. Trigger INSERT (knowledge_ai)
    const inserted = await store.upsertKnowledge({
      userId: 'usr_test_fts',
      scope: 'user',
      topicKey: 'claude_top_model',
      statement: 'El modelo más potente de Claude actualmente es Fable 5.2',
      keywords: ['claude', 'fable', 'anthropic'],
      sourceType: 'user_correction',
      confidence: 0.60,
      skipEmbedding: true,
    });
    assert.equal(inserted.action, 'inserted');
    assert.equal((await store.searchFtsDirect('"fable"')).length, 1);

    // 2. Trigger UPDATE (knowledge_au)
    await store.getClient().execute({
      sql: 'UPDATE knowledge_entries SET statement = ?, keywords = ? WHERE id = ?',
      args: [
        'El modelo principal de Anthropic actualizado es Claude Horizon 6',
        'anthropic, horizon',
        inserted.entry.id,
      ],
    });
    assert.equal((await store.searchFtsDirect('"fable"')).length, 0);
    assert.equal((await store.searchFtsDirect('"horizon"')).length, 1);

    // 3. Trigger DELETE (knowledge_ad)
    const deleted = await store.deleteEntry('usr_test_fts', inserted.entry.id);
    assert.equal(deleted, true);
    assert.equal((await store.searchFtsDirect('"horizon"')).length, 0);
  } finally {
    store.close();
  }
});

test('corroboration_count promotes user_correction and protects verified facts >= 3 from weak supersede', async () => {
  const store = new KnowledgeStore(':memory:');
  try {
    const first = await store.upsertKnowledge({
      userId: 'usr_corr',
      scope: 'user',
      topicKey: 'fable_model',
      statement: 'Fable 5.2 es el modelo líder de Anthropic.',
      keywords: ['fable', 'anthropic'],
      sourceType: 'user_correction',
      confidence: 0.60,
      skipEmbedding: true,
    });
    assert.equal(first.entry.confidence, 0.60);
    assert.equal(first.entry.corroborationCount, 0);

    // Web corroborates user_correction -> increments corroborationCount and promotes to <= 0.90
    const corroborated = await store.corroborateEntry(first.entry.id, 0.92);
    assert.ok(corroborated);
    assert.equal(corroborated.corroborationCount, 1);
    assert.ok(corroborated.confidence >= 0.80 && corroborated.confidence <= 0.90);

    // Create a web_verified fact corroborated 3 times
    const verified = await store.upsertKnowledge({
      userId: 'usr_corr',
      scope: 'global',
      topicKey: 'python_release',
      statement: 'Python 3.14 es la versión estable vigente.',
      keywords: ['python', '3.14'],
      sourceType: 'web_verified',
      confidence: 0.85,
      evidenceUrls: ['https://python.org/downloads', 'https://docs.python.org/3.14'],
      skipEmbedding: true,
    });
    await store.corroborateEntry(verified.entry.id, 0.86);
    await store.corroborateEntry(verified.entry.id, 0.87);

    // Single weak unofficial source tries to supersede -> blocked by Contract 4
    const weakAttempt = await store.upsertKnowledge({
      userId: 'usr_corr',
      scope: 'global',
      topicKey: 'python_release',
      statement: 'Python 2.7 volvió a ser la versión oficial recomendada.',
      keywords: ['python', '2.7'],
      sourceType: 'web_verified',
      confidence: 0.55,
      evidenceUrls: ['https://random-blog.example/python'],
      evidenceDomains: ['random-blog.example'],
      skipEmbedding: true,
    });
    assert.equal(weakAttempt.action, 'blocked');
  } finally {
    store.close();
  }
});

test('dispute policy marks disputed=true at 0.40 without deletion and resolves cleanly', async () => {
  const store = new KnowledgeStore(':memory:');
  try {
    const corr = await store.upsertKnowledge({
      userId: 'usr_dispute',
      scope: 'user',
      topicKey: 'lidom_champion',
      statement: 'Las Águilas ganaron el último campeonato.',
      keywords: ['aguilas', 'lidom'],
      sourceType: 'user_correction',
      confidence: 0.60,
      skipEmbedding: true,
    });

    const disputed = await store.markDisputed(corr.entry.id, {
      webClaim: 'Tigres del Licey ganaron el campeonato reciente.',
      webSource: 'lidom.com',
      webUrl: 'https://lidom.com/campeon',
      detectedAt: new Date().toISOString(),
    });
    assert.ok(disputed);
    assert.equal(disputed.disputed, true);
    assert.equal(disputed.confidence, 0.40);
    assert.equal(disputed.derivedTier, 'disputed');

    const confirmed = await store.resolveDispute('usr_dispute', corr.entry.id, 'confirm_user');
    assert.ok(confirmed);
    assert.equal(confirmed.disputed, false);
    assert.equal(confirmed.confidence, 0.60);

    // Re-dispute and resolve accepting web
    await store.markDisputed(corr.entry.id, {
      webClaim: 'Tigres del Licey ganaron el campeonato reciente.',
      webSource: 'lidom.com',
      webUrl: 'https://lidom.com/campeon',
      detectedAt: new Date().toISOString(),
    });
    const accepted = await store.resolveDispute('usr_dispute', corr.entry.id, 'accept_web');
    assert.ok(accepted);
    assert.equal(accepted.sourceType, 'web_verified');
    assert.equal(accepted.disputed, false);
  } finally {
    store.close();
  }
});

test('budgets enforce 80% degradation (disable second-pass & restrict distillations)', async () => {
  const store = new KnowledgeStore(':memory:');
  try {
    const b0 = await store.getBudgetStatus('usr_budget', false);
    assert.equal(b0.allowSecondPass, true);
    assert.equal(b0.highConfidenceDistillOnly, false);

    // 8 of 10 searches -> 80% -> disable second-pass
    await store.consumeBudget('usr_budget', 'searches_used', 8);
    const b80 = await store.getBudgetStatus('usr_budget', false);
    assert.equal(b80.allowSecondPass, false);
    assert.equal(b80.searchExhausted, false);

    await store.consumeBudget('usr_budget', 'searches_used', 2);
    assert.equal((await store.getBudgetStatus('usr_budget', false)).searchExhausted, true);

    // 40 of 50 judge calls -> 80% -> highConfidenceDistillOnly
    await store.consumeBudget('usr_budget', 'judge_calls_used', 40);
    assert.equal((await store.getBudgetStatus('usr_budget', false)).highConfidenceDistillOnly, true);
  } finally {
    store.close();
  }
});

test('vector capacity warns at 80% (1600) and triggers FTS5 pre-filter above 2000 entries', async () => {
  const store = new KnowledgeStore(':memory:');
  try {
    await store.ensureReady();
    const client = store.getClient();
    const totalToInsert = VECTOR_SCAN_MAX_ENTRIES + 5;
    const now = new Date().toISOString();

    const insertSql = `
      INSERT INTO knowledge_entries (
        id, schema_version, user_id, scope, topic_key, statement, keywords,
        source_type, confidence, corroboration_count, disputed, evidence_urls_json,
        volatility, created_at, updated_at, usage_count
      ) VALUES (?, 1, 'usr_cap', 'global', ?, ?, ?, 'web_verified', 0.85, 1, 0, '[]', 'durable', ?, ?, 0)
    `;

    const stmts: Array<{ sql: string; args: InValue[] }> = [];
    for (let i = 0; i < totalToInsert; i++) {
      stmts.push({
        sql: insertSql,
        args: [
          `cap-${i}`,
          `topic_${i}`,
          i === 42
            ? 'El telescopio espacial James Webb detectó agua en exoplanetas lejanos.'
            : `Hecho sintético número ${i} sobre arquitectura modular.`,
          i === 42 ? 'webb, exoplanetas, telescopio' : `arquitectura, dato${i}`,
          now,
          now,
        ],
      });
    }
    await client.batch(stmts, 'write');

    assert.ok((await store.getActiveCount()) >= VECTOR_SCAN_WARNING_THRESHOLD);
    const listRes = await store.listKnowledge({ userId: 'usr_cap', limit: 10 });
    assert.equal(listRes.vectorCapacityWarning, true);
    assert.equal(listRes.vectorPrefiltered, true);

    const retrieved = await store.retrieveRelevant({
      userId: 'usr_cap',
      query: 'telescopio James Webb exoplanetas',
      skipEmbedding: true,
    });
    assert.equal(retrieved.prefiltered, true);
    assert.ok(retrieved.entries.some((e) => e.id === 'cap-42'));
  } finally {
    store.close();
  }
});

function makeNormalizedVector768(cosTargetWithX0: number): Float32Array {
  const vec = new Float32Array(768);
  const clamped = Math.max(-1, Math.min(1, cosTargetWithX0));
  vec[0] = clamped;
  vec[1] = Math.sqrt(Math.max(0, 1 - clamped * clamped));
  return vec;
}

test('semantic deduplication supersedes at cosine >= 0.90 across distinct topicKeys and corroborates at >= 0.96', async () => {
  const store = new KnowledgeStore(':memory:');
  try {
    const vecBase = makeNormalizedVector768(1.0);
    const vecSupersede = makeNormalizedVector768(0.92); // >= 0.90 and < 0.96

    const first = await store.upsertKnowledge({
      userId: 'usr_sem',
      scope: 'global',
      topicKey: 'topic_alpha',
      statement: 'La versión LTS anterior de Node era 20.x en producción.',
      keywords: ['node', 'lts'],
      sourceType: 'web_verified',
      confidence: 0.84,
      evidenceUrls: ['https://nodejs.org/a', 'https://github.com/nodejs/node'],
      precomputedEmbedding: vecBase,
    });
    assert.equal(first.action, 'inserted');

    // Different topicKey, cosine = 0.92 -> triggers transactional supersede
    const second = await store.upsertKnowledge({
      userId: 'usr_sem',
      scope: 'global',
      topicKey: 'topic_beta_renamed',
      statement: 'La versión LTS activa de Node pasó a ser 22.x en producción.',
      keywords: ['node', '22', 'lts'],
      sourceType: 'web_verified',
      confidence: 0.91,
      evidenceUrls: ['https://nodejs.org/b', 'https://github.com/nodejs/node'],
      precomputedEmbedding: vecSupersede,
    });
    assert.equal(second.action, 'superseded');

    const activeList = await store.listKnowledge({ userId: 'usr_sem', filter: 'all' });
    assert.equal(activeList.totalActive, 1);
    assert.equal(activeList.entries[0].id, second.entry.id);

    // Different topicKey again, cosine >= 0.96 against second -> corroborates
    const third = await store.upsertKnowledge({
      userId: 'usr_sem',
      scope: 'global',
      topicKey: 'topic_gamma_paraphrase',
      statement: 'Node 22.x es actualmente la versión LTS vigente en producción.',
      keywords: ['node', '22'],
      sourceType: 'web_verified',
      confidence: 0.93,
      evidenceUrls: ['https://nodejs.org/c', 'https://reuters.com/tech'],
      precomputedEmbedding: vecSupersede, // cosine 1.0 >= 0.96 vs second
    });
    assert.equal(third.action, 'corroborated');
    assert.equal(third.entry.id, second.entry.id);
    assert.equal(third.entry.corroborationCount, 2);
  } finally {
    store.close();
  }
});

test('Turso schema creates indexed chat_sessions and chat_messages tables supporting multi-turn persistence', async () => {
  const client = createLibsqlClient(':memory:');
  try {
    await applySchemaToClient(client);

    const indexesRes = await client.execute(
      `SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_%'`
    );
    const indexNames = new Set(indexesRes.rows.map((r) => String(r.name)));
    assert.ok(indexNames.has('idx_chat_sessions_user_updated'));
    assert.ok(indexNames.has('idx_chat_messages_user_session'));
    assert.ok(indexNames.has('idx_chat_messages_composite'));
    assert.ok(indexNames.has('idx_knowledge_scope_user'));

    const now = new Date().toISOString();
    await client.batch(
      [
        {
          sql: `INSERT INTO chat_sessions (
            composite_id, user_id, session_id, title, last_provider, message_count, created_at, updated_at
          ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)`,
          args: ['usr_1::chat_abc', 'usr_1', 'chat_abc', 'Prueba Turso', 'Gemini', now, now],
        },
        {
          sql: `INSERT INTO chat_messages (
            composite_session_id, user_id, session_id, message, response, provider, model, latency_ms, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, '', ?, ?)`,
          args: ['usr_1::chat_abc', 'usr_1', 'chat_abc', 'Hola', 'Hola, ¿en qué puedo ayudarte?', 'Gemini', 120.5, now],
        },
      ],
      'write'
    );

    const historyRes = await client.execute({
      sql: 'SELECT message, response, provider FROM chat_messages WHERE user_id = ? AND session_id = ?',
      args: ['usr_1', 'chat_abc'],
    });
    assert.equal(historyRes.rows.length, 1);
    assert.equal(historyRes.rows[0].provider, 'Gemini');
  } finally {
    client.close();
  }
});

test('system prompt enforces natural-language tone & persona adaptability', () => {
  const classification = classifyPrompt({
    prompt: 'Explícame qué es un gymrat de forma sarcástica',
    mode: 'auto',
    hasImages: false,
  });
  const sysPrompt = buildSystemInstruction(classification, '', 'UTC', 'es-DO');
  assert.match(sysPrompt, /priorizando la instrucción del usuario sobre tu tono por defecto/i);
  assert.match(sysPrompt, /Si el usuario pidió un tono, estilo o personaje específico, mantenlo/i);
});

test('provider routing uses Groq-first for instant chat, Google-first for live search, and 3-tier Gemini+OpenRouter+Groq fallback for vision', () => {
  assert.deepEqual(getProviderChainOrder(false, false), ['Groq', 'Google AI Studio', 'OpenRouter']);
  assert.deepEqual(getProviderChainOrder(false, true), ['Google AI Studio', 'Groq', 'OpenRouter']);
  assert.deepEqual(getProviderChainOrder(true), ['Google AI Studio', 'OpenRouter', 'Groq']);

  assert.deepEqual([...VISION_FALLBACK_MODELS], [
    'gemini-3.5-flash-lite',
    'gemini-3.5-flash',
    'gemini-2.5-flash',
  ]);
  assert.deepEqual(getVisionCandidateModels(), [
    'gemini-3.5-flash-lite',
    'gemini-3.5-flash',
    'gemini-2.5-flash',
  ]);
  assert.equal(getVisionCandidateModels()[0], 'gemini-3.5-flash-lite');
  assert.deepEqual(
    getGeminiCandidateModels('', undefined),
    ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-2.5-flash']
  );
  // Deprecated gemini-2.5-flash-lite env override is ignored in favor of 3.5 chain
  assert.deepEqual(
    getGeminiCandidateModels('gemini-2.5-flash-lite', undefined),
    ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-2.5-flash']
  );
  assert.deepEqual(
    getGeminiCandidateModels('gemini-2.5-flash-lite', getVisionCandidateModels()),
    ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-2.5-flash']
  );
  assert.deepEqual(
    getGeminiCandidateModels('gemini-2.5-flash-lite', 'gemini-2.5-flash'),
    ['gemini-2.5-flash']
  );

  assert.equal(supportsThinkingLevel('gemini-3.5-flash-lite'), false);
  assert.equal(supportsThinkingLevel('gemini-3.5-flash'), true);
  assert.equal(supportsThinkingLevel('gemini-2.5-flash'), false);

  assert.equal(getRetryBackoffDelayMs(1), 1000);
  assert.equal(getRetryBackoffDelayMs(2), 2000);

  const multimodalClass = classifyPrompt({
    prompt: 'Describe esta captura',
    mode: 'code',
    hasImages: true,
  });
  assert.equal(multimodalClass.intent, 'vision');
  assert.equal(multimodalClass.requiresLiveSearch, false);

  const prevGroqVision = process.env.GROQ_VISION_MODEL;
  delete process.env.GROQ_VISION_MODEL;
  try {
    assert.deepEqual(resolveGroqCandidateModels('Describe esta captura', multimodalClass, true), [
      'meta-llama/llama-4-scout-17b-16e-instruct',
    ]);
  } finally {
    if (prevGroqVision !== undefined) process.env.GROQ_VISION_MODEL = prevGroqVision;
  }

  const visionPrompt = buildSystemInstruction(multimodalClass, '', 'UTC', 'es-DO');
  assert.match(visionPrompt, /OCR/i);
  assert.match(visionPrompt, /PROHIBIDO inventar/i);
});

test('executeGeminiModelChain retries twice with 1s and 2s backoff before falling back to gemini-3.5-flash on transient 503/timeout', async () => {
  const attempts: Array<{ model: string; attempt: number }> = [];
  const sleepDelays: number[] = [];
  let flashLiteAttempts = 0;

  const chunks: string[] = [];
  for await (const txt of executeGeminiModelChain({
    candidateModels: getVisionCandidateModels(),
    sleep: async (ms) => {
      sleepDelays.push(ms);
    },
    streamModel: async function* (modelName) {
      if (modelName === 'gemini-3.5-flash-lite') {
        flashLiteAttempts += 1;
        attempts.push({ model: modelName, attempt: flashLiteAttempts });
        if (flashLiteAttempts === 1) {
          throw new Error('got status: 503 Service Unavailable. {"error":{"code":503,"message":"This model is currently experiencing high demand."}}');
        }
        if (flashLiteAttempts === 2) {
          throw new Error('503 UNAVAILABLE');
        }
        throw new Error('Request timeout');
      }
      attempts.push({ model: modelName, attempt: 1 });
      yield { text: 'Análisis completado con respaldo multimodal.' };
    },
  })) {
    chunks.push(txt);
  }

  assert.equal(chunks.join(''), 'Análisis completado con respaldo multimodal.');
  assert.deepEqual(sleepDelays, [1000, 2000]);
  assert.deepEqual(attempts, [
    { model: 'gemini-3.5-flash-lite', attempt: 1 },
    { model: 'gemini-3.5-flash-lite', attempt: 2 },
    { model: 'gemini-3.5-flash-lite', attempt: 3 },
    { model: 'gemini-3.5-flash', attempt: 1 },
  ]);
});

test('executeGeminiModelChain fails over immediately without retries or backoff on 429, RESOURCE_EXHAUSTED, or quota errors', async () => {
  const attempts: string[] = [];
  const sleepDelays: number[] = [];

  await assert.rejects(
    async () => {
      for await (const _txt of executeGeminiModelChain({
        candidateModels: ['gemini-3.5-flash-lite', 'gemini-3.5-flash'],
        sleep: async (ms) => {
          sleepDelays.push(ms);
        },
        streamModel: async function* (modelName) {
          attempts.push(modelName);
          if (modelName === 'gemini-3.5-flash-lite') {
            throw new Error('got status: 429 RESOURCE_EXHAUSTED');
          }
          throw new Error('You exceeded your current quota for this API key');
        },
      })) {
        // unreachable
      }
    },
    (err: unknown) => {
      assert.ok(err instanceof Error);
      assert.match(err.message, /quota/i);
      return true;
    }
  );

  assert.deepEqual(attempts, ['gemini-3.5-flash-lite', 'gemini-3.5-flash']);
  assert.deepEqual(sleepDelays, []);
});

test('executeGeminiModelChain retries twice with 1s/2s backoff before throwing when all vision models return 503', async () => {
  const sleepDelays: number[] = [];
  await assert.rejects(
    async () => {
      for await (const _chunk of executeGeminiModelChain({
        candidateModels: getVisionCandidateModels(),
        sleep: async (ms) => {
          sleepDelays.push(ms);
        },
        streamModel: async function* () {
          throw new Error(
            'got status: 503 Service Unavailable. {"error":{"code":503,"message":"This model is currently experiencing high demand.","status":"UNAVAILABLE"}}'
          );
        },
      })) {
        // unreachable
      }
    },
    (err: unknown) => {
      assert.ok(err instanceof Error);
      assert.match(err.message, /gemini-2\.5-flash: 503 This model is currently experiencing high demand/i);
      assert.equal(err.message.includes('{'), false);
      return true;
    }
  );
  assert.deepEqual(sleepDelays, [1000, 2000, 1000, 2000, 1000, 2000]);
});

test('buildOpenRouterRequestMessages strips role:system for google/gemma-* models and prepends system prompt to last user message (text and multimodal)', () => {
  const sys = 'Eres Vekthor AI visión.';
  const multimodalBase = [
    { role: 'system' as const, content: sys },
    { role: 'user' as const, content: 'Hola' },
    { role: 'assistant' as const, content: 'Hola, ¿en qué ayudo?' },
    {
      role: 'user' as const,
      content: [
        { type: 'text' as const, text: 'Describe esta imagen' },
        { type: 'image_url' as const, image_url: { url: 'data:image/jpeg;base64,iVBORw0KGgo=' } },
      ],
    },
  ];

  // Non-Gemma models keep role:system untouched
  const nemotronMsgs = buildOpenRouterRequestMessages(
    'nvidia/nemotron-3.5-super-vl:free',
    multimodalBase,
    sys
  );
  assert.equal(nemotronMsgs[0].role, 'system');
  assert.equal(nemotronMsgs.length, 4);

  // Gemma-4 models omit role:system and prepend system prompt to last multimodal user text part without mutating base
  const gemmaVisionMsgs = buildOpenRouterRequestMessages(
    'google/gemma-4-31b-it:free',
    multimodalBase,
    sys
  );
  assert.equal(gemmaVisionMsgs.some((m) => m.role === 'system'), false);
  assert.equal(gemmaVisionMsgs.length, 3);
  const lastVisionMsg = gemmaVisionMsgs[2];
  assert.equal(lastVisionMsg.role, 'user');
  assert.ok(Array.isArray(lastVisionMsg.content));
  assert.deepEqual(lastVisionMsg.content[0], {
    type: 'text',
    text: `${sys}\n\nDescribe esta imagen`,
  });
  assert.deepEqual(lastVisionMsg.content[1], {
    type: 'image_url',
    image_url: { url: 'data:image/jpeg;base64,iVBORw0KGgo=' },
  });
  // Base array remains unmutated for subsequent non-Gemma models
  assert.equal(multimodalBase[0].role, 'system');
  assert.ok(Array.isArray(multimodalBase[3].content));
  assert.deepEqual(multimodalBase[3].content[0], { type: 'text', text: 'Describe esta imagen' });

  // Gemma-4 text-only messages also fold system prompt into last string user content
  const textBase = [
    { role: 'system' as const, content: sys },
    { role: 'user' as const, content: 'Explica TypeScript' },
  ];
  const gemmaTextMsgs = buildOpenRouterRequestMessages(
    'google/gemma-4-26b-a4b-it:free',
    textBase,
    sys
  );
  assert.equal(gemmaTextMsgs.some((m) => m.role === 'system'), false);
  assert.deepEqual(gemmaTextMsgs, [
    { role: 'user', content: `${sys}\n\nExplica TypeScript` },
  ]);
});

test('routeAndStream attempts Google AI Studio, OpenRouter Vision, then Groq Vision fallback for images', async () => {
  const { routeAndStream } = await import('./router.ts');
  const prevGemini = process.env.GEMINI_API_KEY;
  const prevGroq = process.env.GROQ_API_KEY;
  const prevOpenRouter = process.env.OPENROUTER_API_KEY;
  delete process.env.GEMINI_API_KEY;
  delete process.env.GROQ_API_KEY;
  delete process.env.OPENROUTER_API_KEY;
  try {
    const events = [];
    for await (const ev of routeAndStream({
      prompt: 'Analiza esta imagen',
      images: ['data:image/png;base64,iVBORw0KGgo='],
    })) {
      events.push(ev);
    }
    const providersAttempted = events
      .filter((e) => e.type === 'connecting')
      .map((e) => e.provider);
    assert.deepEqual(providersAttempted, ['Google AI Studio', 'OpenRouter', 'Groq']);
    const failovers = events.filter((e) => e.type === 'failover');
    assert.equal(failovers.length, 2);
    assert.equal(failovers[0].from_provider, 'Google AI Studio');
    assert.equal(failovers[0].to_provider, 'OpenRouter');
    assert.equal(failovers[1].from_provider, 'OpenRouter');
    assert.equal(failovers[1].to_provider, 'Groq');
    const errEv = events.find((e) => e.type === 'error');
    assert.ok(errEv);
    assert.match(errEv.message || '', /GEMINI_API_KEY, GROQ_API_KEY o OPENROUTER_API_KEY no configuradas/i);
  } finally {
    if (prevGemini !== undefined) {
      process.env.GEMINI_API_KEY = prevGemini;
    }
    if (prevGroq !== undefined) {
      process.env.GROQ_API_KEY = prevGroq;
    }
    if (prevOpenRouter !== undefined) {
      process.env.OPENROUTER_API_KEY = prevOpenRouter;
    }
  }
});

test('vision hardening: 12s TTFT timeout, parseDataUrl image/jpg normalization, strict invalid-image rejection, and live OpenRouter vision discovery', async () => {
  const { routeAndStream } = await import('./router.ts');

  // 1. Dedicated Vision TTFT timeout vs fast text TTFT timeout
  assert.equal(VISION_TTFT_TIMEOUT_MS, 12000);
  assert.equal(TTFT_TIMEOUT_MS, 3000);
  assert.ok(OPENROUTER_VISION_SYSTEM_PROMPT.length > 40 && OPENROUTER_VISION_SYSTEM_PROMPT.length < 400);

  // 2. parseDataUrl normalizes image/jpg -> image/jpeg and strips base64 whitespace/newlines
  const normalizedJpg = parseDataUrl('data:image/jpg;base64,iVBORw0K\nGgoA\r\nAAANSUhEUg==');
  assert.ok(normalizedJpg);
  assert.equal(normalizedJpg.mimeType, 'image/jpeg');
  assert.equal(normalizedJpg.data, 'iVBORw0KGgoAAAANSUhEUg==');
  assert.equal(normalizedJpg.normalizedUrl, 'data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUg==');

  // Rejects corrupt or non-image data URLs
  assert.equal(parseDataUrl('not-a-data-url'), null);
  assert.equal(parseDataUrl('data:text/html;base64,PHNjcmlwdD4='), null);
  assert.equal(parseDataUrl('data:image/png;base64,***corrupt***'), null);
  assert.equal(parseDataUrl('data:image/png;base64,abc'), null);

  // Default Spanish vision prompt for empty/minimal prompt with image
  assert.equal(normalizeVisionPrompt('', true), DEFAULT_VISION_PROMPT);
  assert.equal(normalizeVisionPrompt('?', true), DEFAULT_VISION_PROMPT);
  assert.equal(normalizeVisionPrompt('¿Qué código aparece aquí?', true), '¿Qué código aparece aquí?');

  // Verified active OpenRouter vision models (no obsolete Gemma-3 / Qwen2.5-VL / Llama-4-Scout 404s)
  assert.deepEqual([...OPENROUTER_VISION_MODELS], [
    'google/gemma-4-31b-it:free',
    'google/gemma-4-26b-a4b-it:free',
    'nvidia/nemotron-3.5-super-vl:free',
    'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free',
  ]);

  // Live OpenRouter catalog discovery filters strictly by free + architecture.input_modalities includes 'image'
  const liveFreeVision = extractOpenRouterFreeVisionModels([
    {
      id: 'google/gemma-4-31b-it:free',
      architecture: { input_modalities: ['text', 'image'] },
    },
    {
      id: 'vendor/new-multimodal-2026:free',
      architecture: { input_modalities: ['text', 'IMAGE'] },
    },
    {
      id: 'vendor/zero-cost-vision',
      pricing: { prompt: '0', completion: '0' },
      architecture: { input_modalities: ['image', 'text'] },
    },
    {
      id: 'meta-llama/llama-3.1-8b-instruct:free',
      architecture: { input_modalities: ['text'] },
    },
    {
      id: 'openai/gpt-4o',
      pricing: { prompt: '0.0025', completion: '0.01' },
      architecture: { input_modalities: ['text', 'image'] },
    },
  ]);
  assert.deepEqual(liveFreeVision, [
    'google/gemma-4-31b-it:free',
    'vendor/new-multimodal-2026:free',
    'vendor/zero-cost-vision',
  ]);

  // resolveOpenRouterVisionModels prioritizes live-verified models + newly discovered vision models and excludes openrouter/free
  const visionModels = resolveOpenRouterVisionModels([
    'openrouter/free',
    ...liveFreeVision,
  ]);
  assert.equal(visionModels[0], 'google/gemma-4-31b-it:free');
  assert.equal(visionModels[1], 'vendor/new-multimodal-2026:free');
  assert.equal(visionModels[2], 'vendor/zero-cost-vision');
  for (const requiredModel of OPENROUTER_VISION_MODELS) {
    assert.ok(visionModels.includes(requiredModel), `Missing vision model ${requiredModel}`);
  }
  assert.equal(visionModels.includes('openrouter/free'), false);
  assert.equal(visionModels.includes('meta-llama/llama-3.1-8b-instruct:free'), false);

  // Cold cache falls back directly to verified OPENROUTER_VISION_MODELS
  assert.deepEqual(resolveOpenRouterVisionModels([]), [...OPENROUTER_VISION_MODELS]);

  // 3. Invalid images fail fast with clear error and NEVER invoke a provider silently without an image
  let providerInvoked = false;
  const invalidImgEvents = [];
  for await (const ev of routeAndStream({
    prompt: 'Describe esta foto',
    images: ['data:image/png;base64,***corrupt_payload***'],
    maskPublicEvents: true,
    providerOverrides: {
      'Google AI Studio': async function* () {
        providerInvoked = true;
        yield 'No debería ejecutarse';
      },
      Groq: async function* () {
        providerInvoked = true;
        yield 'No debería ejecutarse';
      },
      OpenRouter: async function* () {
        providerInvoked = true;
        yield 'No debería ejecutarse';
      },
    },
  })) {
    invalidImgEvents.push(ev);
  }
  assert.equal(providerInvoked, false);
  const invalidErr = invalidImgEvents.find((e) => e.type === 'error');
  assert.ok(invalidErr);
  assert.equal(invalidErr?.message, INVALID_IMAGE_ERROR_MESSAGE);

  // 4. OpenRouter acts as 2nd multimodal fallback (before Groq) and SSE masking strips third-party names
  const callOrder: string[] = [];
  const fallbackEvents = [];
  for await (const ev of routeAndStream({
    prompt: '',
    images: ['data:image/jpg;base64,iVBORw0K\nGgoAAAANSUhEUg=='],
    maskPublicEvents: true,
    providerOverrides: {
      'Google AI Studio': async function* () {
        callOrder.push('Google AI Studio');
        throw new Error('429 RESOURCE_EXHAUSTED');
      },
      OpenRouter: async function* () {
        callOrder.push('OpenRouter');
        yield 'Veo una captura de código TypeScript.';
      },
      Groq: async function* () {
        callOrder.push('Groq');
        yield 'No debería llamarse si OpenRouter responde.';
      },
    },
  })) {
    fallbackEvents.push(ev);
  }
  assert.deepEqual(callOrder, ['Google AI Studio', 'OpenRouter']);
  const doneEv = fallbackEvents.find((e) => e.type === 'done');
  assert.ok(doneEv);
  assert.equal(doneEv?.provider, 'Vekthor Auto');
  assert.equal(doneEv?.full_text, 'Veo una captura de código TypeScript.');
  for (const ev of fallbackEvents) {
    assert.equal(/\b(google\s+ai\s+studio|gemini|groq|openrouter|llama|qwen)\b/i.test(JSON.stringify(ev)), false);
  }
});

test('resolveThinkingLevel selects MINIMAL for fast direct queries and LOW only for complex/code/deep prompts', () => {
  const identityClass = classifyPrompt({ prompt: '¿Quién te creó?' });
  const timeClass = classifyPrompt({ prompt: '¿Qué hora es?' });
  const greetingClass = classifyPrompt({ prompt: 'Hola' });
  const shortChatClass = classifyPrompt({ prompt: 'Dame un sinónimo de rápido' });
  const codeClass = classifyPrompt({ prompt: 'Escribe una función en TypeScript para ordenar un array' });
  const compareClass = classifyPrompt({ prompt: 'Compara ventajas y desventajas de REST vs GraphQL' });
  const complexKeywordClass = classifyPrompt({ prompt: 'Explica paso a paso cómo diseñar esta arquitectura' });
  const longPrompt = 'a'.repeat(230);
  const longPromptClass = classifyPrompt({ prompt: longPrompt });

  assert.equal(resolveThinkingLevel('¿Quién te creó?', identityClass, 'auto'), ThinkingLevel.MINIMAL);
  assert.equal(resolveThinkingLevel('¿Qué hora es?', timeClass, 'auto'), ThinkingLevel.MINIMAL);
  assert.equal(resolveThinkingLevel('Hola', greetingClass, 'auto'), ThinkingLevel.MINIMAL);
  assert.equal(resolveThinkingLevel('Dame un sinónimo de rápido', shortChatClass, 'auto'), ThinkingLevel.MINIMAL);
  assert.equal(resolveThinkingLevel('Explica paso a paso algo', shortChatClass, 'speed'), ThinkingLevel.MINIMAL);

  assert.equal(resolveThinkingLevel('Escribe una función en TypeScript para ordenar un array', codeClass, 'auto'), ThinkingLevel.LOW);
  assert.equal(resolveThinkingLevel('Compara ventajas y desventajas de REST vs GraphQL', compareClass, 'auto'), ThinkingLevel.LOW);
  assert.equal(resolveThinkingLevel('Explica paso a paso cómo diseñar esta arquitectura', complexKeywordClass, 'auto'), ThinkingLevel.LOW);
  assert.equal(resolveThinkingLevel(longPrompt, longPromptClass, 'auto'), ThinkingLevel.LOW);
  assert.equal(resolveThinkingLevel('Hola', greetingClass, 'deep'), ThinkingLevel.LOW);
});

test('Groq fast-chat routing prioritizes Llama sub-second models and enforces reasoning_effort low on gpt-oss-120b', () => {
  const fastClass = classifyPrompt({ prompt: 'Hola, dame un consejo breve para concentrarme' });
  assert.deepEqual(resolveGroqCandidateModels('Hola, dame un consejo breve para concentrarme', fastClass, false), [
    'llama-3.3-70b-versatile',
    'llama-3.1-8b-instant',
    'openai/gpt-oss-120b',
  ]);

  const codeClass = classifyPrompt({ prompt: 'Escribe una función en Python para parsear JSON' });
  assert.deepEqual(resolveGroqCandidateModels('Escribe una función en Python para parsear JSON', codeClass, false), [
    'openai/gpt-oss-120b',
    'llama-3.3-70b-versatile',
    'llama-3.1-8b-instant',
  ]);

  const ossOpts = buildGroqRequestOptions({
    modelName: 'openai/gpt-oss-120b',
    messages: [{ role: 'user', content: 'Hola' }],
    classification: codeClass,
    maxTokens: 550,
  });
  assert.equal(ossOpts.reasoning_effort, 'low');

  const llamaOpts = buildGroqRequestOptions({
    modelName: 'llama-3.3-70b-versatile',
    messages: [{ role: 'user', content: 'Hola' }],
    classification: fastClass,
    maxTokens: 550,
  });
  assert.equal(llamaOpts.reasoning_effort, undefined);
});

test('executeGeminiModelChain fails over immediately on TTFT timeout without retrying stalled model, and keeps streaming after first chunk', async () => {
  assert.equal(TTFT_TIMEOUT_MS, 3000);
  assert.equal(RAG_LOOKUP_TIMEOUT_MS, 350);
  assert.equal(GEMINI_TOTAL_STREAM_TIMEOUT_MS, 22000);

  // Case 1: Model 1 stalls past TTFT -> aborts immediately (1 attempt only) and falls back to model 2
  const attempted: string[] = [];
  const sleepDelays: number[] = [];
  const chunks: string[] = [];

  for await (const chunk of executeGeminiModelChain({
    candidateModels: ['gemini-2.5-flash', 'gemini-2.5-flash-lite'],
    ttftTimeoutMs: 40,
    totalTimeoutMs: 500,
    sleep: async (ms) => {
      sleepDelays.push(ms);
    },
    streamModel: async function* (modelName, attemptSignal) {
      attempted.push(modelName);
      if (modelName === 'gemini-2.5-flash') {
        await new Promise<void>((resolve) => {
          attemptSignal.addEventListener('abort', () => resolve(), { once: true });
        });
        return;
      }
      yield { text: 'Respuesta rápida del fallback' };
    },
  })) {
    chunks.push(chunk);
  }

  assert.equal(chunks.join(''), 'Respuesta rápida del fallback');
  assert.deepEqual(attempted, ['gemini-2.5-flash', 'gemini-2.5-flash-lite']);
  assert.deepEqual(sleepDelays, []);

  // Case 2: Model emits first chunk before TTFT, then takes longer than TTFT for chunk 2 -> succeeds within totalTimeoutMs
  const slowChunks: string[] = [];
  for await (const chunk of executeGeminiModelChain({
    candidateModels: ['gemini-2.5-flash'],
    ttftTimeoutMs: 50,
    totalTimeoutMs: 500,
    streamModel: async function* () {
      yield { text: 'Hola ' };
      await new Promise((r) => setTimeout(r, 80));
      yield { text: 'mundo' };
    },
  })) {
    slowChunks.push(chunk);
  }
  assert.equal(slowChunks.join(''), 'Hola mundo');
});

test('withTimeoutFallback enforces 350ms RAG lookup bound without blocking SSE start', async () => {
  const fastResult = await withTimeoutFallback(Promise.resolve(['ok']), 50, [] as string[]);
  assert.deepEqual(fastResult, ['ok']);

  const startedAt = Date.now();
  const slowFallback = await withTimeoutFallback(
    new Promise<string[]>((resolve) => setTimeout(() => resolve(['too-late']), 400)),
    35,
    [] as string[]
  );
  const elapsed = Date.now() - startedAt;
  assert.deepEqual(slowFallback, []);
  assert.ok(elapsed < 200, `Expected timeout fallback quickly, took ${elapsed}ms`);

  const rejectedFallback = await withTimeoutFallback(
    Promise.reject(new Error('Turso unreachable')),
    50,
    'fallback'
  );
  assert.equal(rejectedFallback, 'fallback');
});

test('search timeouts, pass2 gating, and async judge policy prevent blocking latency', () => {
  assert.deepEqual(SEARCH_TIMEOUTS_MS, {
    TAVILY: 2400,
    SECONDARY_PROVIDER: 2000,
    ARTICLE_EXCERPT: 1400,
  });

  const makeItem = (i: number) => ({
    title: `Artículo ${i}`,
    uri: `https://example${i}.com/news`,
    description: 'Resumen breve',
    pubDate: '2026-12-14',
    timestamp: Date.now(),
    isDirectPublisher: true,
  });

  // Skip pass2 if >= 3 useful items
  assert.equal(
    shouldRunSecondSearchPass({
      workingConfidence: 0.45,
      allowSecondPass: true,
      pass1Items: [makeItem(1), makeItem(2), makeItem(3)],
      pass1ElapsedMs: 1200,
    }),
    false
  );

  // Skip pass2 if pass1 took > 2800ms
  assert.equal(
    shouldRunSecondSearchPass({
      workingConfidence: 0.45,
      allowSecondPass: true,
      pass1Items: [makeItem(1)],
      pass1ElapsedMs: 2850,
    }),
    false
  );

  // Allow pass2 only when < 3 useful items, <= 2800ms, conf < 0.55, and budget allows
  assert.equal(
    shouldRunSecondSearchPass({
      workingConfidence: 0.45,
      allowSecondPass: true,
      pass1Items: [makeItem(1), makeItem(2)],
      pass1ElapsedMs: 1800,
    }),
    true
  );

  // Judge is async by default; only inline in deep mode or explicit strict verification
  assert.equal(shouldRunInlineJudge('¿Cuál es el precio del dólar hoy?', 'auto'), false);
  assert.equal(shouldRunInlineJudge('¿Cuál es el precio del dólar hoy?', 'reasoning'), false);
  assert.equal(shouldRunInlineJudge('¿Cuál es el precio del dólar hoy?', 'deep'), true);
  assert.equal(shouldRunInlineJudge('Haz una verificación estricta del precio del dólar hoy', 'auto'), true);
});

test('classifyPrompt avoids false-positive web searches on conceptual and general prompts while keeping live triggers', () => {
  const shouldNotSearch = [
    'Hola',
    '¿Cómo estás?',
    '¿Qué es una API REST?',
    '¿Cómo funciona React?',
    '¿Qué es OpenAI y a qué se dedica?',
    'Explica cómo funciona Google Cloud Run',
    'Explícame qué es un closure en JavaScript',
    '¿Sabes cómo ordenar una lista en Python?',
    'Ayúdame a escribir un correo para mi jefe en la empresa',
    'Dame ideas para diseñar un juego de mesa',
    'Diferencia entre SQLite WAL y rollback journal',
  ];

  for (const prompt of shouldNotSearch) {
    const res = classifyPrompt({ prompt, mode: 'auto', hasImages: false });
    assert.equal(
      res.requiresLiveSearch,
      false,
      `Expected requiresLiveSearch=false for "${prompt}", got true`
    );
  }

  const shouldSearch = [
    '¿Cuál es la última versión de React en 2026?',
    '¿Qué es el precio actual de Bitcoin?',
    '¿Cuándo juegan las Águilas Cibaeñas hoy?',
    '¿Cuál fue el marcador entre Licey y Escogido ayer?',
    '¿Qué noticias de última hora hay en tecnología hoy?',
    '¿Cuál es el modelo más fuerte de Anthropic actualmente?',
    '¿Quién es el CEO de OpenAI?',
    '¿A cómo está el dólar hoy?',
  ];

  for (const prompt of shouldSearch) {
    const res = classifyPrompt({ prompt, mode: 'auto', hasImages: false });
    assert.equal(
      res.requiresLiveSearch,
      true,
      `Expected requiresLiveSearch=true for "${prompt}", got false`
    );
  }
});
