import 'dotenv/config';
import { createLibsqlClient, isTursoConfigured } from '../src/db.ts';

async function main(): Promise<void> {
  if (!isTursoConfigured()) {
    console.log('[Vekthor Maintain] TURSO_DATABASE_URL no configurada — mantenimiento remoto omitido.');
    return;
  }

  const client = createLibsqlClient();
  const nowIso = new Date().toISOString();
  const thirtyDaysAgoIso = new Date(Date.now() - 30 * 24 * 60 * 60 * 1000).toISOString();

  try {
    const expiredRes = await client.execute({
      sql: `DELETE FROM knowledge_entries
            WHERE expires_at IS NOT NULL AND expires_at < ?`,
      args: [nowIso],
    });

    const supersededRes = await client.execute({
      sql: `DELETE FROM knowledge_entries
            WHERE superseded_by IS NOT NULL AND updated_at < ?`,
      args: [thirtyDaysAgoIso],
    });

    const statsRes = await client.execute(`
      SELECT
        COUNT(*) AS total_active,
        SUM(CASE WHEN scope = 'global' THEN 1 ELSE 0 END) AS global_entries,
        SUM(CASE WHEN scope = 'user' THEN 1 ELSE 0 END) AS user_entries,
        SUM(CASE WHEN disputed = 1 THEN 1 ELSE 0 END) AS disputed_entries
      FROM knowledge_entries
      WHERE superseded_by IS NULL
    `);

    const row = statsRes.rows[0] ?? {};
    console.log('[Vekthor Maintain] Mantenimiento completado:', {
      timestamp: nowIso,
      purgedExpired: expiredRes.rowsAffected ?? 0,
      purgedOldSuperseded: supersededRes.rowsAffected ?? 0,
      totalActive: Number(row.total_active ?? 0),
      globalEntries: Number(row.global_entries ?? 0),
      userEntries: Number(row.user_entries ?? 0),
      disputedEntries: Number(row.disputed_entries ?? 0),
    });
  } finally {
    client.close();
  }
}

main().catch((err) => {
  console.error('[Vekthor Maintain] Error durante el mantenimiento:', err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
