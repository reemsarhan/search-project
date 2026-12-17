"use client";

import { useCallback, useEffect, useState } from "react";
import { getJSON, type IndexStatus } from "@/lib/api";

export default function IndexingPage() {
  const [status, setStatus] = useState<IndexStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(() => {
    getJSON<IndexStatus>("/index/status").then(setStatus).catch((e) => setError(String(e)));
  }, []);

  // Poll every second while indexing runs; otherwise just load once.
  useEffect(() => {
    refresh();
    if (status?.state !== "running") return;
    const t = setInterval(refresh, 1000);
    return () => clearInterval(t);
  }, [refresh, status?.state]);

  async function start() {
    if (!confirm("This deletes and rebuilds the products index. Continue?")) return;
    setError(null);
    try {
      setStatus(await getJSON<IndexStatus>("/index", { method: "POST" }));
    } catch (e) {
      setError(String(e));
    }
  }

  const embedding = status?.phase === "embedding";
  const done = embedding ? status.embedded : status?.indexed ?? 0;
  const pct = status && status.total ? (100 * done) / status.total : 0;
  const rate = status && status.elapsed_s ? Math.round(status.indexed / status.elapsed_s) : 0;

  return (
    <div className="max-w-2xl space-y-6">
      <h1 className="text-2xl font-semibold">Indexing</h1>
      <p className="text-sm text-gray-600">
        Reads <code>data/products.parquet</code>, embeds every product for semantic search (~2 min
        the first time, then cached in <code>data/embeddings/</code>), recreates
        the <code>products</code> index with its mapping, and bulk-loads every product in batches of 1,000.
      </p>

      <div className="space-y-4 rounded-lg border bg-white p-6">
        <div className="flex items-center justify-between">
          <span className="text-sm">
            Documents in index: <b>{status?.docs_in_index.toLocaleString() ?? "…"}</b>
          </span>
          <button onClick={start} disabled={status?.state === "running"}
            className="rounded-lg bg-black px-4 py-2 text-sm text-white disabled:opacity-40">
            {status?.state === "running" ? "Indexing…" : "Start indexing"}
          </button>
        </div>

        {status && status.state !== "idle" && (
          <>
            <div className="h-3 overflow-hidden rounded-full bg-gray-200">
              <div className={`h-full transition-all ${status.state === "failed" ? "bg-red-500" : "bg-green-600"}`}
                style={{ width: `${pct}%` }} />
            </div>
            <dl className="grid grid-cols-2 gap-2 text-sm">
              <dt className="text-gray-500">State</dt><dd className="font-semibold">{status.state}{status.phase && status.state === "running" && ` · ${status.phase}`}</dd>
              <dt className="text-gray-500">Embedded</dt>
              <dd>{status.embedded.toLocaleString()} / {status.total.toLocaleString()}</dd>
              <dt className="text-gray-500">Indexed</dt>
              <dd>{status.indexed.toLocaleString()} / {status.total.toLocaleString()} ({pct.toFixed(1)}%)</dd>
              <dt className="text-gray-500">Failed</dt><dd>{status.failed}</dd>
              <dt className="text-gray-500">Elapsed</dt><dd>{status.elapsed_s}s · {rate.toLocaleString()} docs/s</dd>
            </dl>
          </>
        )}
        {(error || status?.error) && (
          <p className="rounded bg-red-50 p-3 text-sm text-red-700">{error ?? status?.error}</p>
        )}
      </div>
    </div>
  );
}
