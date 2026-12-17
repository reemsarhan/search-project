"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { LabelChip, LabelLegend } from "@/components/LabelChip";
import { getJSON, type QueryRow, type RunSummary } from "@/lib/api";

type RunsResponse = { runs: RunSummary[]; job: { state: string; error: string | null } };
type RunDetail = { total: number; rows: QueryRow[] };
type SortKey = "ndcg" | "ndcg_judged" | "rr" | "precision" | "recall" | "judged" | "query";

const VARIANTS: { value: string; label: string }[] = [
  { value: "lexical", label: "Lexical (BM25)" },
  { value: "semantic", label: "Semantic (kNN)" },
  { value: "hybrid", label: "Hybrid (RRF)" },
  { value: "lexical+rerank", label: "Lexical + re-rank" },
  { value: "hybrid+rerank", label: "Hybrid + re-rank" },
  { value: "lexical+rerank-noquery", label: "Lexical + re-rank, no query history" },
  { value: "hybrid+rerank-noquery", label: "Hybrid + re-rank, no query history" },
];

const METRICS: { key: keyof RunSummary; label: string; help: string }[] = [
  { key: "ndcg@10", label: "NDCG@10", help: "Ordering quality of the top 10 with graded labels (E=1, S=.1, C=.01). 1 = ideal order." },
  { key: "ndcg_judged@10", label: "Judged NDCG@10", help: "NDCG with unlabeled products removed first: only the order of judged products counts. Fair to the re-ranker." },
  { key: "mrr@10", label: "MRR@10", help: "1 / rank of the first Exact product. 0.5 ≈ first exact hit at position 2." },
  { key: "precision@10", label: "Precision@10", help: "Share of the top 10 that is Exact." },
  { key: "recall@10", label: "Recall@10", help: "Share of a query's Exact products that made the top 10." },
  { key: "judged@10", label: "Judged@10", help: "Share of the top 10 that has any label. Low = the metrics above are a floor." },
  { key: "zero_results", label: "Zero results", help: "Share of queries that returned nothing." },
];

const COLUMNS: { key: SortKey; label: string }[] = [
  { key: "query", label: "Query" },
  { key: "ndcg", label: "NDCG" },
  { key: "ndcg_judged", label: "J-NDCG" },
  { key: "rr", label: "RR" },
  { key: "precision", label: "P@10" },
  { key: "recall", label: "R@10" },
  { key: "judged", label: "Judged" },
];

const PAGE = 50;

export default function Dashboard() {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [job, setJob] = useState<RunsResponse["job"] | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [sort, setSort] = useState<SortKey>("ndcg");
  const [order, setOrder] = useState<"asc" | "desc">("asc");
  const [filter, setFilter] = useState("");
  const [onlyExact, setOnlyExact] = useState(true);
  const [page, setPage] = useState(1);
  const [sample, setSample] = useState("2000");
  const [variant, setVariant] = useState("lexical");
  const [error, setError] = useState<string | null>(null);

  const loadRuns = useCallback(() => {
    getJSON<RunsResponse>("/eval/runs")
      .then((d) => {
        setRuns(d.runs);
        setJob(d.job);
        setRunId((cur) => cur ?? d.runs[0]?.id ?? null);
      })
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(loadRuns, [loadRuns]);

  // While an evaluation runs, poll; when it finishes, select the new run.
  useEffect(() => {
    if (job?.state !== "running") return;
    const t = setInterval(() => {
      getJSON<RunsResponse>("/eval/runs").then((d) => {
        setJob(d.job);
        if (d.job.state !== "running") { setRuns(d.runs); setRunId(d.runs[0]?.id ?? null); }
      });
    }, 2000);
    return () => clearInterval(t);
  }, [job?.state]);

  useEffect(() => {
    if (!runId) return;
    const qs = new URLSearchParams({
      sort, order, q: filter, only_with_exact: String(onlyExact), page: String(page), size: String(PAGE),
    });
    getJSON<RunDetail>(`/eval/runs/${runId}?${qs}`).then(setDetail).catch((e) => setError(String(e)));
  }, [runId, sort, order, filter, onlyExact, page]);

  function sortBy(key: SortKey) {
    if (key === sort) setOrder((o) => (o === "asc" ? "desc" : "asc"));
    else { setSort(key); setOrder("asc"); }
    setPage(1);
  }

  async function runEval() {
    setError(null);
    const limit = sample === "all" ? "" : `&limit=${sample}`;
    try {
      setJob(await getJSON(`/eval/run?variant=${encodeURIComponent(variant)}${limit}`, { method: "POST" }));
    } catch (e) {
      setError(String(e));
    }
  }

  const current = runs.find((r) => r.id === runId);
  const pages = detail ? Math.ceil(detail.total / PAGE) : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-2xl font-semibold">Evaluation</h1>
        <div className="flex items-center gap-2 text-sm">
          <select value={runId ?? ""} onChange={(e) => { setRunId(e.target.value); setPage(1); }}
            className="rounded border bg-white px-2 py-1">
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.id} · {r.queries.toLocaleString()} queries
              </option>
            ))}
          </select>
          <select value={variant} onChange={(e) => setVariant(e.target.value)} className="rounded border bg-white px-2 py-1">
            {VARIANTS.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}
          </select>
          <select value={sample} onChange={(e) => setSample(e.target.value)} className="rounded border bg-white px-2 py-1">
            <option value="2000">2,000 queries (~20s)</option>
            <option value="5000">5,000 queries</option>
            <option value="all">All queries (re-rank: the 20% test split)</option>
          </select>
          <button onClick={runEval} disabled={job?.state === "running"}
            className="rounded bg-black px-3 py-1 text-white disabled:opacity-40">
            {job?.state === "running" ? "Running…" : "Run evaluation"}
          </button>
        </div>
      </div>

      {(error || job?.error) && <p className="rounded bg-red-50 p-3 text-sm text-red-700">{error ?? job?.error}</p>}
      {!runs.length && !error && <p className="text-gray-500">No runs yet: start one above.</p>}

      {current && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4 lg:grid-cols-7">
          {METRICS.map((m) => (
            <div key={m.key} className="rounded-lg border bg-white p-4" title={m.help}>
              <p className="text-xs font-semibold uppercase text-gray-500">{m.label}</p>
              <p className="text-2xl font-semibold tabular-nums">{fmt(current[m.key])}</p>
              <p className="mt-1 text-xs leading-snug text-gray-500">{m.help}</p>
            </div>
          ))}
        </div>
      )}

      {runs.length > 1 && <CompareRuns runs={runs} current={runId} onPick={(id) => { setRunId(id); setPage(1); }} />}

      {detail && (
        <div className="space-y-3 rounded-lg border bg-white p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3 text-sm">
              <input value={filter} onChange={(e) => { setFilter(e.target.value); setPage(1); }}
                placeholder="Filter queries…" className="rounded border px-2 py-1" />
              <label className="flex items-center gap-1">
                <input type="checkbox" checked={onlyExact}
                  onChange={(e) => { setOnlyExact(e.target.checked); setPage(1); }} />
                only queries with an Exact product
              </label>
              <span className="text-gray-500">{detail.total.toLocaleString()} queries</span>
            </div>
            <LabelLegend />
          </div>

          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left text-gray-500">
                {COLUMNS.map((c) => (
                  <th key={c.key} onClick={() => sortBy(c.key)} className="cursor-pointer select-none py-2 pr-3">
                    {c.label} {sort === c.key ? (order === "asc" ? "▲" : "▼") : ""}
                  </th>
                ))}
                <th className="py-2">Top 10 (labels)</th>
              </tr>
            </thead>
            <tbody>
              {detail.rows.map((r) => (
                <tr key={r.query_id} className="border-b last:border-0 hover:bg-gray-50">
                  <td className="max-w-xs py-2 pr-3">
                    <Link href={`/?q=${encodeURIComponent(r.query)}`} className="hover:underline">{r.query}</Link>
                  </td>
                  {(["ndcg", "ndcg_judged", "rr", "precision", "recall", "judged"] as const).map((k) => (
                    <td key={k} className="py-2 pr-3 tabular-nums">{r[k]?.toFixed(2) ?? "—"}</td>
                  ))}
                  <td className="py-2">
                    <div className="flex gap-1">
                      {r.top.map((t) => (
                        <Link key={t.product_id} href={`/product/${t.product_id}`}><LabelChip label={t.label} /></Link>
                      ))}
                      {r.n_results === 0 && <span className="text-xs text-red-500">no results</span>}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {pages > 1 && (
            <div className="flex items-center justify-center gap-4 text-sm">
              <button disabled={page <= 1} onClick={() => setPage(page - 1)}
                className="rounded border px-3 py-1 disabled:opacity-40">← Prev</button>
              <span>Page {page} of {pages}</span>
              <button disabled={page >= pages} onClick={() => setPage(page + 1)}
                className="rounded border px-3 py-1 disabled:opacity-40">Next →</button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function fmt(v: unknown, digits = 3) {
  return typeof v === "number" ? v.toFixed(digits) : "—";
}

// Every run side by side. Compare runs on the SAME split: re-rank runs are scored
// on the 20% test queries only, so compare them with lexical/hybrid runs on "test".
function CompareRuns({ runs, current, onPick }: {
  runs: RunSummary[]; current: string | null; onPick: (id: string) => void;
}) {
  const cols = METRICS.filter((m) => m.key !== "zero_results");
  return (
    <div className="overflow-x-auto rounded-lg border bg-white p-4">
      <h2 className="mb-2 text-sm font-semibold uppercase text-gray-500">All runs</h2>
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b text-left text-gray-500">
            <th className="py-2 pr-3">Run</th><th className="pr-3">Variant</th><th className="pr-3">Split</th>
            <th className="pr-3">Queries</th>
            {cols.map((m) => <th key={m.key} className="pr-3" title={m.help}>{m.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} onClick={() => onPick(r.id)}
              className={`cursor-pointer border-b last:border-0 hover:bg-gray-50 ${r.id === current ? "bg-gray-100 font-semibold" : ""}`}>
              <td className="py-1.5 pr-3 text-gray-500">{r.id.slice(0, 15)}</td>
              <td className="pr-3">{r.variant}</td>
              <td className="pr-3">{r.split ?? "all"}</td>
              <td className="pr-3 tabular-nums">{r.queries.toLocaleString()}</td>
              {cols.map((m) => <td key={m.key} className="pr-3 tabular-nums">{fmt(r[m.key])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
