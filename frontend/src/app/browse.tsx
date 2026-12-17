"use client";

import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { getJSON, type SearchResponse } from "@/lib/api";

const PAGE_SIZE = 24;
const FACET_NAMES = ["brand", "color"] as const;

export default function Browse() {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();

  const q = params.get("q") ?? "";
  const page = Number(params.get("page") ?? "1");
  const selected = Object.fromEntries(FACET_NAMES.map((f) => [f, params.getAll(f)]));

  const [data, setData] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showQuery, setShowQuery] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    getJSON<SearchResponse>(`/search?${params.toString()}&size=${PAGE_SIZE}`, { signal: ctrl.signal })
      .then((d) => { setData(d); setError(null); })
      .catch((e) => { if (e.name !== "AbortError") setError(String(e)); });
    return () => ctrl.abort();
  }, [params]);

  // Every change goes through the URL: shareable, and the back button works.
  function navigate(mutate: (p: URLSearchParams) => void) {
    const next = new URLSearchParams(params.toString());
    mutate(next);
    router.push(`${pathname}?${next.toString()}`);
  }

  function toggleFacet(name: string, value: string) {
    navigate((p) => {
      const values = p.getAll(name);
      p.delete(name);
      const nextValues = values.includes(value) ? values.filter((v) => v !== value) : [...values, value];
      nextValues.forEach((v) => p.append(name, v));
      p.delete("page"); // new filter -> back to page 1
    });
  }

  // Elasticsearch serves at most 10,000 results per search (max_result_window).
  const pages = data ? Math.ceil(Math.min(data.total, 10_000) / PAGE_SIZE) : 0;

  return (
    <div className="space-y-4">
      {/* key={q}: when the URL query changes (back button, a link), React rebuilds
          the form, so the box shows the new query without syncing state by hand. */}
      <form key={q} className="flex gap-2" onSubmit={(e) => {
        e.preventDefault();
        const text = String(new FormData(e.currentTarget).get("q") ?? "");
        navigate((p) => { p.set("q", text); p.delete("page"); });
      }}>
        <input name="q" defaultValue={q} autoFocus
          placeholder="Search products… e.g. michael kors backpack women"
          className="flex-1 rounded-lg border bg-white px-4 py-2 outline-none focus:ring-2 focus:ring-black" />
        <button className="rounded-lg bg-black px-5 py-2 text-white">Search</button>
      </form>

      {error && <p className="rounded bg-red-50 p-3 text-red-700">{error}</p>}

      {data && (
        <div className="flex items-center justify-between text-sm text-gray-600">
          <span>
            {data.total.toLocaleString()} results{q && <> for <b>“{q}”</b></>} · {data.took_ms} ms
          </span>
          <button onClick={() => setShowQuery((s) => !s)} className="underline">
            {showQuery ? "Hide" : "Show"} Elasticsearch query
          </button>
        </div>
      )}
      {data && showQuery && (
        <pre className="max-h-80 overflow-auto rounded-lg bg-gray-900 p-4 text-xs text-green-300">
          {JSON.stringify(data.es_query, null, 2)}
        </pre>
      )}

      <div className="flex gap-6">
        <aside className="w-56 shrink-0 space-y-6">
          {data && FACET_NAMES.map((name) => (
            <div key={name}>
              <h3 className="mb-2 text-sm font-semibold uppercase text-gray-500">{name}</h3>
              <ul className="space-y-1">
                {data.facets[name]?.map((f) => (
                  <li key={f.value}>
                    <label className="flex cursor-pointer items-center gap-2 text-sm">
                      <input type="checkbox" checked={selected[name].includes(f.value)}
                        onChange={() => toggleFacet(name, f.value)} />
                      <span className="flex-1 truncate capitalize">{f.value}</span>
                      <span className="text-gray-400">{f.count}</span>
                    </label>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </aside>

        <section className="flex-1">
          <div className="grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-4">
            {data?.results.map((p) => (
              <Link key={p.product_id} href={`/product/${p.product_id}`}
                className="group rounded-lg border bg-white p-3 hover:shadow-md">
                <div className="flex h-44 items-center justify-center">
                  {p.image_url
                    // eslint-disable-next-line @next/next/no-img-element
                    ? <img src={p.image_url} alt={p.title} loading="lazy" className="max-h-44 object-contain" />
                    : <span className="text-gray-300">no image</span>}
                </div>
                <p className="mt-2 text-xs font-semibold uppercase text-gray-500">{p.brand ?? "—"}</p>
                <p className="line-clamp-2 text-sm group-hover:underline">{p.title}</p>
                <p className="mt-1 text-xs text-gray-400">score {p.score?.toFixed(2) ?? "—"}</p>
              </Link>
            ))}
          </div>

          {pages > 1 && (
            <div className="mt-6 flex items-center justify-center gap-4 text-sm">
              <button disabled={page <= 1} onClick={() => navigate((p) => p.set("page", String(page - 1)))}
                className="rounded border bg-white px-3 py-1 disabled:opacity-40">← Prev</button>
              <span>Page {page} of {pages.toLocaleString()}</span>
              <button disabled={page >= pages} onClick={() => navigate((p) => p.set("page", String(page + 1)))}
                className="rounded border bg-white px-3 py-1 disabled:opacity-40">Next →</button>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
