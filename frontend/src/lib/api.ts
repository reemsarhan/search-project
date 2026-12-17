export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Product = {
  product_id: string;
  title: string;
  brand?: string;
  color?: string;
  image_url?: string;
  description?: string;
  bullets?: string;
  score?: number;
};

export type Facet = { value: string; count: number };

export type SearchResponse = {
  query: string;
  page: number;
  size: number;
  total: number;
  took_ms: number;
  results: Product[];
  facets: Record<string, Facet[]>;
  es_query: unknown;
};

export type IndexStatus = {
  state: "idle" | "running" | "done" | "failed";
  total: number;
  indexed: number;
  failed: number;
  elapsed_s: number;
  error: string | null;
  docs_in_index: number;
};

export type Label = "E" | "S" | "C" | "I" | null;

export type RunSummary = {
  id: string;
  variant: string;
  k: number;
  queries: number;
  queries_with_exact: number;
  "ndcg@10": number;
  "mrr@10": number;
  "precision@10": number;
  "recall@10": number;
  "judged@10": number;
  zero_results: number;
  seconds: number;
};

export type QueryRow = {
  query_id: number;
  query: string;
  has_exact: boolean;
  ndcg: number;
  rr: number;
  precision: number;
  recall: number;
  judged: number;
  n_results: number;
  top: { product_id: string; label: Label }[];
};

export async function getJSON<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, { cache: "no-store", ...init });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}
