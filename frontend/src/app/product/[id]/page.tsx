import Link from "next/link";
import { Suspense } from "react";
import { notFound } from "next/navigation";
import { API, type Product } from "@/lib/api";

// Cache Components is on: the static shell (back link) is sent at once, and the
// product, which must always be fresh, streams in inside <Suspense>.
export default function ProductPage({ params }: PageProps<"/product/[id]">) {
  return (
    <div className="space-y-6">
      <Link href="/" className="text-sm text-gray-500 hover:underline">← Back to search</Link>
      <Suspense fallback={<div className="h-96 animate-pulse rounded-lg border bg-white" />}>
        <ProductDetail params={params} />
      </Suspense>
    </div>
  );
}

// Server component: fetched on the server, so it arrives already filled in.
async function ProductDetail({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const res = await fetch(`${API}/products/${encodeURIComponent(id)}`, { cache: "no-store" });
  if (res.status === 404) notFound();
  if (!res.ok) throw new Error(`API ${res.status}`);
  const p: Product = await res.json();
  const bullets = p.bullets?.split("\n").map((b) => b.trim()).filter(Boolean) ?? [];

  return (
      <div className="grid gap-8 rounded-lg border bg-white p-6 md:grid-cols-2">
        <div className="flex items-center justify-center">
          {p.image_url
            // eslint-disable-next-line @next/next/no-img-element
            ? <img src={p.image_url} alt={p.title} className="max-h-[28rem] object-contain" />
            : <span className="text-gray-300">no image</span>}
        </div>
        <div className="space-y-4">
          {p.brand && (
            <Link href={`/?brand=${encodeURIComponent(p.brand.toLowerCase())}`}
              className="text-sm font-semibold uppercase text-gray-500 hover:underline">{p.brand}</Link>
          )}
          <h1 className="text-2xl font-semibold">{p.title}</h1>
          <dl className="grid grid-cols-[6rem_1fr] gap-y-1 text-sm">
            <dt className="text-gray-500">Product ID</dt><dd className="font-mono">{p.product_id}</dd>
            {p.color && (<><dt className="text-gray-500">Color</dt><dd>{p.color}</dd></>)}
          </dl>
          {bullets.length > 0 && (
            <ul className="list-disc space-y-1 pl-5 text-sm">
              {bullets.map((b, i) => <li key={i}>{b}</li>)}
            </ul>
          )}
          {p.description && <p className="whitespace-pre-line text-sm text-gray-700">{p.description}</p>}
        </div>
      </div>
  );
}
