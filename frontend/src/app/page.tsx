import { Suspense } from "react";
import Browse from "./browse";

// Browse reads the URL query (?q=&page=&brand=), so it must sit inside Suspense.
export default function Page() {
  return (
    <Suspense fallback={<p className="text-gray-500">Loading…</p>}>
      <Browse />
    </Suspense>
  );
}
