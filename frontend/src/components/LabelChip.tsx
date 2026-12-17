import type { Label } from "@/lib/api";

const STYLE: Record<string, string> = {
  E: "bg-green-600 text-white",
  S: "bg-blue-500 text-white",
  C: "bg-amber-400 text-black",
  I: "bg-red-500 text-white",
  none: "bg-gray-200 text-gray-500",
};
const TITLE: Record<string, string> = {
  E: "Exact", S: "Substitute", C: "Complement", I: "Irrelevant", none: "Not judged",
};

export function LabelChip({ label }: { label: Label }) {
  const key = label ?? "none";
  return (
    <span title={TITLE[key]}
      className={`inline-flex h-6 w-6 items-center justify-center rounded text-xs font-bold ${STYLE[key]}`}>
      {label ?? "?"}
    </span>
  );
}

export function LabelLegend() {
  return (
    <div className="flex flex-wrap gap-3 text-xs text-gray-600">
      {(["E", "S", "C", "I", null] as Label[]).map((l) => (
        <span key={l ?? "none"} className="flex items-center gap-1">
          <LabelChip label={l} /> {TITLE[l ?? "none"]}
        </span>
      ))}
    </div>
  );
}
