import { useState } from "react";

import { LazyDetails } from "./Lazy";

type Json = null | boolean | number | string | Json[] | { [k: string]: Json };

function Leaf({ value }: { value: Json }) {
  if (value === null) return <span className="text-graphite">null</span>;
  if (typeof value === "string")
    return <span className="whitespace-pre-wrap break-words text-ink">"{value}"</span>;
  if (typeof value === "number") return <span className="text-cobalt">{value}</span>;
  return <span className="text-plum">{String(value)}</span>;
}

function Node({ name, value, depth }: { name: string | null; value: Json; depth: number }) {
  const isObj = value !== null && typeof value === "object";
  const label = name !== null && <span className="text-graphite">{name}: </span>;
  if (!isObj)
    return (
      <div className="pl-4 -indent-4">
        {label}
        <Leaf value={value} />
      </div>
    );
  const entries = Array.isArray(value)
    ? value.map((v, i) => [String(i), v] as const)
    : Object.entries(value);
  const brackets = Array.isArray(value) ? ["[", "]"] : ["{", "}"];
  return (
    <LazyDetails
      defaultOpen={depth < 2}
      summaryClassName="rounded-sm hover:bg-rule/40"
      summary={
        <>
          <span className="chev mr-1 text-graphite">›</span>
          {label}
          <span className="text-graphite">
            {brackets[0]}
            {entries.length} {Array.isArray(value) ? "items" : "keys"}
            {brackets[1]}
          </span>
        </>
      }
    >
      {() => (
        <div className="ml-[0.3rem] border-l border-rule pl-3">
          {entries.map(([k, v]) => (
            <Node key={k} name={k} value={v} depth={depth + 1} />
          ))}
        </div>
      )}
    </LazyDetails>
  );
}

/** Collapsible JSON with a copy button; the first two levels start open. */
export function JsonTree({ value }: { value: unknown }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(JSON.stringify(value, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  };
  return (
    <div className="relative rounded-md border border-rule bg-paper/70 p-3 font-mono text-[12.5px] leading-relaxed">
      <button
        type="button"
        onClick={copy}
        className="absolute right-2 top-2 rounded border border-rule bg-sheet px-2 py-0.5 font-sans text-xs text-graphite hover:text-ink"
      >
        {copied ? "Copied" : "Copy JSON"}
      </button>
      <Node name={null} value={value as Json} depth={0} />
    </div>
  );
}
