import type { ReactNode } from "react";

import { coverageItems, fmt, indexRows, measureOrder, overallMeasure, pairKey, pen, shortMeasure } from "../lib";
import type { JobResult, SampleItem, TraceRecord } from "../types";
import { JsonTree } from "./JsonTree";
import { LazyDetails } from "./Lazy";

function Disclosure({
  title,
  aside,
  children,
  open,
  level = 1,
}: {
  title: ReactNode;
  aside?: ReactNode;
  children: ReactNode;
  open?: boolean;
  level?: 1 | 2;
}) {
  return (
    <LazyDetails
      defaultOpen={open}
      className={level === 1 ? "border-t border-rule/70" : ""}
      summaryClassName={`flex items-baseline gap-2 ${level === 1 ? "py-2.5" : "py-1.5"} hover:text-ink`}
      summary={
        <>
          <span className="chev w-3 text-graphite">›</span>
          <span className={level === 1 ? "font-medium" : "text-sm font-medium"}>{title}</span>
          {aside && <span className="ml-auto text-xs text-graphite">{aside}</span>}
        </>
      }
    >
      {() => <div className={level === 1 ? "pb-4 pl-5" : "pb-3 pl-5"}>{children}</div>}
    </LazyDetails>
  );
}

function Bar({ value, cls }: { value: number | undefined; cls: string }) {
  return (
    <span className="inline-block h-1.5 w-full rounded bg-rule/60">
      <span className={`block h-1.5 rounded ${cls}`} style={{ width: `${Math.round((value ?? 0) * 100)}%` }} />
    </span>
  );
}

function callStatus(t: TraceRecord | undefined) {
  if (!t) return "no trace";
  if (t.note) return t.note;
  if (t.failure) return `call failed: ${t.failure}`;
  return t.cache_hit ? "answer from cache, no model call" : "fresh model call";
}

function PipelineDetail({ job, sample, pkey }: { job: JobResult; sample: SampleItem; pkey: string }) {
  const res = job.results[pkey];
  const lb = res?.leaderboard;
  const values = lb ? indexRows(lb.rows).get(pairKey(sample.run_id, sample.topic_id)) ?? {} : {};
  const measures = lb ? measureOrder(lb) : [];
  const trace = res?.trace.find((t) => t.run_id === sample.run_id && t.topic_id === sample.topic_id);
  const items = trace && job.judge === "jev" ? coverageItems(trace) : [];
  const p = job.pipelines.find((x) => x.key === pkey)!;
  const c = pen(pkey);

  return (
    <div className={`border-l-2 ${c.border} pl-4`}>
      <h4 className={`font-display font-semibold ${c.text}`}>{p.label}</h4>
      <p className="text-xs text-graphite">{callStatus(trace)}</p>

      <dl className="mt-3 grid max-w-xl grid-cols-[minmax(7rem,auto)_1fr_auto] items-center gap-x-3 gap-y-1.5 text-sm">
        {measures.map((m) => (
          <div key={m} className="contents">
            <dt className={m.endsWith("_OVERALL") ? "font-semibold" : "text-graphite"}>{shortMeasure(m)}</dt>
            <dd><Bar value={values[m]} cls={c.bg} /></dd>
            <dd className="text-right tabular-nums">{fmt(values[m])}</dd>
          </div>
        ))}
      </dl>

      {trace?.parsed && job.judge !== "jev" && (
        <p className="mt-2 text-sm text-graphite">
          Grades (0–3): relevance {String(trace.parsed.relevance)}, usefulness {String(trace.parsed.usefulness)}
        </p>
      )}

      <div className="mt-3">
        {items.length > 0 && (
          <Disclosure
            level={2}
            title={`Coverage items (${items.length})`}
            aside={items[0].kind === "need" ? "request sentences" : "pooled nuggets"}
          >
            <ul className="space-y-2">
              {items.map((it) => (
                <li key={it.id} className="grid grid-cols-[3.5rem_1fr] gap-3 text-sm">
                  <span className="tabular-nums">
                    <span className={c.text}>{it.probability === null ? "–" : it.probability.toFixed(2)}</span>
                    <Bar value={it.probability ?? 0} cls={c.bg} />
                  </span>
                  <span className="max-w-[72ch]">
                    {it.label}
                    {it.answers.length > 0 && (
                      <span className="block text-xs text-graphite">Accepted answers: {it.answers.join("; ")}</span>
                    )}
                  </span>
                </li>
              ))}
            </ul>
          </Disclosure>
        )}
        {trace?.request && (
          <Disclosure level={2} title="Request sent to the model">
            <JsonTree value={trace.request} />
          </Disclosure>
        )}
        {trace && !trace.note && (
          <Disclosure
            level={2}
            title="Raw model response"
            aside={!trace.raw ? "not recorded" : trace.cache_hit ? "cached from an earlier call" : undefined}
          >
            {trace.raw ? (
              <JsonTree value={trace.raw} />
            ) : (
              <p className="text-sm text-graphite">
                {trace.cache_hit
                  ? "This answer was cached before the judges kept raw answers, so only the parsed values below exist. Run once without reusing cached answers to record it."
                  : "No response was received."}
              </p>
            )}
          </Disclosure>
        )}
        {trace?.parsed && (
          <Disclosure level={2} title="Parsed values the judge scored">
            <JsonTree value={trace.parsed} />
          </Disclosure>
        )}
      </div>
    </div>
  );
}

export function Samples({ job }: { job: JobResult }) {
  const keys = job.pipelines.filter((p) => job.results[p.key]).map((p) => p.key);
  const boards = Object.fromEntries(
    keys.map((k) => [k, job.results[k].leaderboard ? indexRows(job.results[k].leaderboard!.rows) : null]),
  );
  const overall = Object.fromEntries(keys.map((k) => [k, overallMeasure(job.results[k].leaderboard)]));

  return (
    <section aria-labelledby="samples-title" className="mt-12 pb-24">
      <h2 id="samples-title" className="font-display text-2xl font-semibold">
        {job.samples.length} answers to topic {job.topic}
      </h2>
      {job.topic_title && (
        <p className="mt-1 max-w-[60ch] font-display text-xl text-ink">{job.topic_title}</p>
      )}
      <p className="mt-2 max-w-[75ch] text-sm text-graphite">
        Open an answer to read it and to see, for each pipeline, the scores, the request sent to the
        model and the model's raw answer.
      </p>

      <ul className="mt-4 rounded-lg border border-rule bg-sheet">
        {job.samples.map((s) => (
          <li key={pairKey(s.run_id, s.topic_id)} className="border-b border-rule last:border-0">
            <LazyDetails
              summaryClassName="grid grid-cols-[1rem_1fr] items-center gap-x-3 gap-y-2 px-4 py-3 hover:bg-paper/60 sm:grid-cols-[1rem_minmax(0,1fr)_14rem]"
              summary={
              <>
                <span className="chev text-graphite">›</span>
                <span className="min-w-0">
                  <span className="block font-medium">run {s.run_id}</span>
                  <span className="block truncate text-sm text-graphite">
                    {s.sentences.map((x) => x.text).join(" ").slice(0, 160) || "Empty response"}
                  </span>
                </span>
                <span className="col-start-2 grid gap-1 sm:col-start-auto">
                  {keys.map((k) => {
                    const v = boards[k]?.get(pairKey(s.run_id, s.topic_id))?.[overall[k] ?? ""];
                    return (
                      <span key={k} className="grid grid-cols-[3.2rem_1fr_2.8rem] items-center gap-2 text-xs">
                        <span className={pen(k).text}>{k === "pooled" ? "pooled" : "base"}</span>
                        <Bar value={v} cls={pen(k).bg} />
                        <span className="text-right tabular-nums">{fmt(v)}</span>
                      </span>
                    );
                  })}
                </span>
              </>
              }
            >
              {() => (
              <div className="px-4 pb-4 pl-11">
                <Disclosure title="Topic" aside={`topic ${s.topic_id}`}>
                  <dl className="max-w-[75ch] space-y-2 text-sm">
                    {(["title", "background", "problem_statement"] as const).map((f) =>
                      s.topic[f] ? (
                        <div key={f}>
                          <dt className="text-graphite">{f === "problem_statement" ? "Problem statement" : f[0].toUpperCase() + f.slice(1)}</dt>
                          <dd className="whitespace-pre-wrap">{s.topic[f]}</dd>
                        </div>
                      ) : null,
                    )}
                  </dl>
                </Disclosure>
                <Disclosure title="Response" aside={`${s.sentences.length} sentences`}>
                  <div className="max-w-[75ch] space-y-1.5 text-[15px] leading-relaxed">
                    {s.sentences.length === 0 && <p className="text-graphite">The response is empty.</p>}
                    {s.sentences.map((sent, i) => (
                      <p key={i}>
                        {sent.text}
                        {sent.citations.length > 0 && (
                          <sup className="ml-1 text-xs text-graphite">[{sent.citations.join(", ")}]</sup>
                        )}
                      </p>
                    ))}
                  </div>
                </Disclosure>
                <Disclosure title="How the judge scored it" open>
                  <div className="grid gap-6 lg:grid-cols-2">
                    {keys.map((k) => (
                      <PipelineDetail key={k} job={job} sample={s} pkey={k} />
                    ))}
                  </div>
                </Disclosure>
              </div>
              )}
            </LazyDetails>
          </li>
        ))}
      </ul>
    </section>
  );
}
