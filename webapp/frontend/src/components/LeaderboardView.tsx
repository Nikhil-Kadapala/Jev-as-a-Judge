import { Fragment, useMemo, useState } from "react";

import { api } from "../api";
import { fmt, indexRows, measureOrder, overallMeasure, pairKey, pen, rankRuns, shortMeasure, topicName } from "../lib";
import type { JobResult } from "../types";

/** The judge's own leaderboard (its *.eval.txt), one tab per pipeline. Nothing is re-aggregated:
 *  the `all` rows are the judge's, and per-topic rows are shown as the judge wrote them. */
export function LeaderboardView({ job }: { job: JobResult }) {
  const keys = job.pipelines.filter((p) => job.results[p.key]?.leaderboard).map((p) => p.key);
  const [tab, setTab] = useState(keys[0]);
  const [open, setOpen] = useState<Set<string>>(new Set());
  const active = keys.includes(tab) ? tab : keys[0];

  const ranks = useMemo(() => {
    const out: Record<string, string[]> = {};
    for (const k of keys) out[k] = rankRuns(job.results[k].leaderboard!);
    return out;
  }, [job, keys]);

  if (!active) return null;
  const lb = job.results[active].leaderboard!;
  const measures = measureOrder(lb);
  const overall = overallMeasure(lb);
  const rows = indexRows(lb.rows);
  const order = ranks[active];
  const other = keys.find((k) => k !== active);
  const sampled = new Set(job.sampled.map((s) => pairKey(s.run_id, s.topic_id)));
  const topicsFor = (run: string) =>
    [...new Set(lb.rows.filter((r) => r.run_id === run && r.topic_id !== "all").map((r) => r.topic_id))];
  const describe = Object.fromEntries(lb.measures.map((m) => [m.name, m.description ?? m.name]));

  const toggle = (run: string) =>
    setOpen((s) => {
      const next = new Set(s);
      if (next.has(run)) next.delete(run);
      else next.add(run);
      return next;
    });

  return (
    <section aria-labelledby="lb-title" className="mt-12">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <h2 id="lb-title" className="font-display text-2xl font-semibold">Leaderboard</h2>
        <div role="tablist" className="flex gap-1 rounded-md border border-rule bg-sheet p-1">
          {keys.map((k) => {
            const p = job.pipelines.find((x) => x.key === k)!;
            return (
              <button
                key={k}
                role="tab"
                aria-selected={k === active}
                onClick={() => setTab(k)}
                className={`rounded px-3 py-1 text-sm font-medium ${
                  k === active ? `${pen(k).bg} text-white` : "text-graphite hover:text-ink"
                }`}
              >
                {k === "pooled" ? "Pooled" : "Base"}
                <span className="sr-only"> pipeline ({p.variant})</span>
              </button>
            );
          })}
        </div>
      </div>
      <p className="mt-2 max-w-[75ch] text-sm text-graphite">
        Exactly what the judge wrote to <code className="font-mono text-[13px]">{lb.file}</code>.
        Every run here answered {topicName(job.topic, job.topic_title)}, so each run's mean is its score on that topic.{" "}
        <a className={`${pen(active).text} underline underline-offset-4`} href={api.evalUrl(job.id, active)}>
          Download {lb.file}
        </a>
      </p>

      <div className="mt-4 overflow-x-auto rounded-lg border border-rule bg-sheet">
        <table className="w-full min-w-[560px] border-collapse text-sm">
          <thead>
            <tr className="border-b border-rule text-left text-graphite">
              <th scope="col" className="py-2 pl-4 pr-2 font-medium">Rank</th>
              <th scope="col" className="px-2 py-2 font-medium">Run</th>
              {measures.map((m) => (
                <th key={m} scope="col" title={describe[m]} className="px-2 py-2 text-right font-medium">
                  {shortMeasure(m)}
                </th>
              ))}
              {other && (
                <th scope="col" className="py-2 pl-2 pr-4 text-right font-medium" title={`Each run's rank in the ${other} pipeline, and how far it moves there`}>
                  Rank in {other === "pooled" ? "pooled" : "base"}
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {order.map((run, i) => {
              const all = rows.get(pairKey(run, "all")) ?? {};
              const otherRank = other ? ranks[other].indexOf(run) : -1;
              // positive: the run ranks higher (a smaller rank number) in the other pipeline
              const moved = otherRank >= 0 ? i - otherRank : 0;
              const isOpen = open.has(run);
              return (
                <Fragment key={run}>
                  <tr className="border-b border-rule/70 last:border-0">
                    <td className="py-2 pl-4 pr-2 font-display font-semibold">{i + 1}</td>
                    <td className="px-2 py-2">
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() => toggle(run)}
                        className="font-medium hover:underline"
                      >
                        <span className={`chev mr-1 inline-block text-graphite ${isOpen ? "rotate-90" : ""}`}>›</span>
                        {run}
                      </button>
                    </td>
                    {measures.map((m) => (
                      <td key={m} className="px-2 py-2 text-right tabular-nums">
                        {m === overall ? (
                          <span className="inline-flex items-center gap-2">
                            <span className="hidden h-1.5 w-16 rounded bg-rule/60 sm:inline-block">
                              <span
                                className={`block h-1.5 rounded ${pen(active).bg}`}
                                style={{ width: `${Math.round((all[m] ?? 0) * 100)}%` }}
                              />
                            </span>
                            <strong>{fmt(all[m])}</strong>
                          </span>
                        ) : (
                          fmt(all[m])
                        )}
                      </td>
                    ))}
                    {other && (
                      <td className="py-2 pl-2 pr-4 text-right tabular-nums text-graphite">
                        {otherRank < 0 ? (
                          "–"
                        ) : (
                          <span
                            title={
                              moved === 0
                                ? `Same rank in ${other}`
                                : `${Math.abs(moved)} place${Math.abs(moved) > 1 ? "s" : ""} ${moved > 0 ? "higher" : "lower"} in ${other}`
                            }
                          >
                            <span className="text-ink">#{otherRank + 1}</span>{" "}
                            <span className={moved === 0 ? "" : pen(other!).text}>
                              {moved === 0 ? "=" : moved > 0 ? `↑${moved}` : `↓${-moved}`}
                            </span>
                          </span>
                        )}
                      </td>
                    )}
                  </tr>
                  {isOpen &&
                    topicsFor(run).map((t) => {
                      const v = rows.get(pairKey(run, t)) ?? {};
                      const wasSampled = sampled.has(pairKey(run, t));
                      return (
                        <tr key={t} className="border-b border-rule/50 bg-paper/50 text-graphite">
                          <td />
                          <td className="px-2 py-1.5 pl-6">
                            topic {t}
                            {!wasSampled && (
                              <span className="ml-2 text-xs">(not in the sample: the judge never saw this run's answer and scored it 0.0 as missing)</span>
                            )}
                          </td>
                          {measures.map((m) => (
                            <td key={m} className="px-2 py-1.5 text-right tabular-nums">{fmt(v[m])}</td>
                          ))}
                          {other && <td />}
                        </tr>
                      );
                    })}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
