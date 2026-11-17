import { pen, topicName } from "../lib";
import type { JobSummary } from "../types";

/** Sampling, then each pipeline: a real sequence, so it is numbered. */
export function Progress({ job }: { job: JobSummary }) {
  const sampled = job.sampled.length > 0;
  const steps = [
    {
      key: "sample",
      title: "Draw the sample",
      status: sampled ? "done" : job.status === "error" ? "error" : "running",
      detail: sampled
        ? `${job.sampled.length} runs on ${topicName(job.topic, job.topic_title)}, seed ${job.seed}${job.short ? " (fewer than 10 runs answered it)" : ""}`
        : "reading run files",
      done: sampled ? 1 : 0,
      total: 1,
      color: "bg-ink",
    },
    ...job.pipelines.map((p) => ({
      key: p.key,
      title: p.label,
      status: p.status,
      detail:
        p.status === "error"
          ? p.error ?? "failed"
          : p.status === "pending"
            ? "waiting"
            : `${p.done} of ${p.total || job.sampled.length} responses judged${
                p.finished && p.started ? ` in ${(p.finished - p.started).toFixed(1)} s` : ""
              }${p.no_call ? ` (${p.no_call} without a model call)` : ""}`,
      done: p.done,
      total: p.total || 1,
      color: pen(p.key).bg,
    })),
  ];

  return (
    <ol className={`grid gap-px overflow-hidden rounded-lg border border-rule bg-rule ${steps.length === 2 ? "sm:grid-cols-2" : "sm:grid-cols-3"}`} aria-live="polite">
      {steps.map((s, i) => (
        <li key={s.key} className="bg-sheet px-4 py-3">
          <div className="flex items-baseline gap-2">
            <span className="font-display text-sm font-semibold text-graphite">{i + 1}</span>
            <span className="font-display font-semibold">{s.title}</span>
          </div>
          <div className="mt-2 h-1 rounded bg-rule/60">
            <div
              className={`h-1 rounded ${s.status === "error" ? "bg-alarm" : s.color} transition-[width] duration-300`}
              style={{ width: `${s.status === "done" ? 100 : Math.round((100 * s.done) / s.total)}%` }}
            />
          </div>
          <p className={`mt-1.5 text-sm ${s.status === "error" ? "text-alarm" : "text-graphite"}`}>
            {s.detail}
          </p>
        </li>
      ))}
    </ol>
  );
}
