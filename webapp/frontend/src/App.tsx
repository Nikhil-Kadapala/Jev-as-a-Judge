import { useCallback, useEffect, useRef, useState } from "react";

import { api } from "./api";
import { ControlSentence } from "./components/ControlSentence";
import { LeaderboardView } from "./components/LeaderboardView";
import { Progress } from "./components/Progress";
import { Samples } from "./components/Samples";
import type { DatasetInfo, JobResult, JobSummary, JudgeInfo, PipelineState } from "./types";

type Form = { judge: string; dataset: string; seed: string; useCache: boolean };

export default function App() {
  const [judges, setJudges] = useState<JudgeInfo[]>([]);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [form, setForm] = useState<Form>({ judge: "jev", dataset: "kiddie", seed: "", useCache: true });
  const [job, setJob] = useState<JobSummary | null>(null);
  const [result, setResult] = useState<JobResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const source = useRef<EventSource | null>(null);

  useEffect(() => {
    Promise.all([api.judges(), api.datasets()])
      .then(([j, d]) => {
        setJudges(j);
        setDatasets(d);
      })
      .catch((e: Error) => setError(`Could not reach the playground server: ${e.message}`));
    return () => source.current?.close();
  }, []);

  const follow = useCallback((summary: JobSummary) => {
    source.current?.close();
    const es = api.events(summary.id);
    source.current = es;
    const patchPipeline = (key: string, patch: Partial<PipelineState>) =>
      setJob((j) =>
        j && { ...j, pipelines: j.pipelines.map((p) => (p.key === key ? { ...p, ...patch } : p)) },
      );
    es.addEventListener("sampled", (e) => {
      const d = JSON.parse((e as MessageEvent).data);
      setJob((j) => j && { ...j, status: "running", sampled: d.sampled, window: d.window, pool_size: d.pool_size, topic: d.topic, topic_title: d.topic_title, short: d.short });
    });
    es.addEventListener("pipeline", (e) => {
      const d = JSON.parse((e as MessageEvent).data);
      const now = d.time as number;
      patchPipeline(d.key, {
        status: d.status,
        done: d.done,
        total: d.total,
        no_call: d.no_call ?? 0,
        error: d.error ?? null,
        ...(d.status === "running" ? { started: now } : { finished: now }),
      });
    });
    es.addEventListener("progress", (e) => {
      const d = JSON.parse((e as MessageEvent).data);
      patchPipeline(d.key, { done: d.done, total: d.total, no_call: d.no_call ?? 0 });
    });
    es.addEventListener("finished", async () => {
      es.close();
      try {
        const r = await api.job(summary.id);
        setJob(r);
        setResult(r);
      } catch (err) {
        setError((err as Error).message);
      }
    });
  }, []);

  const start = async () => {
    setError(null);
    setResult(null);
    try {
      const summary = await api.start({
        judge: form.judge,
        dataset: form.dataset,
        seed: form.seed ? Number(form.seed) : null,
        use_cache: form.useCache,
      });
      setJob(summary);
      setForm((f) => ({ ...f, seed: String(summary.seed) }));
      follow(summary);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const busy = !!job && (job.status === "sampling" || job.status === "running");
  const hasResults = result && Object.values(result.results).some((r) => r.leaderboard);

  return (
    <div className="mx-auto max-w-6xl px-4 sm:px-8">
      <header className="flex items-baseline justify-between border-b border-rule pt-5 pb-3">
        <h1 className="font-display text-lg font-semibold">Judge Playground</h1>
        <p className="hidden text-sm text-graphite sm:block">TREMA judges for TREC AutoJudge</p>
      </header>

      <ControlSentence
        judges={judges}
        datasets={datasets}
        judge={form.judge}
        dataset={form.dataset}
        seed={form.seed}
        useCache={form.useCache}
        busy={busy}
        onChange={(patch) => setForm((f) => ({ ...f, ...patch }))}
        onJudge={start}
      />

      {error && (
        <p role="alert" className="mb-6 rounded-md border border-alarm/40 bg-alarm/10 px-4 py-3 text-sm text-alarm">
          {error}
        </p>
      )}

      {job && <Progress job={job} />}
      {job?.status === "error" && job.error && !error && (
        <p role="alert" className="mt-4 text-sm text-alarm">The run stopped: {job.error}</p>
      )}

      {result && hasResults && (
        <>
          <LeaderboardView key={`lb-${result.id}`} job={result} />
          <Samples key={`s-${result.id}`} job={result} />
        </>
      )}

      {!job && judges.length > 0 && (
        <p className="max-w-[70ch] border-t border-rule pt-6 pb-24 text-graphite">
          Pick a dataset and a judge, then choose Judge. The run uses the same workflow, variants and
          leaderboard as <code className="font-mono text-sm">auto-judge run</code>, on a fresh random
          sample each time unless you fix the seed.
        </p>
      )}
    </div>
  );
}
