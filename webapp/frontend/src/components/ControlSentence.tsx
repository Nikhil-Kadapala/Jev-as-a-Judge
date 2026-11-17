import type { DatasetInfo, JudgeInfo } from "../types";

interface Props {
  judges: JudgeInfo[];
  datasets: DatasetInfo[];
  judge: string;
  dataset: string;
  seed: string;
  useCache: boolean;
  busy: boolean;
  onChange: (patch: Partial<{ judge: string; dataset: string; seed: string; useCache: boolean }>) => void;
  onJudge: () => void;
}

/** The whole control panel is one sentence with blanks to fill in. */
export function ControlSentence(p: Props) {
  const judge = p.judges.find((j) => j.key === p.judge);
  const dataset = p.datasets.find((d) => d.name === p.dataset);
  const ready = !!judge?.available && !!dataset?.available && !p.busy;

  return (
    <section aria-label="Run a judge" className="pt-10 pb-6">
      <p className="font-display text-[clamp(1.6rem,4.2vw,2.75rem)] font-semibold leading-[1.35] tracking-tight text-ink">
        Judge 10 random runs on one random topic from{" "}
        <label className="sr-only" htmlFor="dataset">Dataset</label>
        <select
          id="dataset"
          className="blank"
          value={p.dataset}
          onChange={(e) => p.onChange({ dataset: e.target.value })}
        >
          {p.datasets.map((d) => (
            <option key={d.name} value={d.name} disabled={!d.available}>
              {d.name}
              {d.available ? "" : " (not fetched)"}
            </option>
          ))}
        </select>{" "}
        with{" "}
        <label className="sr-only" htmlFor="judge">Judge model</label>
        <select
          id="judge"
          className="blank"
          value={p.judge}
          onChange={(e) => p.onChange({ judge: e.target.value })}
        >
          {p.judges.map((j) => (
            <option key={j.key} value={j.key}>
              {j.label}
            </option>
          ))}
        </select>
        , seed{" "}
        <label className="sr-only" htmlFor="seed">Seed (blank for random)</label>
        <input
          id="seed"
          className="blank min-w-[3.5ch]"
          inputMode="numeric"
          placeholder="any"
          value={p.seed}
          onChange={(e) => p.onChange({ seed: e.target.value.replace(/\D/g, "").slice(0, 10) })}
        />
        .
      </p>

      <div className="mt-6 flex flex-wrap items-center gap-x-6 gap-y-3">
        <button
          type="button"
          disabled={!ready}
          onClick={p.onJudge}
          className="rounded-md bg-cobalt px-6 py-2.5 font-display text-lg font-semibold text-white transition-opacity hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {p.busy ? "Judging…" : "Judge"}
        </button>
        <button
          type="button"
          disabled={p.busy}
          onClick={() => p.onChange({ seed: String(1 + Math.floor(Math.random() * 99999)) })}
          className="text-sm text-graphite underline decoration-rule underline-offset-4 hover:text-ink disabled:opacity-40"
        >
          Pick a new seed
        </button>
        <label className="flex items-center gap-2 text-sm text-graphite">
          <input
            type="checkbox"
            checked={p.useCache}
            onChange={(e) => p.onChange({ useCache: e.target.checked })}
            className="accent-[var(--color-cobalt)]"
          />
          Reuse cached answers (no model call for a response judged before)
        </label>
      </div>

      <div className="mt-4 max-w-[75ch] space-y-1 text-sm text-graphite">
        {judge && (
          <p>
            {judge.label} runs {judge.pipelines.length === 1 ? "one pipeline" : "two pipelines"}:{" "}
            {judge.pipelines.map((x) => x.label.toLowerCase()).join("; ")}. Model: {judge.model}.
          </p>
        )}
        {judge?.note && <p>{judge.note}</p>}
        {judge && !judge.available && (
          <p className="text-alarm">
            {judge.label} is not configured. Set {judge.missing.join(", ")} in your shell or in
            webapp/.env, then restart the server.
          </p>
        )}
        {dataset?.available && (
          <p>
            {dataset.windowed
              ? `The topic is picked from the first ${dataset.window} topics of the topics file, then 10 of the runs that answered it (${dataset.runs} runs in all).`
              : `kiddie is synthetic, so any of its ${dataset.window_topics} topics can be picked.`}
            {dataset.full_topics === 0 &&
              ` No topic here has 10 runs, so every run that answered the picked topic is judged (${dataset.runs} runs at most).`}
          </p>
        )}
      </div>
    </section>
  );
}
