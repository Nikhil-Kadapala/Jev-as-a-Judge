import type { EvalRow, Leaderboard, TraceRecord } from "./types";

/** Pipeline pen colours: base is cobalt, pooled is plum. */
export const pen = (key: string) =>
  key === "pooled"
    ? { text: "text-plum", bg: "bg-plum", border: "border-plum" }
    : { text: "text-cobalt", bg: "bg-cobalt", border: "border-cobalt" };

export const pairKey = (run: string, topic: string) => `${run}\u0000${topic}`;

export const overallMeasure = (lb: Leaderboard | null) =>
  lb?.measures.find((m) => m.name.endsWith("_OVERALL"))?.name ??
  lb?.rows.find((r) => r.measure.endsWith("_OVERALL"))?.measure ??
  null;

/** Measure names in the order the judge's measures.yml declares them. */
export const measureOrder = (lb: Leaderboard) => {
  const declared = lb.measures.map((m) => m.name);
  const seen = new Set(lb.rows.map((r) => r.measure));
  return [...declared.filter((m) => seen.has(m)), ...[...seen].filter((m) => !declared.includes(m))];
};

/** (run, topic) -> measure -> value, straight from the judge's eval.txt rows. */
export function indexRows(rows: EvalRow[]) {
  const map = new Map<string, Record<string, number>>();
  for (const r of rows) {
    const k = pairKey(r.run_id, r.topic_id);
    const entry = map.get(k) ?? {};
    entry[r.measure] = r.value;
    map.set(k, entry);
  }
  return map;
}

/** Runs ranked by the judge's own `all` row for its OVERALL measure (ties keep run order). */
export function rankRuns(lb: Leaderboard): string[] {
  const overall = overallMeasure(lb);
  const all = lb.rows.filter((r) => r.topic_id === "all" && r.measure === overall);
  return all
    .slice()
    .sort((a, b) => b.value - a.value || a.run_id.localeCompare(b.run_id))
    .map((r) => r.run_id);
}

export const fmt = (v: number | undefined) => (v === undefined ? "–" : v.toFixed(3));

export const shortMeasure = (m: string) =>
  m.replace(/^(JEV|GPT)_/, "").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());

export interface CoverageItem {
  id: string;
  label: string;
  kind: "need" | "nugget question" | "nugget claim";
  answers: string[];
  probability: number | null;
}

/** Jev coverage questions (need_<i>) with the answer's probability, from a trace record. */
export function coverageItems(t: TraceRecord): CoverageItem[] {
  const questions = (t.request?.questions ?? {}) as Record<string, { instructions?: unknown }>;
  const answers = ((t.raw?.answers ?? {}) as Record<string, { noul?: number }>) || {};
  const parsedNeeds = ((t.parsed?.needs as number[] | undefined) ?? []).slice();
  const ids = Object.keys(questions).filter((k) => k.startsWith("need_"));
  return ids.map((id, i) => {
    const ins = questions[id]?.instructions as Record<string, unknown> | string | undefined;
    let label = "";
    let kind: CoverageItem["kind"] = "need";
    let accepted: string[] = [];
    if (typeof ins === "string") label = ins;
    else if (ins) {
      if (typeof ins.need === "string") label = ins.need;
      else if (typeof ins.nugget_claim === "string") {
        label = ins.nugget_claim;
        kind = "nugget claim";
      } else if (typeof ins.nugget_question === "string") {
        label = ins.nugget_question;
        kind = "nugget question";
        accepted = Array.isArray(ins.accepted_answers) ? (ins.accepted_answers as string[]) : [];
      }
    }
    const probability = answers[id]?.noul ?? parsedNeeds[i] ?? null;
    return { id, label, kind, answers: accepted, probability };
  });
}

/** "topic 42, “Title”" or just "topic 42" when the topics file gives no title. */
export const topicName = (id: string | null, title?: string | null) =>
  title ? `topic ${id}, “${title}”` : `topic ${id}`;
