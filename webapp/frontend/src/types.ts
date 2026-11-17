export interface PipelineInfo {
  key: string;
  label: string;
  variant: string;
}

export interface JudgeInfo {
  key: string;
  label: string;
  model: string;
  note: string | null;
  available: boolean;
  missing: string[];
  pipelines: PipelineInfo[];
}

export interface DatasetInfo {
  name: string;
  available: boolean;
  note: string | null;
  windowed: boolean;
  window: number | null;
  window_topics?: number;
  runs?: number;
  pool_size?: number;
  full_topics?: number;
}

export interface PipelineState {
  key: string;
  label: string;
  variant: string;
  status: "pending" | "running" | "done" | "error";
  done: number;
  total: number;
  no_call: number;
  error: string | null;
  started: number | null;
  finished: number | null;
}

export interface Pair {
  run_id: string;
  topic_id: string;
}

export interface JobSummary {
  id: string;
  judge: string;
  dataset: string;
  seed: number;
  use_cache: boolean;
  created: number;
  status: "sampling" | "running" | "done" | "error";
  error: string | null;
  window: string[];
  pool_size: number;
  topic: string | null;
  topic_title: string | null;
  short: boolean;
  sampled: Pair[];
  pipelines: PipelineState[];
}

export interface EvalRow {
  run_id: string;
  topic_id: string;
  measure: string;
  value: number;
}

export interface MeasureSpec {
  name: string;
  dtype?: string;
  description?: string;
}

export interface Leaderboard {
  file: string;
  rows: EvalRow[];
  measures: MeasureSpec[];
}

export interface TraceRecord {
  run_id: string;
  topic_id: string;
  cache_key: string | null;
  cache_hit: boolean | null;
  request: Record<string, unknown> | null;
  raw: Record<string, unknown> | null;
  parsed: Record<string, unknown> | null;
  failure: string | null;
  note: string | null;
}

export interface Sentence {
  text: string;
  citations: (string | number)[];
}

export interface SampleItem extends Pair {
  topic: { title?: string | null; background?: string | null; problem_statement?: string | null };
  sentences: Sentence[];
}

export interface JobResult extends JobSummary {
  judge_info: { label: string; note: string | null };
  samples: SampleItem[];
  results: Record<string, { leaderboard: Leaderboard | null; trace: TraceRecord[] }>;
}
