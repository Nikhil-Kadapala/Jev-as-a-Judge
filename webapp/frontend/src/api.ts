import type { DatasetInfo, JobResult, JobSummary, JudgeInfo } from "./types";

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  judges: () => getJson<JudgeInfo[]>("/api/judges"),
  datasets: () => getJson<DatasetInfo[]>("/api/datasets"),
  job: (id: string) => getJson<JobResult>(`/api/jobs/${id}`),
  start: (body: { judge: string; dataset: string; seed: number | null; use_cache: boolean }) =>
    getJson<JobSummary>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  events: (id: string) => new EventSource(`/api/jobs/${id}/events`),
  evalUrl: (id: string, pipeline: string) => `/api/jobs/${id}/eval/${pipeline}`,
};
