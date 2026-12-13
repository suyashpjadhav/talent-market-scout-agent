"use client";

import { FormEvent, useEffect, useState } from "react";
import styles from "./page.module.css";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

const EXAMPLE_REQUESTS = [
  "Data Analyst, Bangalore",
  "Engineer, Texas",
];

const PIPELINE_STEPS = [
  { id: "intake", label: "Understanding request" },
  { id: "plan_search", label: "Planning search" },
  { id: "fetch_postings", label: "Fetching postings" },
  { id: "broaden", label: "Broadening search" },
  { id: "extract_skills", label: "Extracting skills" },
  { id: "analyse", label: "Analysing" },
  { id: "write_brief", label: "Writing brief" },
];

type SearchPlan = {
  title_variants: string[];
  location: string;
  country_code: string;
  date_posted: "all" | "today" | "3days" | "week" | "month";
  target_postings: number;
  max_pages?: number;
};

type Insight = {
  text: string;
  dimension: "demand" | "pay" | "skills";
  confidence: "High" | "Medium" | "Low";
  posting_count: number;
};

type MarketBrief = {
  summary: string;
  insights: Insight[];
  recommendations: {
    job_title: string;
    salary_band: { currency: string; period: string; low: number; high: number } | null;
    top_skills: string[];
  };
  hiring_outlook: {
    label: "Favourable" | "Competitive" | "Hard to fill";
    reason: string;
  };
  run_notes: {
    location: string;
    questions_asked: string[];
    answers: string[];
    postings_analysed: number;
    fetch_attempts: number;
    page_budget: number;
    pages_used: number;
    outlook_score?: Record<string, number> | null;
    queries_run: string[];
    assumptions: string[];
    preferences_used?: string[];
    data_source: string;
  };
};

type RunMetrics = {
  median_pay: number | null;
  currency: string | null;
  period: string | null;
  postings_with_pay: number;
  top_skills: { name: string; count: number }[];
};

type RunState = {
  thread_id: string;
  status: "running" | "waiting" | "done" | "error";
  current_node: string | null;
  interrupt: {
    type: "clarify" | "plan_approval" | string;
    payload: {
      questions?: string[];
      plan?: SearchPlan;
    };
  } | null;
  brief: MarketBrief | null;
  brief_markdown: string | null;
  metrics?: RunMetrics | null;
  error: string | null;
};

function normalizeStepId(node: string | null): string {
  if (!node) return "intake";
  if (node === "clarify") return "intake";
  if (node === "approve_plan") return "plan_search";
  if (node === "fan_out_skills") return "extract_skills";
  return node;
}

function downloadText(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function formatMoney(amount: number, currency: string, period?: string | null): string {
  const formatted = `${currency} ${Math.round(amount).toLocaleString()}`;
  if (!period) return formatted;
  const map: Record<string, string> = {
    YEAR: "/ yr",
    MONTH: "/ mo",
    HOUR: "/ hr",
  };
  return `${formatted} ${map[period.toUpperCase()] || `/ ${period.toLowerCase()}`}`;
}

const NOT_FOUND_MSG =
  "This run is no longer available (the server may have restarted). Please start a new search.";
const NETWORK_ERR_MSG = "Can't reach the server. Check your connection and try again.";

function mapResponseError(status: number, detail?: string): string {
  if (status === 404) return NOT_FOUND_MSG;
  if (detail && detail.trim()) return detail.trim();
  return `Request failed (${status}). Please try again.`;
}

function mapCaughtError(err: unknown, fallback: string): string {
  if (err instanceof TypeError) return NETWORK_ERR_MSG;
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

export default function HomePage() {
  const [requestInput, setRequestInput] = useState("");
  const [threadId, setThreadId] = useState<string | null>(null);
  const [runState, setRunState] = useState<RunState | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const [clarifyAnswers, setClarifyAnswers] = useState<string[]>([]);

  const [titleVariantsText, setTitleVariantsText] = useState("");
  const [planLocation, setPlanLocation] = useState("");
  const [planCountryCode, setPlanCountryCode] = useState("");
  const [planDatePosted, setPlanDatePosted] = useState<SearchPlan["date_posted"]>("month");
  const [planTargetPostings, setPlanTargetPostings] = useState(50);
  const [planMaxPages, setPlanMaxPages] = useState(8);

  const [notesOpen, setNotesOpen] = useState(false);
  const [userId, setUserId] = useState<string>("anonymous");
  const [savedPrefs, setSavedPrefs] = useState<Record<string, unknown>>({});
  const [healthStatus, setHealthStatus] = useState<"checking" | "waking" | "ready" | "error">("checking");

  // Wake up backend on page load and surface cold-start note if /health takes > 3s
  useEffect(() => {
    let cancelled = false;
    const wakeTimer = setTimeout(() => {
      if (!cancelled) {
        setHealthStatus((prev) => (prev === "checking" ? "waking" : prev));
      }
    }, 3000);

    fetch(`${API_BASE}/health`)
      .then((res) => {
        if (!res.ok) throw new Error("Health check failed");
        if (!cancelled) setHealthStatus("ready");
      })
      .catch(() => {
        if (!cancelled) setHealthStatus("error");
      })
      .finally(() => {
        clearTimeout(wakeTimer);
      });

    return () => {
      cancelled = true;
      clearTimeout(wakeTimer);
    };
  }, []);

  // Initialize persistent random user_id in localStorage
  useEffect(() => {
    let id = "anonymous";
    try {
      const existing = window.localStorage.getItem("tms_user_id");
      if (existing && existing.trim()) {
        id = existing.trim();
      } else {
        id =
          typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
            ? crypto.randomUUID()
            : `user-${Math.random().toString(36).slice(2, 10)}`;
        window.localStorage.setItem("tms_user_id", id);
      }
    } catch {
      id = `user-${Math.random().toString(36).slice(2, 10)}`;
    }
    setUserId(id);
  }, []);

  // Load saved preferences when on the start screen
  useEffect(() => {
    if (!userId || userId === "anonymous" || runState !== null) return;
    let cancelled = false;
    fetch(`${API_BASE}/prefs/${encodeURIComponent(userId)}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!cancelled && data && data.preferences) {
          setSavedPrefs(data.preferences);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [userId, runState]);

  async function clearSavedPrefs() {
    try {
      await fetch(`${API_BASE}/prefs/${encodeURIComponent(userId)}`, { method: "DELETE" });
      setSavedPrefs({});
    } catch {
      // Ignore network errors on clear
    }
  }

  // Sync interrupt form state when entering a waiting state
  useEffect(() => {
    if (runState?.status !== "waiting" || !runState.interrupt) return;
    if (runState.interrupt.type === "clarify") {
      const qs = runState.interrupt.payload.questions || [];
      setClarifyAnswers(qs.map(() => ""));
      setFormError(null);
    } else if (runState.interrupt.type === "plan_approval") {
      const plan = runState.interrupt.payload.plan;
      if (plan) {
        setTitleVariantsText((plan.title_variants || []).join(", "));
        setPlanLocation(plan.location || "");
        setPlanCountryCode(plan.country_code || "us");
        setPlanDatePosted(plan.date_posted || "month");
        setPlanTargetPostings(plan.target_postings || 50);
        setPlanMaxPages(plan.max_pages || 8);
      }
      setFormError(null);
    }
  }, [runState?.status, runState?.interrupt]);

  // Poll GET /runs/{thread_id} every 1.5s while running
  useEffect(() => {
    if (!threadId || (runState && runState.status !== "running")) return;

    let cancelled = false;
    const poll = async () => {
      try {
        const res = await fetch(`${API_BASE}/runs/${threadId}`);
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(mapResponseError(res.status, errData.detail));
        }
        const data: RunState = await res.json();
        if (!cancelled) {
          setRunState(data);
        }
      } catch (err) {
        if (!cancelled) {
          setRunState({
            thread_id: threadId,
            status: "error",
            current_node: null,
            interrupt: null,
            brief: null,
            brief_markdown: null,
            error: mapCaughtError(err, NETWORK_ERR_MSG),
          });
        }
      }
    };

    const timer = setInterval(poll, 1500);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [threadId, runState?.status]);

  async function startRun(e?: FormEvent) {
    if (e) e.preventDefault();
    const trimmed = requestInput.trim();
    if (!trimmed) {
      setFormError("Please enter a hiring request.");
      return;
    }
    setFormError(null);
    setSubmitting(true);
    setNotesOpen(false);
    try {
      const res = await fetch(`${API_BASE}/runs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request: trimmed,
          require_plan_approval: true,
          user_id: userId,
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(mapResponseError(res.status, errData.detail));
      }
      const created: { thread_id: string; status: "running" } = await res.json();
      setThreadId(created.thread_id);
      setRunState({
        thread_id: created.thread_id,
        status: "running",
        current_node: "intake",
        interrupt: null,
        brief: null,
        brief_markdown: null,
        error: null,
      });
    } catch (err) {
      setFormError(mapCaughtError(err, NETWORK_ERR_MSG));
    } finally {
      setSubmitting(false);
    }
  }

  async function submitResume(value: unknown) {
    if (!threadId) return;
    setFormError(null);
    setSubmitting(true);
    try {
      const res = await fetch(`${API_BASE}/runs/${threadId}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ value }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(mapResponseError(res.status, errData.detail));
      }
      setRunState((prev) =>
        prev
          ? {
              ...prev,
              status: "running",
              interrupt: null,
            }
          : prev
      );
    } catch (err) {
      setFormError(mapCaughtError(err, NETWORK_ERR_MSG));
    } finally {
      setSubmitting(false);
    }
  }

  function handleClarifySubmit(e: FormEvent) {
    e.preventDefault();
    submitResume(clarifyAnswers);
  }

  function handleApproveAsIs() {
    submitResume({ approve: true });
  }

  function handleSaveEditsAndSearch(e: FormEvent) {
    e.preventDefault();
    const variants = titleVariantsText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (variants.length === 0) {
      setFormError("Enter at least one job title variant.");
      return;
    }
    if (!planLocation.trim()) {
      setFormError("Location cannot be empty.");
      return;
    }
    const clampedTarget = Math.min(200, Math.max(10, Number(planTargetPostings) || 50));
    submitResume({
      approve: true,
      plan: {
        title_variants: variants.slice(0, 6),
        location: planLocation.trim(),
        country_code: planCountryCode.trim().toLowerCase() || "us",
        date_posted: planDatePosted,
        target_postings: clampedTarget,
        max_pages: planMaxPages,
      },
    });
  }

  function resetToStart() {
    setThreadId(null);
    setRunState(null);
    setFormError(null);
    setNotesOpen(false);
  }

  const activeStepId = normalizeStepId(runState?.current_node || null);
  const activeStepIndex = PIPELINE_STEPS.findIndex((s) => s.id === activeStepId);

  const brief = runState?.brief || null;
  const metrics = runState?.metrics || null;

  const payInsight = brief?.insights.find((i) => i.dimension === "pay");
  const postingsAnalysed = brief?.run_notes.postings_analysed ?? 0;
  const postingsWithPay = metrics?.postings_with_pay ?? payInsight?.posting_count ?? 0;
  const shareDisclosingPay =
    postingsAnalysed > 0
      ? `${Math.round((postingsWithPay / postingsAnalysed) * 100)}% (${postingsWithPay}/${postingsAnalysed})`
      : "0%";

  let medianPayDisplay = "Not disclosed";
  if (metrics?.median_pay != null && metrics.currency) {
    medianPayDisplay = formatMoney(metrics.median_pay, metrics.currency, metrics.period);
  } else if (brief?.recommendations.salary_band && postingsWithPay > 0) {
    const sb = brief.recommendations.salary_band;
    medianPayDisplay = formatMoney((sb.low + sb.high) / 2, sb.currency, sb.period);
  }

  const skillBars =
    metrics?.top_skills && metrics.top_skills.length > 0
      ? metrics.top_skills
      : (brief?.recommendations.top_skills || []).map((name) => ({ name, count: 0 }));
  const maxSkillCount = Math.max(1, ...skillBars.map((s) => s.count));

  return (
    <main className={styles.container}>
      <header className={styles.header}>
        <div>
          <h1 className={styles.title}>Talent Market Scout</h1>
          <p className={styles.subtitle}>
            Evidence-backed demand, pay, and skill briefs from live job postings
          </p>
        </div>
        {runState && (
          <button type="button" className={styles.secondaryButton} onClick={resetToStart}>
            New search
          </button>
        )}
      </header>

      {healthStatus === "waking" && (
        <p className={styles.serverNotice}>
          Waking up the server, this can take up to a minute
        </p>
      )}
      {healthStatus === "error" && (
        <p className={styles.serverError}>
          Can&apos;t reach the server. Check your connection and try again.
        </p>
      )}

      {/* Start State */}
      {!runState && (
        <section className={styles.card}>
          <form className={styles.searchForm} onSubmit={startRun}>
            <input
              type="text"
              className={styles.input}
              placeholder="e.g. Data Analyst, Bangalore"
              value={requestInput}
              onChange={(e) => setRequestInput(e.target.value)}
              maxLength={200}
              aria-label="Hiring request"
            />
            <button type="submit" className={styles.primaryButton} disabled={submitting}>
              {submitting ? "Starting..." : "Run"}
            </button>
          </form>
          {formError && <p className={styles.inlineError}>{formError}</p>}
          {Object.keys(savedPrefs).length > 0 && (
            <div className={styles.prefsLine}>
              <span>
                Saved preferences:{" "}
                {[
                  savedPrefs.seniority ? `${String(savedPrefs.seniority)} level` : null,
                  savedPrefs.remote !== undefined
                    ? savedPrefs.remote
                      ? "remote roles"
                      : "onsite roles"
                    : null,
                  savedPrefs.currency ? `${String(savedPrefs.currency)} currency` : null,
                ]
                  .filter(Boolean)
                  .join(", ")}
              </span>
              <button type="button" className={styles.clearLink} onClick={clearSavedPrefs}>
                Clear
              </button>
            </div>
          )}
          <div className={styles.hints}>
            <span>Try an example:</span>
            {EXAMPLE_REQUESTS.map((example) => (
              <button
                key={example}
                type="button"
                className={styles.hintButton}
                onClick={() => setRequestInput(example)}
              >
                {example}
              </button>
            ))}
          </div>
        </section>
      )}

      {/* Running State */}
      {runState?.status === "running" && (
        <section className={styles.card}>
          <h2 className={styles.sectionTitle}>Scouting market data</h2>
          <ol className={styles.stepList}>
            {PIPELINE_STEPS.map((step, idx) => {
              const isActive = idx === activeStepIndex;
              const isDone = activeStepIndex > idx;
              const cls = [
                styles.stepItem,
                isActive ? styles.stepActive : "",
                isDone ? styles.stepDone : "",
              ]
                .filter(Boolean)
                .join(" ");
              return (
                <li key={step.id} className={cls}>
                  <span className={styles.stepDot} aria-hidden="true" />
                  <span>{step.label}</span>
                </li>
              );
            })}
          </ol>
        </section>
      )}

      {/* Clarify State */}
      {runState?.status === "waiting" && runState.interrupt?.type === "clarify" && (
        <section className={styles.card}>
          <h2 className={styles.sectionTitle}>Clarify your hiring request</h2>
          <form onSubmit={handleClarifySubmit}>
            {(runState.interrupt.payload.questions || []).map((q, idx) => (
              <div key={idx} className={styles.fieldGroup}>
                <label className={styles.label} htmlFor={`clarify-q-${idx}`}>
                  {idx + 1}. {q}
                </label>
                <input
                  id={`clarify-q-${idx}`}
                  type="text"
                  className={styles.input}
                  value={clarifyAnswers[idx] || ""}
                  onChange={(e) => {
                    const next = [...clarifyAnswers];
                    next[idx] = e.target.value;
                    setClarifyAnswers(next);
                  }}
                />
              </div>
            ))}
            {formError && <p className={styles.inlineError}>{formError}</p>}
            <div className={styles.buttonRow}>
              <button type="submit" className={styles.primaryButton} disabled={submitting}>
                {submitting ? "Submitting..." : "Continue"}
              </button>
            </div>
          </form>
        </section>
      )}

      {/* Plan Approval State */}
      {runState?.status === "waiting" && runState.interrupt?.type === "plan_approval" && (
        <section className={styles.card}>
          <h2 className={styles.sectionTitle}>Review search plan</h2>
          <form onSubmit={handleSaveEditsAndSearch}>
            <div className={styles.planGrid}>
              <div className={`${styles.fieldGroup} ${styles.planFull}`}>
                <label className={styles.label} htmlFor="plan-variants">
                  Title variants (comma-separated)
                </label>
                <input
                  id="plan-variants"
                  type="text"
                  className={styles.input}
                  value={titleVariantsText}
                  onChange={(e) => setTitleVariantsText(e.target.value)}
                />
              </div>
              <div className={styles.fieldGroup}>
                <label className={styles.label} htmlFor="plan-location">
                  Location
                </label>
                <input
                  id="plan-location"
                  type="text"
                  className={styles.input}
                  value={planLocation}
                  onChange={(e) => setPlanLocation(e.target.value)}
                />
              </div>
              <div className={styles.fieldGroup}>
                <label className={styles.label} htmlFor="plan-date">
                  Date range
                </label>
                <select
                  id="plan-date"
                  className={styles.select}
                  value={planDatePosted}
                  onChange={(e) =>
                    setPlanDatePosted(e.target.value as SearchPlan["date_posted"])
                  }
                >
                  <option value="month">Past month</option>
                  <option value="week">Past week</option>
                  <option value="3days">Past 3 days</option>
                  <option value="today">Today</option>
                  <option value="all">All dates</option>
                </select>
              </div>
              <div className={styles.fieldGroup}>
                <label className={styles.label} htmlFor="plan-target">
                  Target postings
                </label>
                <input
                  id="plan-target"
                  type="number"
                  min={10}
                  max={200}
                  className={styles.input}
                  value={planTargetPostings}
                  onChange={(e) => setPlanTargetPostings(Number(e.target.value))}
                />
              </div>
            </div>
            {formError && <p className={styles.inlineError}>{formError}</p>}
            <div className={styles.buttonRow}>
              <button
                type="button"
                className={styles.primaryButton}
                onClick={handleApproveAsIs}
                disabled={submitting}
              >
                Approve and search
              </button>
              <button type="submit" className={styles.secondaryButton} disabled={submitting}>
                Save edits and search
              </button>
            </div>
          </form>
        </section>
      )}

      {/* Error State */}
      {runState?.status === "error" && (
        <section className={`${styles.card} ${styles.errorCard}`}>
          <h2 className={styles.sectionTitle}>Run failed</h2>
          <p className={styles.errorText}>{runState.error || "An unexpected error occurred."}</p>
          <button type="button" className={styles.primaryButton} onClick={resetToStart}>
            Try again
          </button>
        </section>
      )}

      {/* Brief State */}
      {runState?.status === "done" && brief && (
        <>
          <section className={styles.card}>
            <div className={styles.outlookHeader}>
              <span
                className={`${styles.badge} ${
                  brief.hiring_outlook.label === "Favourable"
                    ? styles.badgeFavourable
                    : brief.hiring_outlook.label === "Competitive"
                    ? styles.badgeCompetitive
                    : styles.badgeHard
                }`}
              >
                {brief.hiring_outlook.label}
              </span>
              <strong>{brief.recommendations.job_title}</strong>
              {brief.run_notes.location && <span>— {brief.run_notes.location}</span>}
            </div>
            <p className={styles.summaryText}>{brief.hiring_outlook.reason}</p>
          </section>

          <section className={styles.card}>
            <h2 className={styles.sectionTitle}>Summary</h2>
            <p className={styles.summaryText}>{brief.summary}</p>
          </section>

          <section className={styles.statsGrid}>
            <div className={styles.statCard}>
              <div className={styles.statLabel}>Postings analysed</div>
              <div className={styles.statValue}>{postingsAnalysed}</div>
            </div>
            <div className={styles.statCard}>
              <div className={styles.statLabel}>Median pay</div>
              <div className={styles.statValue}>{medianPayDisplay}</div>
            </div>
            <div className={styles.statCard}>
              <div className={styles.statLabel}>Share disclosing pay</div>
              <div className={styles.statValue}>{shareDisclosingPay}</div>
            </div>
          </section>

          <section className={styles.card}>
            <h2 className={styles.sectionTitle}>Key Insights</h2>
            <div className={styles.insightList}>
              {brief.insights.map((ins, idx) => (
                <div key={idx} className={styles.insightItem}>
                  <div className={styles.insightMeta}>
                    <span className={styles.insightDim}>{ins.dimension}</span>
                    <span
                      className={`${styles.badge} ${
                        ins.confidence === "High"
                          ? styles.badgeHigh
                          : ins.confidence === "Medium"
                          ? styles.badgeMedium
                          : styles.badgeLow
                      }`}
                    >
                      {ins.confidence} confidence
                    </span>
                    <span>{ins.posting_count} postings</span>
                  </div>
                  <p className={styles.insightText}>{ins.text}</p>
                </div>
              ))}
            </div>
          </section>

          <section className={styles.card}>
            <h2 className={styles.sectionTitle}>Top Skills</h2>
            {skillBars.length > 0 ? (
              <div className={styles.skillsList}>
                {skillBars.map((skill) => {
                  const widthPct =
                    skill.count > 0 ? Math.max(6, Math.round((skill.count / maxSkillCount) * 100)) : 0;
                  return (
                    <div key={skill.name} className={styles.skillRow}>
                      <span className={styles.skillName}>{skill.name}</span>
                      <div className={styles.skillBarTrack}>
                        <div className={styles.skillBarFill} style={{ width: `${widthPct}%` }} />
                      </div>
                      <span className={styles.skillCount}>
                        {skill.count > 0 ? `${skill.count}` : "-"}
                      </span>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className={styles.summaryText}>No recurring skills extracted.</p>
            )}
          </section>

          <section className={styles.card}>
            <h2 className={styles.sectionTitle}>Recommendations</h2>
            <ul className={styles.recList}>
              <li>
                <strong>Job Title:</strong> {brief.recommendations.job_title}
              </li>
              <li>
                <strong>Suggested Band (middle 50%):</strong>{" "}
                {brief.recommendations.salary_band
                  ? `${brief.recommendations.salary_band.currency} ${brief.recommendations.salary_band.low.toLocaleString()} - ${brief.recommendations.salary_band.high.toLocaleString()} (${brief.recommendations.salary_band.period.toLowerCase()})`
                  : "Not available (no pay data disclosed)"}
              </li>
              <li>
                <strong>Top Skills:</strong>{" "}
                {brief.recommendations.top_skills.length > 0
                  ? brief.recommendations.top_skills.join(", ")
                  : "None extracted"}
              </li>
            </ul>
          </section>

          <section className={styles.card}>
            <button
              type="button"
              className={styles.collapsibleTrigger}
              onClick={() => setNotesOpen((o) => !o)}
              aria-expanded={notesOpen}
            >
              <span>Run Notes</span>
              <span>{notesOpen ? "Hide" : "Show"}</span>
            </button>
            {notesOpen && (
              <div className={styles.notesBody}>
                <div>
                  <strong>Data source:</strong> {brief.run_notes.data_source} |{" "}
                  <strong>Pages used:</strong> {brief.run_notes.pages_used} /{" "}
                  {brief.run_notes.page_budget} | <strong>Fetch attempts:</strong>{" "}
                  {brief.run_notes.fetch_attempts}
                </div>
                {brief.run_notes.questions_asked.length > 0 && (
                  <div>
                    <div className={styles.notesSubheading}>Clarifying Q&amp;A</div>
                    <ul className={styles.notesList}>
                      {brief.run_notes.questions_asked.map((q, idx) => (
                        <li key={idx}>
                          Q: {q} — A: {brief.run_notes.answers[idx] || "(blank)"}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {brief.run_notes.queries_run.length > 0 && (
                  <div>
                    <div className={styles.notesSubheading}>Queries &amp; Plan Notes</div>
                    <ul className={styles.notesList}>
                      {brief.run_notes.queries_run.map((item, idx) => (
                        <li key={idx}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {brief.run_notes.assumptions.length > 0 && (
                  <div>
                    <div className={styles.notesSubheading}>Assumptions</div>
                    <ul className={styles.notesList}>
                      {brief.run_notes.assumptions.map((item, idx) => (
                        <li key={idx}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {brief.run_notes.preferences_used && brief.run_notes.preferences_used.length > 0 && (
                  <div>
                    <div className={styles.notesSubheading}>Preferences Used</div>
                    <ul className={styles.notesList}>
                      {brief.run_notes.preferences_used.map((item, idx) => (
                        <li key={idx}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {brief.run_notes.outlook_score && (
                  <div>
                    <div className={styles.notesSubheading}>Outlook Score Breakdown</div>
                    <div>
                      {Object.entries(brief.run_notes.outlook_score)
                        .map(([k, v]) => `${k}: ${v}`)
                        .join(" | ")}
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>

          <div className={styles.buttonRow}>
            <button
              type="button"
              className={styles.secondaryButton}
              onClick={() =>
                downloadText(
                  "brief.json",
                  JSON.stringify(brief, null, 2),
                  "application/json"
                )
              }
            >
              Download JSON
            </button>
            <button
              type="button"
              className={styles.secondaryButton}
              onClick={() =>
                downloadText(
                  "brief.md",
                  runState.brief_markdown || "",
                  "text/markdown"
                )
              }
            >
              Download Markdown
            </button>
            <button type="button" className={styles.primaryButton} onClick={resetToStart}>
              New search
            </button>
          </div>
        </>
      )}
    </main>
  );
}
