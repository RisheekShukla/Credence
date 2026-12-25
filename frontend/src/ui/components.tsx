import { Component, useEffect, type ErrorInfo, type ReactNode } from "react";
import { humanize, toneOf, type Tone } from "./format";
import { ApiError } from "../api/client";

type IconName = "check" | "x" | "alert" | "chevron" | "arrow" | "doc" | "bank" | "spark" | "search" | "user" | "shield" | "layers" | "link"
  | "clock" | "cpu" | "db" | "flow" | "eye" | "lock" | "scale" | "close" | "refresh" | "external";

const PATHS: Record<IconName, ReactNode> = {
  check: <path d="M5 12.5l4.2 4.2L19 7" />,
  x: <path d="M7 7l10 10M17 7L7 17" />,
  alert: <><path d="M12 8v5" /><path d="M12 16.5v.5" /><path d="M10.3 3.9L2.6 17.5A2 2 0 004.3 20.5h15.4a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z" /></>,
  chevron: <path d="M9 6l6 6-6 6" />,
  arrow: <path d="M5 12h14M13 6l6 6-6 6" />,
  doc: <><path d="M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8z" /><path d="M14 3v5h5M9 13h6M9 17h4" /></>,
  bank: <><path d="M3 10l9-6 9 6" /><path d="M5 10v8M9.5 10v8M14.5 10v8M19 10v8M3 20h18" /></>,
  spark: <path d="M12 3l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.4z" />,
  search: <><circle cx="11" cy="11" r="6.5" /><path d="M20 20l-4.2-4.2" /></>,
  user: <><circle cx="12" cy="8" r="4" /><path d="M4 20c1.5-3.8 4.5-5.5 8-5.5s6.5 1.7 8 5.5" /></>,
  shield: <><path d="M12 3l8 3v6c0 4.5-3.4 8.2-8 9-4.6-.8-8-4.5-8-9V6z" /><path d="M8.5 12l2.5 2.5 4.5-5" /></>,
  layers: <><path d="M12 3l9 5-9 5-9-5z" /><path d="M3 13l9 5 9-5" /></>,
  link: <><path d="M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1" /><path d="M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1" /></>,
  clock: <><circle cx="12" cy="12" r="8.5" /><path d="M12 7.5V12l3 2" /></>,
  cpu: <><rect x="6" y="6" width="12" height="12" rx="2" /><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" /></>,
  db: <><ellipse cx="12" cy="6" rx="7" ry="3" /><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3" /></>,
  flow: <><circle cx="6" cy="6" r="2.5" /><circle cx="18" cy="18" r="2.5" /><path d="M8.5 6H14a4 4 0 014 4v5.5" /></>,
  eye: <><path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z" /><circle cx="12" cy="12" r="2.8" /></>,
  lock: <><rect x="5" y="10.5" width="14" height="10" rx="2" /><path d="M8 10.5V7.5a4 4 0 018 0v3" /></>,
  scale: <><path d="M12 4v16M7 20h10M5 8h14" /><path d="M5 8l-3 6a3 3 0 006 0zM19 8l-3 6a3 3 0 006 0z" /></>,
  close: <path d="M6 6l12 12M18 6L6 18" />,
  refresh: <><path d="M20 11a8 8 0 10-2.3 5.7" /><path d="M20 5v6h-6" /></>,
  external: <><path d="M14 4h6v6M20 4l-9 9" /><path d="M18 14v5a1 1 0 01-1 1H5a1 1 0 01-1-1V7a1 1 0 011-1h5" /></>,
};

export function Icon({ name, size = 18, stroke = 1.8, className }: { name: IconName; size?: number; stroke?: number; className?: string }) {
  return (
    <svg className={className} width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={stroke}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{PATHS[name]}</svg>
  );
}

export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="#0e1b36" />
      <path d="M21.5 11.2a7 7 0 1 0 0 9.6" fill="none" stroke="#ffffff" strokeWidth="3" strokeLinecap="round" />
      <circle cx="22" cy="16" r="2" fill="#3fc1b0" />
    </svg>
  );
}

/** A status code shown as a badge; `label` defaults to the humanized code. */
export function Status({ value, label, tone, dot }: { value: string | null | undefined; label?: ReactNode; tone?: Tone; dot?: boolean }) {
  const t = tone || toneOf(value);
  return <span className={`badge ${t}`}>{dot && <i className="dot" />}{label ?? humanize(value)}</span>;
}

export function Badge({ tone = "neutral", children, title }: { tone?: Tone | "outline"; children: ReactNode; title?: string }) {
  return <span className={`badge ${tone}`} title={title}>{children}</span>;
}

export function Spinner() {
  return <span className="spinner" role="status" aria-label="Working" />;
}

export function Disclosure({ title, hint, technical, defaultOpen, children }: { title: ReactNode; hint?: ReactNode; technical?: boolean; defaultOpen?: boolean; children: ReactNode }) {
  return (
    <details className={`disclosure${technical ? " technical" : ""}`} open={defaultOpen}>
      <summary><Icon name="chevron" className="chev" />{title}{hint && <span className="hint">{hint}</span>}</summary>
      <div className="disclosure-body">{children}</div>
    </details>
  );
}

/** Raw API response, always inside a technical disclosure. */
export function RawJson({ data, title = "Raw response" }: { data: unknown; title?: string }) {
  return (
    <Disclosure title={title} technical hint="JSON, as returned by the API">
      <pre className="json">{JSON.stringify(data, null, 2)}</pre>
    </Disclosure>
  );
}

export function ErrorNotice({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const e = error instanceof ApiError ? error : null;
  const message = e ? e.message : error instanceof Error ? error.message : String(error);
  return (
    <div className="callout bad fade-in" role="alert">
      <Icon name="alert" size={18} />
      <div style={{ flex: 1 }}>
        <strong>{e ? humanize(e.code) : "Request failed"}</strong>
        <div>{message}</div>
        {e && <div className="xsmall mono" style={{ opacity: .7, marginTop: 4 }}>HTTP {e.status} · {e.code}</div>}
      </div>
      {onRetry && <button className="btn sm" onClick={onRetry}>Try again</button>}
    </div>
  );
}

export function Field({ label, children, total, source }: { label: string; children: ReactNode; total?: boolean; source?: string | null }) {
  return (
    <div className={`field${total ? " total" : ""}`}>
      <div className="label"><span>{label}</span>{source && <code title="The line of the document this value was read from">{source}</code>}</div>
      <div className="value">{children}</div>
    </div>
  );
}

export function CheckItem({ ok, warn, title, detail, right }: { ok: boolean | null; warn?: boolean; title: ReactNode; detail?: ReactNode; right?: ReactNode }) {
  const tone = ok === null || warn ? "warn" : ok ? "good" : "bad";
  return (
    <li>
      <span className={`icon ${tone}`}><Icon name={tone === "good" ? "check" : tone === "bad" ? "x" : "alert"} size={12} stroke={2.6} /></span>
      <div className="grow"><div>{title}</div>{detail && <div className="detail">{detail}</div>}</div>
      {right}
    </li>
  );
}

export function useEscape(handler: () => void) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") handler(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [handler]);
}

/** Keeps a rendering failure inside one view: the rest of the page stays usable and the error is shown, not hidden. */
export class ErrorBoundary extends Component<{ children: ReactNode; inline?: boolean; label?: string }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  componentDidCatch(error: Error, info: ErrorInfo) { console.error("View failed to render", error, info.componentStack); }
  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div className={`crash${this.props.inline ? " inline" : ""}`} role="alert">
        <h2>{this.props.label || "This view"} could not be displayed</h2>
        <p>The data was received, but showing it failed. Nothing was changed on the server.</p>
        <pre>{error.message}</pre>
        <div className="row" style={{ justifyContent: this.props.inline ? "flex-start" : "center" }}>
          <button className="btn" onClick={() => this.setState({ error: null })}>Try again</button>
          <button className="btn ghost" onClick={() => window.location.reload()}>Reload the page</button>
        </div>
      </div>
    );
  }
}
