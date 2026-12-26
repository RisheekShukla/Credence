// The static showcase build (vite --mode showcase): no backend, recorded responses only.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, renderHook, screen, waitFor } from "@testing-library/react";

vi.mock("../mode", () => ({ SHOWCASE: true, REPO_URL: "https://example.test/repo", AUTHOR: "Author" }));

import type { Assessment, BankStatement } from "../api/types";
import { CASES } from "../data";
import { AssessmentStage, ReviewStage } from "../demo/Assessment";
import { SlipCard, StatementCard } from "../demo/Documents";
import { emptySession, useSessions } from "../demo/session";

const c = CASES[1];
const fetchMock = vi.fn();
beforeEach(() => { fetchMock.mockReset(); vi.stubGlobal("fetch", fetchMock); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

const json = (data: unknown) => ({ ok: true, status: 200, json: async () => data });
const statement = { status: "extracted", transactions: [], coverage: null } as unknown as BankStatement;

describe("showcase build", () => {
  it("every case carries a recorded statement, match and assessment with provenance", () => {
    for (const x of CASES) {
      for (const meta of [x.slip.recorded, x.statement.recorded, x.match_recorded, x.assessment_recorded]) {
        expect(meta, x.id).toBeTruthy();
        expect(meta!.source).toMatch(/^benchmarks\//);
        expect(meta!.commit).toMatch(/^[0-9a-f]{7}$/);
      }
      expect(x.assessment_recorded!.turns).toBeGreaterThan(0);
    }
  });

  it("offers no live extraction, re-parse or upload on the documents step", () => {
    render(<><SlipCard c={c} slip={{ state: "idle" }} service={null} onLoad={() => {}} onUpload={() => {}} />
      <StatementCard c={c} statement={{ state: "ready", data: statement, origin: { kind: "recorded", meta: c.statement.recorded! }, tookMs: 1, at: 1 }} onLoad={() => {}} onUpload={() => {}} /></>);
    expect((screen.getByText("Process live").closest("button") as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText("Available when you run the project locally.")).toBeTruthy();
    expect(screen.queryByText(/Parse again/)).toBeNull();
    expect(screen.queryByText(/Upload a synthetic/)).toBeNull();
    expect(screen.getAllByText(/Recorded run/).some((e) => e.closest(".badge"))).toBe(true);
    expect(screen.getByText(c.statement.recorded!.source)).toBeTruthy();
  });

  it("loads the recorded statement and match from static files and never calls the API", async () => {
    fetchMock.mockImplementation(async (url: string) => json(url.includes("/matches/") ? { outcome: "provisional_match" } : url.includes("/statements/") ? statement : { body: { status: "extracted" } }));
    const { result } = renderHook(() => useSessions());
    await act(async () => {
      await result.current.loadSlip(c.id, { kind: "recorded", meta: c.slip.recorded! });
      await result.current.loadStatement(c.id, { kind: "recorded", meta: c.statement.recorded! });
    });
    await act(async () => { await result.current.runMatch(c.id, c); });
    const match = result.current.get(c.id).match;
    expect(match.state).toBe("ready");
    expect(match.state === "ready" && match.origin?.kind).toBe("recorded");
    const urls = fetchMock.mock.calls.map((call) => String(call[0]));
    expect(urls).toEqual([c.slip.recorded!.url, c.statement.recorded!.url, c.match_recorded!.url]);
    expect(urls.some((u) => u.startsWith("/api"))).toBe(false);
  });

  it("refuses a match for documents that were not recorded, instead of substituting one", async () => {
    fetchMock.mockImplementation(async () => json({ body: { status: "extracted" } }));
    const { result } = renderHook(() => useSessions());
    await act(async () => { await result.current.loadSlip(c.id, { kind: "recorded", meta: c.slip.recorded! }); });
    act(() => { result.current.patch(c.id, { statement: { state: "ready", data: statement, origin: { kind: "upload", file: "x.pdf" }, tookMs: 1, at: 2 } }); });
    fetchMock.mockClear();
    await act(async () => { await result.current.runMatch(c.id, c); });
    expect(result.current.get(c.id).match.state).toBe("error");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows the recorded assessment without any run button, and says so when none exists", () => {
    const recordedId = c.assessment_recorded!.summary.assessment_id;
    const props = { input: null, fixture: true, service: null, assessment: null, assessmentError: null, onStarted: () => {}, onQuestion: () => {}, quick: { state: "idle" as const }, onQuick: () => {}, onReview: () => {} };
    const { unmount } = render(<AssessmentStage {...props} session={{ ...emptySession(), assessmentId: recordedId }} />);
    expect(screen.getByText("Shown from a recorded run")).toBeTruthy();
    expect(screen.getByText(/Recorded run/)).toBeTruthy();
    expect(screen.queryByText(/Run assessment/)).toBeNull();
    expect(screen.queryByText(/Quick run/)).toBeNull();
    unmount();
    render(<AssessmentStage {...props} session={{ ...emptySession(), assessmentId: null }} />);
    expect(screen.getByText("No recorded assessment for this case")).toBeTruthy();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("offers no reviewer action on a recorded report that awaits review", async () => {
    const summary = c.assessment_recorded!.summary;
    const a = { ...summary, status: "awaiting_review", max_revisions: 2, report: null, reviews: [], note: null } as Assessment;
    render(<ReviewStage currentId={a.assessment_id} assessment={a} error={null} refresh={() => {}} onOpen={() => {}} setData={() => {}} />);
    expect(screen.getByText("Waiting for a reviewer")).toBeTruthy();
    expect(screen.queryByText(/Release report/)).toBeNull();
    expect(screen.queryByText(/Request revision/)).toBeNull();
    await waitFor(() => expect(screen.getByText(/recorded, one per case/)).toBeTruthy());
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
