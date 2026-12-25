import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import { ApiError } from "../api/client";
import { ErrorNotice } from "../ui/components";
import { OriginBadge, StatementCard } from "../demo/Documents";
import type { DemoCase } from "../data";

afterEach(cleanup);

const meta = { variant: "native", source: "benchmarks/salary_slips/slips-2026-12-15/results.json", label: "slips-2026-12-15", commit: "e6bd289", recorded_at: "2026-12-15T01:51:00Z", model: "gemini-3.5-flash-lite", url: "/cases/recorded/s10.json" };
const demoCase: DemoCase = { id: "c01", title: "t", slip: { id: "s10", files: { native: "s10_native.pdf" }, recorded: meta }, statement: { id: "v01", files: { native: "v01_native.pdf" } }, days_before: null, days_after: null, expected_outcome: "matched" } as DemoCase;

describe("rendering", () => {
  it("labels a recorded response as recorded, with its source and commit", () => {
    render(<OriginBadge origin={{ kind: "recorded", meta }} />);
    const badge = screen.getByText(/Recorded run/);
    expect(badge.closest("[title]")?.getAttribute("title")).toContain("commit e6bd289");
  });
  it("shows the server's error code and message", () => {
    render(<ErrorNotice error={new ApiError(503, "ocr_unavailable", "OCR is not configured.")} />);
    expect(screen.getByRole("alert").textContent).toContain("OCR is not configured.");
    expect(screen.getByRole("alert").textContent).toContain("HTTP 503 · ocr_unavailable");
  });
  it("shows an error instead of statement data when extraction fails", () => {
    render(<StatementCard c={demoCase} statement={{ state: "error", error: new ApiError(500, "internal_error", "Failed.") }} onLoad={() => {}} onUpload={() => {}} />);
    expect(screen.getByRole("alert")).toBeTruthy();
    expect(screen.queryByText("Account holder")).toBeNull();
  });
});
