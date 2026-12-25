import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, call, errorFrom } from "../api/client";

afterEach(() => vi.unstubAllGlobals());

describe("errorFrom", () => {
  it("keeps the server's own code and message", () => {
    const e = errorFrom(503, { error: { code: "llm_unavailable", message: "No provider." } });
    expect(e).toBeInstanceOf(ApiError);
    expect([e.status, e.code, e.message]).toEqual([503, "llm_unavailable", "No provider."]);
  });
  it("turns pydantic detail into invalid_request", () => {
    const e = errorFrom(422, { detail: [{ loc: ["body", "question"], msg: "Field required" }] });
    expect(e.code).toBe("invalid_request");
    expect(e.message).toContain("question: Field required");
  });
  it("reports an unreachable service when there is no JSON body", () => {
    expect(errorFrom(502, null).code).toBe("service_unreachable");
  });
});

describe("call", () => {
  it("fills path parameters and prefixes /api", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await call("GET", "/agent/assessments/{assessment_id}", undefined, { assessment_id: "a b" });
    expect(fetchMock).toHaveBeenCalledWith("/api/agent/assessments/a%20b", { method: "GET" });
  });
  it("throws ApiError on an error response and never returns data", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { code: "assessment_expired", message: "Gone." } }), { status: 410 })));
    await expect(call("GET", "/agent/assessments")).rejects.toMatchObject({ status: 410, code: "assessment_expired" });
  });
  it("maps a network failure to service_unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("network"); }));
    await expect(call("GET", "/financial/status")).rejects.toMatchObject({ code: "service_unreachable" });
  });
});
