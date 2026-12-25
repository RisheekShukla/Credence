// HTTP to the existing FastAPI service through the dev-server proxy (/api -> 127.0.0.1:8016).
// Every failure surfaces as an ApiError with the server's own error code and message; there is no
// fallback data and no retry, so the UI shows exactly what the service answered.

export const API_PREFIX = "/api";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export function errorFrom(status: number, data: unknown): ApiError {
  const body = data as { error?: { code?: string; message?: string }; detail?: unknown } | null;
  if (body && body.error && body.error.code) return new ApiError(status, body.error.code, body.error.message || body.error.code);
  if (body && Array.isArray(body.detail)) {
    const msg = body.detail
      .map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc || []).slice(1).join(".") || "request"}: ${d.msg}`)
      .join("; ");
    return new ApiError(status, "invalid_request", msg);
  }
  // No JSON body at all: the proxy could not reach the service (the API itself always answers JSON).
  if (data === null || data === undefined) return new ApiError(status, "service_unreachable", "The Credence service did not answer. Is it running on port 8016?");
  return new ApiError(status, `http_${status}`, `The service answered HTTP ${status}.`);
}

/** `path` is the API's own path template (checked against OpenAPI by tests/test_frontend_contract.py). */
export async function call<T>(method: "GET" | "POST", path: string, body?: unknown, params: Record<string, string> = {}): Promise<T> {
  const url = API_PREFIX + path.replace(/\{(\w+)\}/g, (_, k: string) => {
    if (!(k in params)) throw new Error(`missing path parameter ${k}`);
    return encodeURIComponent(params[k]);
  });
  const init: RequestInit = { method };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw errorFrom(0, null);
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw errorFrom(response.status, data);
  return data as T;
}
