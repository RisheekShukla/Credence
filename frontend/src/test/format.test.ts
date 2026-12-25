import { describe, expect, it } from "vitest";
import { amount, date, humanize, money } from "../ui/format";

describe("format", () => {
  it("groups INR amounts the Indian way without touching the decimals", () => {
    expect(amount("111550.00", "INR")).toBe("1,11,550.00");
    expect(money("35930.00", "INR")).toBe("₹35,930.00");
    expect(money("-1000.50", "INR")).toBe("-₹1,000.50");
  });
  it("keeps precision beyond floating point", () => {
    expect(amount("12345678901234567890.01", "USD")).toBe("12,345,678,901,234,567,890.01");
  });
  it("returns unparseable input unchanged and marks missing values", () => {
    expect(amount("1O,250.00", "INR")).toBe("1O,250.00");
    expect(amount(null)).toBe("—");
  });
  it("formats ISO dates and months", () => {
    expect(date("2026-03-02")).toBe("2 Mar 2026");
    expect(date("2026-02")).toBe("Feb 2026");
  });
  it("humanizes codes", () => {
    expect(humanize("provisional_match")).toMatch(/^Provisional match$/i);
  });
});
