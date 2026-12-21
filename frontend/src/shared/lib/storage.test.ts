import { readStored, removeStored, writeStored } from "./storage";

const isNumber = (value: unknown): value is number => typeof value === "number";

beforeEach(() => {
  localStorage.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("storage", () => {
  it("round-trips a value", () => {
    writeStored("k", 42);
    expect(readStored("k", isNumber)).toBe(42);
    removeStored("k");
    expect(readStored("k", isNumber)).toBeNull();
  });

  it("treats corrupt or invalid data as nothing stored", () => {
    localStorage.setItem("bad", "{not json");
    localStorage.setItem("wrong", JSON.stringify("text"));
    expect(readStored("bad", isNumber)).toBeNull();
    expect(readStored("wrong", isNumber)).toBeNull();
  });

  it("keeps working when storage refuses writes", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("full", "QuotaExceededError");
    });
    expect(() => {
      writeStored("k", 1);
    }).not.toThrow();
  });
});
