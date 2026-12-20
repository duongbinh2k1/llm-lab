import "@testing-library/jest-dom/vitest";
import "@/shared/ui/tokens.css";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// jsdom does not lay out, so it has no scrolling API.
Element.prototype.scrollIntoView = vi.fn();

afterEach(() => {
  cleanup();
});
