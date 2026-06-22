// Server-only helper: forwards requests to the FastAPI backend with the API key
// injected from server env, so the key is never exposed to the browser.

const API_BASE_URL =
  process.env.API_BASE_URL || process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";
const API_KEY = process.env.DEMO_API_KEY || process.env.NEXT_PUBLIC_DEMO_API_KEY || "dev-key-change-me";

export async function backendFetch(path: string, init?: RequestInit) {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": API_KEY,
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  return res;
}

export { API_BASE_URL };
