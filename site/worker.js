/**
 * Cloudflare Worker for eidos.stonezhang.com
 * Serves the static Eidos product showcase from ASSETS and handles
 * real access-request applications via POST /api/apply stored in KV.
 */

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
const ALLOWED_DOMAINS = new Set([
  "genomics",
  "physics",
  "social-science",
  "ml-systems",
  "chemistry-materials",
  "other",
]);

function jsonResponse(payload, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      ...extraHeaders,
    },
  });
}

async function sha256Hex(input) {
  const bytes = new TextEncoder().encode(input);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function cleanText(value, maxLen) {
  if (typeof value !== "string") return "";
  return value.replace(/\s+/g, " ").trim().slice(0, maxLen);
}

async function handleApply(request, env) {
  if (request.method === "OPTIONS") {
    return new Response(null, {
      status: 204,
      headers: {
        "access-control-allow-origin": "https://eidos.stonezhang.com",
        "access-control-allow-methods": "POST, OPTIONS",
        "access-control-allow-headers": "content-type",
      },
    });
  }

  if (request.method !== "POST") {
    return jsonResponse({ ok: false, error: "Method not allowed" }, 405, {
      allow: "POST, OPTIONS",
    });
  }

  let body;
  try {
    const raw = await request.text();
    if (raw.length > 12_000) {
      return jsonResponse({ ok: false, error: "Payload too large" }, 413);
    }
    body = JSON.parse(raw);
  } catch {
    return jsonResponse({ ok: false, error: "Invalid JSON body" }, 400);
  }

  // Honeypot anti-spam field: silently acknowledge without persisting spam.
  if (typeof body.website === "string" && body.website.trim().length > 0) {
    return jsonResponse({
      ok: true,
      reference_id: "EID-000000",
      message: "Request received.",
    });
  }

  const name = cleanText(body.name, 120);
  const email = cleanText(body.email, 160).toLowerCase();
  const affiliation = cleanText(body.affiliation, 160);
  const role = cleanText(body.role, 100);
  const domainRaw = cleanText(body.domain, 40).toLowerCase();
  const domain = ALLOWED_DOMAINS.has(domainRaw) ? domainRaw : "other";
  const useCase = typeof body.use_case === "string" ? body.use_case.trim().slice(0, 2000) : "";

  if (name.length < 2) {
    return jsonResponse({ ok: false, error: "Please enter your full name." }, 400);
  }
  if (!EMAIL_RE.test(email)) {
    return jsonResponse({ ok: false, error: "Please enter a valid work or academic email." }, 400);
  }
  if (affiliation.length < 2) {
    return jsonResponse({ ok: false, error: "Please enter your lab, university, or organization." }, 400);
  }
  if (useCase.length < 15) {
    return jsonResponse(
      { ok: false, error: "Please describe the research problem or dataset you want to explore (at least 15 characters)." },
      400,
    );
  }

  // Per-IP sliding window rate limit (max 5 requests per hour)
  const ip = request.headers.get("cf-connecting-ip") || "unknown";
  const ipHash = (await sha256Hex(`ip:${ip}`)).slice(0, 20);
  const rateKey = `rate:${ipHash}`;
  if (env.EIDOS_APPLICATIONS) {
    const current = Number((await env.EIDOS_APPLICATIONS.get(rateKey)) || "0");
    if (current >= 5) {
      return jsonResponse(
        { ok: false, error: "Too many access requests from this network. Please try again in an hour." },
        429,
        { "retry-after": "3600" },
      );
    }
    await env.EIDOS_APPLICATIONS.put(rateKey, String(current + 1), {
      expirationTtl: 3600,
    });
  }

  const submittedAt = new Date().toISOString();
  const hashHex = await sha256Hex(`${email}|${submittedAt}|${crypto.randomUUID()}`);
  const referenceId = `EID-${hashHex.slice(0, 6).toUpperCase()}`;
  const key = `app:${submittedAt}:${referenceId}`;

  const record = {
    reference_id: referenceId,
    submitted_at: submittedAt,
    name,
    email,
    affiliation,
    role,
    domain,
    use_case: useCase,
    country: request.cf?.country || null,
    user_agent: (request.headers.get("user-agent") || "").slice(0, 180),
  };

  if (!env.EIDOS_APPLICATIONS) {
    return jsonResponse({ ok: false, error: "Application store not configured." }, 503);
  }

  await env.EIDOS_APPLICATIONS.put(key, JSON.stringify(record));

  return jsonResponse({
    ok: true,
    reference_id: referenceId,
    submitted_at: submittedAt,
    message: "Your access request has been recorded. We review research applications weekly.",
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/api/apply") {
      return handleApply(request, env);
    }
    if (url.pathname === "/api/health") {
      return jsonResponse({
        ok: true,
        service: "eidos-product-site",
        kv_bound: Boolean(env.EIDOS_APPLICATIONS),
      });
    }
    return env.ASSETS.fetch(request);
  },
};
