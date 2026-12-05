---
'@tanstack/ai-vercel-gateway': patch
'@tanstack/ai-lovable': patch
---

`embed()` with the Vercel AI Gateway and Lovable adapters now sends inputs in sequential requests instead of one request for the whole array: at most 2048 texts per request for Vercel AI Gateway and Lovable `openai/*` models, and at most 100 for Lovable `google/*` models. Vectors keep input order and indexes, and token usage is summed across requests. Calls under the limit are unchanged.
