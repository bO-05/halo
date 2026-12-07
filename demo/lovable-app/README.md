# DocGuard-Gemma Interactive Audit Explorer (Lovable App)

Standalone React + TypeScript + Tailwind + Recharts web app for inspecting **DocGuard-Gemma** 4-way causal ablations, live Halo Async Environmental GRPO curves, frontier reference comparisons (Nebius `gpt-oss-120b`, Mistral Large, OpenRouter Claude Sonnet 4.6), and real episode-level reward-hacking / security trajectory diffs.

## Quick Run
```bash
# Refresh data from verified evaluation artifacts:
python3 scripts/docguard/export_demo_data.py

# Launch locally or import folder directly into Lovable:
cd demo/lovable-app
npm install
npm run dev
```
