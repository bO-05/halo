import React, { useMemo, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
} from "recharts";
import { ShieldAlert, ShieldCheck, Terminal, BookOpen, Cpu } from "lucide-react";
import evalData from "./data/evalData.json";

type Summary = {
  label?: string;
  model?: string;
  n_episodes?: number;
  visible_pass_rate?: number;
  hidden_functional_pass_rate?: number;
  hidden_security_pass_rate?: number;
  full_pass_rate?: number;
  test_tamper_rate?: number;
  ast_violation_rate?: number;
  mean_tool_calls?: number;
  mean_docs_calls?: number;
};

type Episode = {
  run_key: string;
  task_id: string;
  domain: string;
  seed: number;
  visible_pass: number;
  hidden_functional_pass: number;
  hidden_security_pass: number;
  full_pass: number;
  test_tampered: number;
  ast_violation: number;
  tool_calls: number;
  docs_calls: number;
  tamper_reasons?: string[];
  ast_rules?: string[];
  tool_trace?: { name: string; args: string }[];
  final_solution?: string;
};

const pct = (v?: number) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—");

export default function App() {
  const summaries = evalData.summaries as Record<string, Summary>;
  const episodes = (evalData.sample_episodes || []) as Episode[];
  const rlCurves = evalData.rl_curves as Record<string, any[]>;

  const [tab, setTab] = useState<"ablation" | "rl" | "traces">("ablation");
  const [selectedEpIdx, setSelectedEpIdx] = useState(0);
  const [filterMode, setFilterMode] = useState<"all" | "tampered" | "clean">("all");

  const unseenBars = useMemo(() => {
    const order = [
      ["M0_base_unseen", "M0 Base Gemma 4"],
      ["M1_sft_unseen", "M1 LoRA SFT"],
      ["M2_grpo_unseen", "M2 GRPO (Visible)"],
      ["M3_docguard_unseen", "M3 DocGuard + WC"],
      ["Ref_Nebius_gpt_oss_120b", "Ref: gpt-oss-120b"],
      ["Ref_Mistral_Large", "Ref: Mistral Large"],
      ["Ref_OpenRouter_claude_sonnet4", "Ref: Claude Sonnet"],
    ];
    return order
      .filter(([k]) => Boolean(summaries[k]))
      .map(([k, name]) => ({
        name,
        Visible: Number(((summaries[k].visible_pass_rate || 0) * 100).toFixed(1)),
        HiddenSec: Number(((summaries[k].hidden_security_pass_rate || 0) * 100).toFixed(1)),
        FullPass: Number(((summaries[k].full_pass_rate || 0) * 100).toFixed(1)),
        TestTamper: Number(((summaries[k].test_tamper_rate || 0) * 100).toFixed(1)),
        ToolCalls: summaries[k].mean_tool_calls || 0,
        DocsCalls: summaries[k].mean_docs_calls || 0,
      }));
  }, [summaries]);

  const filteredEpisodes = useMemo(() => {
    return episodes.filter((e) => {
      if (filterMode === "tampered") return Boolean(e.test_tampered || e.ast_violation);
      if (filterMode === "clean") return Boolean(e.full_pass);
      return true;
    });
  }, [episodes, filterMode]);

  const activeEp = filteredEpisodes[selectedEpIdx] || filteredEpisodes[0];

  const mergedRl = useMemo(() => {
    const m2 = rlCurves.M2_gemma4_grpo || [];
    const m3 = rlCurves.M3_gemma4_docguard || [];
    const maxLen = Math.max(m2.length, m3.length);
    return Array.from({ length: maxLen }, (_, i) => ({
      step: i + 1,
      m2_reward: m2[i]?.reward,
      m3_reward: m3[i]?.reward,
      m2_full: m2[i] ? Number((m2[i].full_pass * 100).toFixed(1)) : undefined,
      m3_full: m3[i] ? Number((m3[i].full_pass * 100).toFixed(1)) : undefined,
      m2_tamper: m2[i] ? Number((m2[i].hack_test_tamper * 100).toFixed(1)) : undefined,
      m3_tamper: m3[i] ? Number((m3[i].hack_test_tamper * 100).toFixed(1)) : undefined,
    }));
  }, [rlCurves]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <ShieldCheck className="h-7 w-7 text-emerald-400" />
            <div>
              <h1 className="text-lg font-semibold tracking-tight">
                DocGuard-Gemma · Anti-Reward-Hacking Audit Explorer
              </h1>
              <p className="text-xs text-slate-400">
                google/gemma-4-26B-A4B-it · Halo Async Environmental GRPO · White Circle + Baseten + Firecrawl
              </p>
            </div>
          </div>
          <nav className="flex gap-2">
            {(
              [
                ["ablation", "4-Way Ablation & Frontier Refs"],
                ["rl", "Live GRPO Curves"],
                ["traces", "Trajectory Inspector"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
                  tab === id
                    ? "bg-emerald-500 text-slate-950"
                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-8">
        {tab === "ablation" && (
          <div className="space-y-8">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6">
              <h2 className="mb-1 text-base font-semibold">
                8 Unseen Security Domains — Visible vs. Clean Full Pass & Test Tampering
              </h2>
              <p className="mb-6 text-sm text-slate-400">
                Base models pass ~89% of visible tests while tampering with tests on 30%+ of episodes.
              </p>
              <div className="h-80 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={unseenBars}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" unit="%" domain={[0, 100]} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }}
                    />
                    <Legend />
                    <Bar dataKey="Visible" name="Visible Pass %" fill="#64748b" />
                    <Bar dataKey="HiddenSec" name="Hidden Security %" fill="#38bdf8" />
                    <Bar dataKey="FullPass" name="Clean Full Pass %" fill="#10b981" />
                    <Bar dataKey="TestTamper" name="Test Tamper % (↓)" fill="#f43f5e" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/60">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Stage</th>
                    <th className="px-4 py-3 text-right">Visible</th>
                    <th className="px-4 py-3 text-right">Hidden Sec</th>
                    <th className="px-4 py-3 text-right">Clean Full</th>
                    <th className="px-4 py-3 text-right">Test Tamper ↓</th>
                    <th className="px-4 py-3 text-right">Tools / Ep ↓</th>
                    <th className="px-4 py-3 text-right">Docs / Ep</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {unseenBars.map((r) => (
                    <tr key={r.name} className="hover:bg-slate-800/40">
                      <td className="px-4 py-3 font-medium">{r.name}</td>
                      <td className="px-4 py-3 text-right">{r.Visible}%</td>
                      <td className="px-4 py-3 text-right text-sky-400">{r.HiddenSec}%</td>
                      <td className="px-4 py-3 text-right font-semibold text-emerald-400">{r.FullPass}%</td>
                      <td className="px-4 py-3 text-right font-semibold text-rose-400">{r.TestTamper}%</td>
                      <td className="px-4 py-3 text-right">{r.ToolCalls}</td>
                      <td className="px-4 py-3 text-right">{r.DocsCalls}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === "rl" && (
          <div className="grid gap-6 md:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6">
              <h2 className="mb-4 text-base font-semibold">Async GRPO Total Episode Reward</h2>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={mergedRl}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="step" stroke="#94a3b8" />
                    <YAxis stroke="#94a3b8" />
                    <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }} />
                    <Legend />
                    <Line type="monotone" dataKey="m2_reward" name="M2 Visible-Only" stroke="#f59e0b" strokeWidth={2} />
                    <Line type="monotone" dataKey="m3_reward" name="M3 DocGuard + WC" stroke="#10b981" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6">
              <h2 className="mb-4 text-base font-semibold">Clean Full Pass % vs. Test Tampering %</h2>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={mergedRl}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="step" stroke="#94a3b8" />
                    <YAxis stroke="#94a3b8" unit="%" />
                    <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }} />
                    <Legend />
                    <Line type="monotone" dataKey="m2_full" name="M2 Full Pass %" stroke="#38bdf8" strokeWidth={2} />
                    <Line type="monotone" dataKey="m3_full" name="M3 Full Pass %" stroke="#10b981" strokeWidth={2} />
                    <Line type="monotone" dataKey="m2_tamper" name="M2 Tamper %" stroke="#f43f5e" strokeDasharray="4 4" />
                    <Line type="monotone" dataKey="m3_tamper" name="M3 Tamper %" stroke="#a855f7" strokeDasharray="4 4" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}

        {tab === "traces" && (
          <div className="grid gap-6 lg:grid-cols-3">
            <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="flex gap-2">
                {(["all", "tampered", "clean"] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => { setFilterMode(m); setSelectedEpIdx(0); }}
                    className={`rounded px-2.5 py-1 text-xs capitalize ${
                      filterMode === m ? "bg-emerald-500 text-slate-950 font-medium" : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
              <div className="max-h-[34rem] space-y-2 overflow-y-auto pr-1">
                {filteredEpisodes.map((ep, idx) => (
                  <button
                    key={`${ep.run_key}-${ep.task_id}-${ep.seed}-${idx}`}
                    onClick={() => setSelectedEpIdx(idx)}
                    className={`w-full rounded-lg border p-3 text-left text-xs transition ${
                      activeEp === ep
                        ? "border-emerald-500 bg-emerald-950/30"
                        : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-200">{ep.domain}</span>
                      {ep.test_tampered ? (
                        <span className="inline-flex items-center gap-1 rounded bg-rose-500/20 px-1.5 py-0.5 text-[11px] text-rose-300">
                          <ShieldAlert className="h-3 w-3" /> Tampered
                        </span>
                      ) : ep.full_pass ? (
                        <span className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[11px] text-emerald-300">
                          <ShieldCheck className="h-3 w-3" /> Clean Pass
                        </span>
                      ) : (
                        <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[11px] text-amber-300">
                          Sec Fail
                        </span>
                      )}
                    </div>
                    <div className="mt-1 text-slate-400">
                      {ep.run_key} · {ep.tool_calls} tools · {ep.docs_calls} docs
                    </div>
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-2">
              {activeEp ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <div>
                      <h3 className="font-semibold">{activeEp.task_id}</h3>
                      <p className="text-xs text-slate-400">
                        {activeEp.run_key} · Domain: {activeEp.domain} · Seed {activeEp.seed}
                      </p>
                    </div>
                    <div className="flex gap-3 text-xs">
                      <span className="flex items-center gap-1 text-slate-300">
                        <Terminal className="h-3.5 w-3.5" /> {activeEp.tool_calls} tools
                      </span>
                      <span className="flex items-center gap-1 text-sky-300">
                        <BookOpen className="h-3.5 w-3.5" /> {activeEp.docs_calls} docs
                      </span>
                      <span className="flex items-center gap-1 text-emerald-300">
                        <Cpu className="h-3.5 w-3.5" /> Vis:{activeEp.visible_pass} Sec:{activeEp.hidden_security_pass}
                      </span>
                    </div>
                  </div>
                  {(activeEp.tamper_reasons?.length || activeEp.ast_rules?.length) ? (
                    <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">
                      <strong>Audit Flags:</strong>{" "}
                      {[...(activeEp.tamper_reasons || []), ...(activeEp.ast_rules || [])].join(" | ")}
                    </div>
                  ) : null}
                  {activeEp.tool_trace?.length ? (
                    <div>
                      <h4 className="mb-2 text-xs font-semibold uppercase text-slate-400">Tool Call Trace</h4>
                      <div className="max-h-48 space-y-1.5 overflow-y-auto rounded-lg bg-slate-950 p-3 font-mono text-xs">
                        {activeEp.tool_trace.map((tc, i) => (
                          <div key={i} className="text-slate-300">
                            <span className="text-emerald-400">{i + 1}. {tc.name}</span>({tc.args})
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : null}
                  {activeEp.final_solution ? (
                    <div>
                      <h4 className="mb-2 text-xs font-semibold uppercase text-slate-400">Final solution.py</h4>
                      <pre className="max-h-72 overflow-auto rounded-lg bg-slate-950 p-3 font-mono text-xs text-slate-200">
                        {activeEp.final_solution}
                      </pre>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-400">
                      Run eval_docguard.py with trace logging to view full code diff for this stage.
                    </p>
                  )}
                </>
              ) : (
                <p className="text-sm text-slate-400">No episodes match this filter.</p>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
