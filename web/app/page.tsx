"use client";

import { useEffect, useState } from "react";

type Task = "game_analysis" | "predictive_commentary" | "player_comparison";

type GameSummary = {
  game_id: string;
  matchup: string;
  date: string;
  final_score: string;
};

type AnalyzeResponse = {
  task: Task;
  analysis: string;
  stat_sheet: string;
  model: string;
  backend: string;
  latency_ms: number;
  request_id: string;
};

const TASKS: { id: Task; label: string }[] = [
  { id: "game_analysis", label: "Game analysis" },
  { id: "predictive_commentary", label: "Predictive commentary" },
  { id: "player_comparison", label: "Player comparison" },
];

export default function Home() {
  const [task, setTask] = useState<Task>("game_analysis");
  const [gameId, setGameId] = useState("");
  const [player, setPlayer] = useState("");
  const [playerB, setPlayerB] = useState("");
  const [games, setGames] = useState<GameSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);

  useEffect(() => {
    fetch("/api/games")
      .then((r) => r.json())
      .then((d) => Array.isArray(d) && setGames(d))
      .catch(() => {});
  }, []);

  async function submit() {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const body: Record<string, unknown> = { task };
      if (task === "player_comparison") {
        body.player = player;
        body.player_b = playerB;
      } else {
        body.game_id = gameId;
      }
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
      setResult(data);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  const needsGame = task !== "player_comparison";

  return (
    <main className="mx-auto max-w-3xl px-5 py-12">
      <header className="mb-8">
        <div className="mb-2 flex items-center gap-2 text-xs uppercase tracking-widest text-accent2">
          <span className="inline-block h-2 w-2 rounded-full bg-accent" />
          Fine-tuned · Evaluated · Deployed
        </div>
        <h1 className="text-4xl font-bold">
          NBA Analyst <span className="text-accent">LLM</span>
        </h1>
        <p className="mt-2 text-white/60">
          Feed in a game or two players and get expert-level analysis from a fine-tuned Llama 3.1.
        </p>
      </header>

      <section className="card p-6">
        <div className="mb-5 flex flex-wrap gap-2">
          {TASKS.map((t) => (
            <button
              key={t.id}
              onClick={() => setTask(t.id)}
              className={`rounded-xl px-4 py-2 text-sm font-medium transition ${
                task === t.id
                  ? "bg-accent text-court"
                  : "border border-white/10 text-white/70 hover:text-white"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        {needsGame ? (
          <div className="space-y-3">
            <label className="text-sm text-white/70">Game ID</label>
            <input
              className="input"
              placeholder="e.g. 0022300001"
              value={gameId}
              onChange={(e) => setGameId(e.target.value)}
            />
            {games.length > 0 && (
              <div className="flex flex-wrap gap-2 pt-1">
                {games.map((g) => (
                  <button key={g.game_id} className="chip" onClick={() => setGameId(g.game_id)}>
                    {g.matchup} · {g.final_score}
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="text-sm text-white/70">Player A</label>
              <input
                className="input mt-1"
                placeholder="e.g. Jalen Williams"
                value={player}
                onChange={(e) => setPlayer(e.target.value)}
              />
            </div>
            <div>
              <label className="text-sm text-white/70">Player B</label>
              <input
                className="input mt-1"
                placeholder="e.g. Devin Booker"
                value={playerB}
                onChange={(e) => setPlayerB(e.target.value)}
              />
            </div>
          </div>
        )}

        <button className="btn mt-5 w-full sm:w-auto" onClick={submit} disabled={loading}>
          {loading ? "Analyzing…" : "Generate analysis"}
        </button>
      </section>

      {error && (
        <div className="card mt-5 border-red-500/30 p-4 text-sm text-red-300">{error}</div>
      )}

      {result && (
        <section className="card mt-5 p-6">
          <div className="mb-3 flex items-center justify-between text-xs text-white/40">
            <span>
              {result.backend} · {result.model}
            </span>
            <span>
              {result.latency_ms.toFixed(0)} ms · #{result.request_id}
            </span>
          </div>
          <p className="whitespace-pre-wrap text-lg leading-relaxed">{result.analysis}</p>
          <details className="mt-5 text-sm text-white/60">
            <summary className="cursor-pointer text-accent2">Show stat sheet</summary>
            <pre className="mt-2 overflow-x-auto whitespace-pre-wrap rounded-xl bg-court/60 p-4 text-xs">
              {result.stat_sheet}
            </pre>
          </details>
        </section>
      )}

      <footer className="mt-10 text-center text-xs text-white/30">
        Built with FastAPI + Llama 3.1 (LoRA) · evaluated for factual accuracy & hallucination rate
      </footer>
    </main>
  );
}
