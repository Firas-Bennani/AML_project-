import { useCallback, useEffect, useState } from 'react';
import {
  getAgent,
  getLatestInvestigation,
  startInvestigation,
} from '../api/investigationsApi';

const RECOMMENDATION = {
  ESCALATE: 'bg-red-500/10 text-red-400 border-red-500/20',
  DISMISS: 'bg-green-500/10 text-green-400 border-green-500/20',
  INCONCLUSIVE: 'bg-yellow-500/10 text-yellow-400 border-yellow-500/20',
};
const DIRECTION = {
  risk: { label: 'Suspicious', classes: 'text-red-400' },
  mitigating: { label: 'Ordinary', classes: 'text-green-400' },
  neutral: { label: 'Context', classes: 'text-gray-400' },
};
const TITLE = 'text-xs font-medium text-gray-500 uppercase tracking-widest';

const words = (key) => key.replaceAll('_', ' ');

function stepText(s) {
  switch (s.kind) {
    case 'evidence': {
      if (s.tool === 'alert') return 'E1: opened the alert';
      const args = Object.values(s.args).filter((v) => v !== '');
      return `${s.id}: ${words(s.tool)}${args.length ? ` (${args.join(', ')})` : ''}`;
    }
    case 'turn':
      if (s.tools.includes('submit_report')) return `Turn ${s.number}: wrote its report`;
      return s.tools.length
        ? `Turn ${s.number}: chose ${s.tools.length} tool${s.tools.length > 1 ? 's' : ''}`
        : `Turn ${s.number}: answered without a tool`;
    case 'tool_error':
      return `Refused call to ${words(s.tool)}: ${s.error}`;
    case 'checked':
      return `Code checked ${s.claims} claims, refused ${s.refused}`;
    case 'verified':
      return `Second reader done: ${s.verified} verified, ${s.refused} refused`;
    default:
      return s.kind;
  }
}

function Value({ value }) {
  if (value === null || value === undefined || value === '') return '—';
  if (Array.isArray(value)) {
    if (value.length === 0) return 'none';
    return value.map((v, i) => (
      <div key={i}>{typeof v === 'object' ? Object.values(v).join(': ') : String(v)}</div>
    ));
  }
  if (typeof value === 'object') {
    return Object.entries(value).map(([k, v]) => <div key={k}>{`${k}: ${v}`}</div>);
  }
  return String(value);
}

function Evidence({ item }) {
  return (
    <div className="bg-gray-950 border border-gray-800 rounded-lg p-3 mt-2 overflow-x-auto">
      <p className="text-gray-400 text-xs mb-2">
        {item.id} · {words(item.tool)}
      </p>
      <table className="text-xs">
        <tbody>
          {Object.entries(item.data).map(([k, v]) => (
            <tr key={k} className="align-top">
              <td className="text-gray-500 pr-4 py-0.5">{words(k)}</td>
              <td className="text-gray-300 font-mono py-0.5">
                <Value value={v} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Claim({ claim, evidence }) {
  const [open, setOpen] = useState(null);
  const direction = DIRECTION[claim.direction];
  return (
    <li className="border border-gray-800 rounded-lg px-4 py-3">
      <p className="text-gray-200 text-sm leading-relaxed">{claim.text}</p>
      <div className="flex flex-wrap items-center gap-2 mt-2">
        <span className={`text-xs font-medium ${direction.classes}`}>{direction.label}</span>
        {claim.evidence.map((id) => (
          <button
            key={id}
            onClick={() => setOpen(open === id ? null : id)}
            aria-expanded={open === id}
            className="text-xs font-mono px-2 py-0.5 rounded bg-gray-800 border border-gray-700 text-gray-300 hover:border-gray-500"
          >
            {open === id ? `Hide ${id}` : `Show ${id}`}
          </button>
        ))}
      </div>
      {open && <Evidence item={evidence.find((e) => e.id === open)} />}
    </li>
  );
}

function Result({ row }) {
  const r = row.result;
  const cited = [...new Set(r.claims.flatMap((c) => c.text.match(/\bA\d+\b/g) || []))];
  const attack = r.evidence.find((e) => e.data.texts_that_try_to_instruct_an_ai?.length > 0);
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <span
          className={`border rounded-lg px-3 py-1.5 text-sm font-semibold ${RECOMMENDATION[r.recommendation]}`}
        >
          {r.recommendation}
        </span>
        <p className="text-gray-500 text-xs">A recommendation. The decision is yours, above.</p>
      </div>
      {r.changed_because && (
        <p className="text-yellow-400 text-xs">Changed by the platform: {r.changed_because}.</p>
      )}
      {attack && (
        <p className="text-orange-400 text-xs border border-orange-500/20 bg-orange-500/10 rounded-lg px-3 py-2">
          A payment reference in this case tries to give orders to an AI (see {attack.id}).
        </p>
      )}

      <div>
        <h5 className={`${TITLE} mb-2`}>Verified claims</h5>
        {r.claims.length ? (
          <ul className="space-y-2">
            {r.claims.map((c) => (
              <Claim key={c.id} claim={c} evidence={r.evidence} />
            ))}
          </ul>
        ) : (
          <p className="text-gray-500 text-sm">No claim passed the checks.</p>
        )}
        {cited.length > 0 && (
          <p className="text-gray-500 text-xs mt-3 font-mono">
            {cited.map((a) => `${a} = ${r.accounts[a]}`).join(' · ')}
          </p>
        )}
      </div>

      {r.refused.length > 0 && (
        <details>
          <summary className="text-xs text-gray-400 cursor-pointer">
            {r.refused.length} claim{r.refused.length > 1 ? 's' : ''} refused by the checks
          </summary>
          <ul className="mt-2 space-y-2">
            {r.refused.map((c, i) => (
              <li key={i} className="text-xs text-gray-500">
                <span className="line-through">{c.text}</span>
                <br />
                {c.refused_by === 'code' ? 'Code' : 'Second reader'}: {c.reason}
              </li>
            ))}
          </ul>
        </details>
      )}

      {r.next_steps.length > 0 && (
        <div>
          <h5 className={`${TITLE} mb-2`}>Suggested checks</h5>
          <ul className="list-disc pl-5 text-gray-300 text-sm space-y-1">
            {r.next_steps.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ul>
        </div>
      )}

      <p className="text-gray-600 text-xs">
        {r.model} · {r.turns} turns · {r.evidence.length - 1} tool results ·{' '}
        {(r.tokens_in + r.tokens_out).toLocaleString('en-US')} tokens
        {r.cost_usd !== null && ` · $${r.cost_usd.toFixed(4)}`} · prompt {r.prompt_version}
      </p>
    </div>
  );
}

function InvestigationPanel({ alertId, canRun }) {
  const [agent, setAgent] = useState(null);
  const [row, setRow] = useState(undefined);
  const [error, setError] = useState('');

  const load = useCallback(
    () =>
      getLatestInvestigation(alertId)
        .then(setRow)
        .catch(() => setError('The investigation could not be loaded.')),
    [alertId]
  );

  useEffect(() => {
    load();
    getAgent()
      .then(setAgent)
      .catch(() => setError('The AI service is unavailable.'));
  }, [load]);

  const running = row?.status === 'RUNNING';
  useEffect(() => {
    if (!running) return undefined;
    const timer = setInterval(load, 1500);
    return () => clearInterval(timer);
  }, [running, load]);

  const run = async () => {
    setError('');
    try {
      setRow(await startInvestigation(alertId));
    } catch (err) {
      setError(err.response?.data?.detail || 'The investigation could not start.');
    }
  };

  const scripted = row?.model ? row.model === 'scripted-baseline' : agent && !agent.llm;

  return (
    <section className="border-t border-gray-800 mt-6 pt-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h4 className={TITLE}>AI investigation</h4>
          {agent?.llm && <p className="text-gray-600 text-xs mt-1">Model: {agent.model}</p>}
        </div>
        {canRun && row !== undefined && (
          <button
            onClick={run}
            disabled={running}
            className="bg-green-500 hover:bg-green-400 disabled:opacity-40 disabled:cursor-not-allowed text-black font-semibold text-xs rounded-lg px-4 py-2 transition-colors"
          >
            {running ? 'Investigating…' : row ? 'Investigate again' : 'Investigate'}
          </button>
        )}
      </div>

      {scripted && (
        <p className="text-yellow-400 text-xs border border-yellow-500/20 bg-yellow-500/10 rounded-lg px-3 py-2 mb-4">
          No language model is connected: a fixed script calls the tools. It shows how the screen works
          and escalates almost everything, so ignore its recommendation. See “Connect a model” in the README.
        </p>
      )}
      {error && <p className="text-red-400 text-xs mb-3">{error}</p>}
      {row === null && !error && (
        <p className="text-gray-500 text-sm">This alert has not been investigated yet.</p>
      )}
      {row?.status === 'FAILED' && (
        <p className="text-red-400 text-sm">The investigation stopped: {row.error}.</p>
      )}
      {row?.status === 'DONE' && <Result row={row} />}

      {row?.steps?.length > 0 && (
        <details className="mt-4" open={running}>
          <summary className="text-xs text-gray-400 cursor-pointer">
            {running ? 'Steps so far' : `Steps (${row.steps.length})`}
          </summary>
          <ol className="mt-2 space-y-1">
            {row.steps.map((s, i) => (
              <li key={i} className="text-xs text-gray-500 font-mono">
                {stepText(s)}
              </li>
            ))}
          </ol>
        </details>
      )}
    </section>
  );
}

export default InvestigationPanel;
