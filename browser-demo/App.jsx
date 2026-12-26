import { useState } from 'react';
import { Layers3, Activity, CheckCircle2, Cpu, Timer, ArrowDownRight, Rows3 } from 'lucide-react';
import CountUp from './CountUp';
import { Chart } from './Chart';
import data from './data.json';
export const brand = 'Runlab',
  Logo = Layers3;
const metrics = { loss: 'Loss', grad_norm: 'Gradient norm', learning_rate: 'Learning rate' };
export default function App() {
  const [step, set] = useState(data.length - 1),
    [metric, select] = useState('loss');
  const d = data[step],
    values = data.map((x) => Number(x[metric]));
  const fmt = (x) => (metric === 'learning_rate' ? x.toExponential(1) : x.toFixed(2));
  return (
    <>
      <div className="hero-title between">
        <div>
          <div className="eyebrow">Experiments &nbsp; / &nbsp; Training report</div>
          <h1>
            Qwen3-8B <span>QLoRA</span>
          </h1>
          <p>Multilingual adapter training · 3 epochs on a Tesla T4</p>
        </div>
        <div className="tag">
          <CheckCircle2 size={15} />
          Training complete
        </div>
      </div>
      <div className="grid metrics">
        {[
          [Activity, 'Train loss', 1.4033, 4],
          [ArrowDownRight, 'Evaluation loss', 1.502, 3],
          [Cpu, 'Trainable weights', 0.53, 2, '%'],
          [Timer, 'Runtime', 18.7, 1, ' min'],
        ].map(([Icon, label, n, dp, suffix]) => (
          <div className="panel" key={label}>
            <div className="flex muted">
              <Icon size={18} />
              {label}
            </div>
            <b>
              <CountUp to={n} duration={0.65} decimals={dp} suffix={suffix || ''} />
            </b>
          </div>
        ))}
      </div>
      <div className="grid lab">
        <section className="panel">
          <div className="between">
            <h2>Training curve</h2>
            <div className="tabs">
              {Object.entries(metrics).map(([k, v]) => (
                <button key={k} aria-pressed={metric === k} onClick={() => select(k)}>
                  {v}
                </button>
              ))}
            </div>
          </div>
          <Chart key={metric} {...{ values, index: step, onSelect: set, format: fmt }} />
          <div className="between">
            <label htmlFor="step">
              Observation {step + 1} of {data.length}
            </label>
            <b>
              {metrics[metric]} &nbsp; {d[metric]}
            </b>
          </div>
          <input
            id="step"
            type="range"
            min="1"
            max={data.length}
            value={step + 1}
            onChange={(e) => set(+e.target.value - 1)}
          />
          <small>Move over the curve or use the slider to inspect the recorded samples.</small>
        </section>
        <aside className="panel stack">
          <div className="between">
            <h2>Run details</h2>
            <CheckCircle2 color="#65dfac" size={20} />
          </div>
          <div className="chip">
            <Rows3 size={18} /> Snapshot {String(step + 1).padStart(2, '0')}
          </div>
          {[
            ['Epoch', d.epoch],
            ['Loss', d.loss],
            ['Gradient norm', d.grad_norm],
            ['Learning rate', d.learning_rate],
          ].map(([key, val]) => (
            <div className="between" key={key}>
              <span className="muted">{key}</span>
              <code>{val}</code>
            </div>
          ))}
          <div className="line" />
          <div className="between">
            <strong>Dataset split</strong>
            <small>155 examples</small>
          </div>
          <div className="split" />
          <div className="between">
            <span>139 train</span>
            <span>16 validation</span>
          </div>
        </aside>
      </div>
    </>
  );
}
