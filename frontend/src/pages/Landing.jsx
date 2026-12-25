import { Link } from "react-router-dom";
import {
  ArrowRight,
  BrainCircuit,
  ChevronRight,
  Gauge,
  Layers3,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";

const capabilities = [
  {
    icon: Gauge,
    eyebrow: "01",
    title: "Predict remaining life",
    description:
      "XGBoost models rolling NASA C-MAPSS telemetry to estimate remaining useful life before degradation becomes critical.",
  },
  {
    icon: BrainCircuit,
    eyebrow: "02",
    title: "Explain what changed",
    description:
      "SHAP attribution identifies the sensor movements behind each risk score, not just the final prediction.",
  },
  {
    icon: ShieldCheck,
    eyebrow: "03",
    title: "Act with confidence",
    description:
      "A grounded, offline retrieval copilot connects alerts to aviation inspection procedures and maintenance guidance.",
  },
];

export default function Landing({ metadata }) {
  const testRmse = metadata?.metrics?.test_rmse ?? "17.975";
  const valRmse = metadata?.metrics?.val_rmse ?? "16.586";
  const phm08 = metadata?.metrics?.test_phm08 ?? "843.31";
  const featureCount = metadata?.feature_columns?.length ?? 45;

  return (
    <div className="landing">
      <section className="hero-section">
        <div className="hero-grid" aria-hidden="true" />
        <div className="hero-glow" aria-hidden="true" />

        <div className="hero-shell">
          <div className="hero-copy">
            <div className="announcement">
              <span className="announcement-icon"><Sparkles size={13} /></span>
              AeroPulse intelligence engine
              <ChevronRight size={14} />
            </div>

            <h1>
              Predict failure.
              <span>Protect uptime.</span>
            </h1>

            <p className="hero-lede">
              Turn turbofan telemetry into clear, explainable maintenance decisions
              with predictive models built for the aviation maintenance workflow.
            </p>

            <div className="hero-actions">
              <Link to="/copilot" className="button button-primary">
                Open AeroPulse Copilot
                <ArrowRight size={17} />
              </Link>
              <Link to="/overview" className="button button-secondary">
                Explore the model
              </Link>
            </div>

            <div className="hero-proof">
              <div className="avatar-stack" aria-hidden="true">
                <span>AI</span><span>RUL</span><span>SHAP</span>
              </div>
              <p><strong>Built for explainable decisions</strong><br />NASA C-MAPSS · FD001</p>
            </div>
          </div>

          <div className="hero-visual" aria-label="AeroPulse predictive maintenance visualization">
            <div className="visual-halo" />
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <img src="/hero.png" alt="" className="hero-art" />

            <div className="floating-card engine-card">
              <span className="status-dot" />
              <div>
                <small>ENGINE UNIT</small>
                <strong>FD001-042</strong>
              </div>
              <span className="critical-label">Critical</span>
            </div>

            <div className="floating-card rul-card">
              <small>Predicted RUL</small>
              <strong>8.4 <span>cycles</span></strong>
              <div className="rul-track"><i /></div>
            </div>

            <div className="floating-card sensor-card">
              <div className="sensor-heading">
                <span><Layers3 size={14} /> TOP DRIVER</span>
                <b>SHAP</b>
              </div>
              <strong>s3_roll_mean</strong>
              <small>HPC outlet temperature</small>
            </div>
          </div>
        </div>
      </section>

      <section className="metrics-band" aria-label="Model performance">
        <div className="metrics-shell">
          {[
            ["Test RMSE", testRmse, "125-cycle cap"],
            ["Validation RMSE", valRmse, "GroupShuffleSplit"],
            ["PHM08 score", phm08, "Asymmetric penalty"],
            ["Active features", featureCount, "15 sensors × 3"],
          ].map(([label, value, detail]) => (
            <div className="metric" key={label}>
              <span>{label}</span>
              <strong>{value}</strong>
              <small>{detail}</small>
            </div>
          ))}
        </div>
      </section>

      <section className="capabilities-section">
        <div className="section-heading">
          <div>
            <span className="section-kicker"><Zap size={14} /> The AeroPulse workflow</span>
            <h2>One signal. Every decision that follows.</h2>
          </div>
          <p>From raw sensor data to a grounded maintenance action, each step is designed to keep operators informed and in control.</p>
        </div>

        <div className="capability-grid">
          {capabilities.map(({ icon: Icon, eyebrow, title, description }) => (
            <article className="capability-card" key={title}>
              <div className="card-top">
                <div className="capability-icon"><Icon size={21} /></div>
                <span>{eyebrow}</span>
              </div>
              <h3>{title}</h3>
              <p>{description}</p>
              <div className="card-line" />
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
