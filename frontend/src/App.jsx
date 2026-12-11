
import { useState } from "react";
import {
  ShieldCheck,
  LayoutDashboard,
  FileSearch,
  Image,
  FileText,
  ClipboardList,
  Activity,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Clock,
  Search,
  RefreshCw,
  ChevronRight,
  BrainCircuit,
  Menu,
  X,
  ExternalLink,
  ShieldAlert,
  Database,
  Car,
  Gauge
} from "lucide-react";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function getStatusColor(status) {
  const value = String(status || "").toLowerCase();

  if (["success", "consistent", "healthy", "approved"].includes(value)) {
    return "success";
  }

  if (["error", "inconsistent", "rejected"].includes(value)) {
    return "danger";
  }

  return "warning";
}

function formatConfidence(value) {
  if (typeof value !== "number") return "N/A";
  return `${(value * 100).toFixed(1)}%`;
}

function StatusBadge({ status }) {
  const color = getStatusColor(status);

  return (
    <span className={`badge badge-${color}`}>
      {status || "Unknown"}
    </span>
  );
}

function StatCard({ icon: Icon, label, value, subtitle, color }) {
  return (
    <div className="stat-card">
      <div className={`stat-icon ${color}`}>
        <Icon size={21} />
      </div>
      <div>
        <p className="stat-label">{label}</p>
        <h2>{value ?? "â€”"}</h2>
        <span className="stat-subtitle">{subtitle}</span>
      </div>
    </div>
  );
}

function SectionTitle({ icon: Icon, title, description }) {
  return (
    <div className="section-title">
      <div className="section-heading">
        <Icon size={19} />
        <h3>{title}</h3>
      </div>
      {description && <p>{description}</p>}
    </div>
  );
}

function AgentCard({ title, icon: Icon, result }) {
  const status = result?.status || "not_configured";
  const errors = result?.errors || [];

  return (
    <div className="agent-card">
      <div className="agent-top">
        <div className="agent-icon">
          <Icon size={22} />
        </div>
        <StatusBadge status={status} />
      </div>

      <h4>{title}</h4>

      <p className="agent-description">
        {result?.message ||
          (status === "not_configured"
            ? "Agent non configurÃ©"
            : "Analyse des Ã©lÃ©ments du dossier")}
      </p>

      <div className="agent-footer">
        <span>
          {result?.evidences?.length ?? 0} evidence(s)
        </span>
        {errors.length > 0 && (
          <span className="error-count">
            {errors.length} erreur(s)
          </span>
        )}
      </div>
    </div>
  );
}

function EvidenceTable({ evidences }) {
  if (!evidences?.length) {
    return (
      <div className="empty-state">
        <Database size={27} />
        <p>Aucune evidence disponible.</p>
      </div>
    );
  }

  return (
    <div className="table-wrapper">
      <table>
        <thead>
          <tr>
            <th>Evidence ID</th>
            <th>Source</th>
            <th>RÃ©fÃ©rence</th>
            <th>Confiance</th>
            <th>Attributs</th>
          </tr>
        </thead>

        <tbody>
          {evidences.map((item, index) => (
            <tr key={item.evidence_id || index}>
              <td className="mono">
                {item.evidence_id || `EV-${index + 1}`}
              </td>
              <td>
                <span className="source-tag">
                  {item.source_type || "unknown"}
                </span>
              </td>
              <td className="reference-cell">
                {item.source_ref || "â€”"}
              </td>
              <td>
                <strong>{formatConfidence(item.confidence)}</strong>
              </td>
              <td>
                <button
                  className="text-button"
                  onClick={() =>
                    window.alert(
                      JSON.stringify(item.attributes || {}, null, 2)
                    )
                  }
                >
                  Voir dÃ©tails <ExternalLink size={13} />
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function AnalysisResult({ result }) {
  if (!result) return null;

  const store = result.evidence_store || {};
  const evidences = store.evidences || [];
  const fraud = store.fraud || {};
  const consistency = store.consistency || {};

  const agents = Array.isArray(result.agents) ? Object.fromEntries(result.agents.map((agent) => [agent.agent, agent])) : (result.agents || {});

  const agentList = [
    {
      key: "image_agent",
      title: "Image Agent",
      icon: Image
    },
    {
      key: "pdf_agent",
      title: "PDF Agent",
      icon: FileText
    },
    {
      key: "form_agent",
      title: "Form Agent",
      icon: ClipboardList
    }
  ];

  const reviewRequired = Boolean(result.needs_human_review);
  const score = typeof fraud.score === "number"
    ? fraud.score * 100
    : null;

  return (
    <div className="results-area">
      <div className="result-header">
        <div>
          <span className="eyebrow">ANALYSIS REPORT</span>
          <h2>RÃ©sultats de l'analyse</h2>
          <p>
            Claim ID: <strong>{result.claim_id || store.claim_id || "â€”"}</strong>
          </p>
        </div>

        <StatusBadge status={result.status || "completed"} />
      </div>

      <div className={`decision-banner ${reviewRequired ? "review" : "normal"}`}>
        <div className="decision-icon">
          {reviewRequired
            ? <AlertTriangle size={24} />
            : <CheckCircle2 size={24} />}
        </div>

        <div>
          <h3>
            {reviewRequired
              ? "Human Review Required"
              : "Analyse terminÃ©e"}
          </h3>
          <p>
            {reviewRequired
              ? "Ce dossier nÃ©cessite une vÃ©rification humaine avant toute dÃ©cision."
              : "Aucun besoin de revue humaine n'a Ã©tÃ© signalÃ© par le workflow."}
          </p>
        </div>
      </div>

      <div className="stats-grid">
        <StatCard
          icon={Database}
          label="Total Evidences"
          value={evidences.length}
          subtitle="CollectÃ©es par les agents"
          color="blue"
        />

        <StatCard
          icon={ShieldAlert}
          label="Fraud Score"
          value={score === null ? "N/A" : `${score.toFixed(1)}%`}
          subtitle="Score heuristique"
          color="orange"
        />

        <StatCard
          icon={Activity}
          label="Consistency"
          value={consistency.status || "Unknown"}
          subtitle={`${consistency.issues?.length || 0} problÃ¨me(s)`}
          color="purple"
        />

        <StatCard
          icon={Gauge}
          label="Human Review"
          value={reviewRequired ? "Required" : "Not required"}
          subtitle="Statut de revue"
          color={reviewRequired ? "orange" : "green"}
        />
      </div>

      <section className="panel">
        <SectionTitle
          icon={BrainCircuit}
          title="Agents Analysis"
          description="RÃ©sultats des agents spÃ©cialisÃ©s."
        />

        <div className="agents-grid">
          {agentList.map((agent) => (
            <AgentCard
              key={agent.key}
              title={agent.title}
              icon={agent.icon}
              result={agents[agent.key]}
            />
          ))}
        </div>
      </section>

      <section className="panel">
        <SectionTitle
          icon={Database}
          title="Evidence Store"
          description="Ensemble des preuves extraites et structurÃ©es."
        />

        <EvidenceTable evidences={evidences} />
      </section>

      <div className="two-columns">
        <section className="panel">
          <SectionTitle
            icon={CheckCircle2}
            title="Consistency Checker"
            description="VÃ©rification de cohÃ©rence."
          />

          <StatusBadge status={consistency.status} />

          {consistency.issues?.length ? (
            <ul className="issue-list">
              {consistency.issues.map((issue, index) => (
                <li key={index}>{issue}</li>
              ))}
            </ul>
          ) : (
            <p className="muted-text">
              Aucun problÃ¨me signalÃ©.
            </p>
          )}
        </section>

        <section className="panel">
          <SectionTitle
            icon={ShieldAlert}
            title="Fraud Analyzer"
            description="Signaux de risque dÃ©tectÃ©s."
          />

          <div className="fraud-score">
            <strong>
              {score === null ? "N/A" : `${score.toFixed(1)}%`}
            </strong>
            <span>Fraud score</span>
          </div>

          {fraud.signals?.length ? (
            <ul className="issue-list">
              {fraud.signals.map((signal, index) => (
                <li key={index}>{signal}</li>
              ))}
            </ul>
          ) : (
            <p className="muted-text">
              Aucun signal signalÃ©.
            </p>
          )}
        </section>
      </div>

      {result.review_reasons?.length > 0 && (
        <section className="panel">
          <SectionTitle
            icon={AlertTriangle}
            title="Review Reasons"
            description="Raisons nÃ©cessitant une intervention humaine."
          />

          <ul className="issue-list">
            {result.review_reasons.map((reason, index) => (
              <li key={index}>{reason}</li>
            ))}
          </ul>
        </section>
      )}

      {result.errors?.length > 0 && (
        <section className="panel">
          <SectionTitle
            icon={XCircle}
            title="Workflow Errors"
          />

          <ul className="issue-list">
            {result.errors.map((error, index) => (
              <li key={index}>{String(error)}</li>
            ))}
          </ul>
        </section>
      )}

      {result.limitations?.length > 0 && (
        <section className="panel">
          <SectionTitle
            icon={AlertTriangle}
            title="Limitations"
          />

          <ul className="issue-list">
            {result.limitations.map((item, index) => (
              <li key={index}>{String(item)}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

export default function App() {
  const [claimId, setClaimId] = useState("CLM-DEMO-001");
  const [claim, setClaim] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  async function apiRequest(path, options = {}) {
    const response = await fetch(`${API_URL}${path}`, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...options.headers
      }
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      throw new Error(
        data.detail || data.message || `Erreur API: ${response.status}`
      );
    }

    return data;
  }

  async function loadClaim() {
    if (!claimId.trim()) {
      setError("Veuillez saisir un Claim ID.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await apiRequest(
        `/claims/${encodeURIComponent(claimId.trim())}`
      );

      setClaim(data.claim || data);
    } catch (err) {
      setClaim(null);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function analyzeClaim() {
    if (!claimId.trim()) {
      setError("Veuillez saisir un Claim ID.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await apiRequest(
        `/claims/${encodeURIComponent(claimId.trim())}/analyze`,
        { method: "POST" }
      );

      setResult(data);
      setClaim((previous) => previous || data.claim || null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function analyzeSample() {
    setLoading(true);
    setError("");
    setResult(null);
    setClaimId("CLM-DEMO-001");

    try {
      const data = await apiRequest("/analyze/sample", {
        method: "POST"
      });

      setResult(data);
      setClaim(data.claim || null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const incident = claim?.incident || {};
  const policy = claim?.policy || {};

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={25} />
          </div>
          <div>
            <h2>VeriClaim</h2>
            <span>INTELLIGENT CLAIMS</span>
          </div>
          <button
            className="mobile-close"
            onClick={() => setSidebarOpen(false)}
          >
            <X size={20} />
          </button>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav>
          <a className="nav-link active" href="#dashboard">
            <LayoutDashboard size={18} />
            Dashboard
          </a>

          <a className="nav-link" href="#claim">
            <FileSearch size={18} />
            Claim Analysis
          </a>

          <a className="nav-link" href="#agents">
            <BrainCircuit size={18} />
            AI Agents
          </a>

          <a className="nav-link" href="#evidence">
            <Database size={18} />
            Evidence Store
          </a>
        </nav>

        <div className="sidebar-bottom">
          <div className="security-card">
            <ShieldCheck size={20} />
            <strong>Secure Analysis</strong>
            <p>AI-powered insurance claim verification.</p>
          </div>
          <span className="version">VeriClaim v1.0.0</span>
        </div>
      </aside>

      {sidebarOpen && (
        <div
          className="sidebar-overlay"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu"
              onClick={() => setSidebarOpen(true)}
            >
              <Menu size={21} />
            </button>

            <div>
              <span className="breadcrumb">Workspace / Dashboard</span>
              <h1>Claims Dashboard</h1>
            </div>
          </div>

          <div className="api-status">
            <span className="status-dot" />
            API Configuration
          </div>
        </header>

        <div className="page-content" id="dashboard">
          <div className="welcome-section">
            <div>
              <span className="eyebrow">INSURANCE INTELLIGENCE PLATFORM</span>
              <h2>Automated Claim Verification</h2>
              <p>
                Analysez les dÃ©clarations, dÃ©tectez les incohÃ©rences
                et identifiez les signaux de fraude.
              </p>
            </div>

            <div className="welcome-icon">
              <ShieldCheck size={43} />
            </div>
          </div>

          <section className="panel search-panel" id="claim">
            <SectionTitle
              icon={Search}
              title="Analyse d'un dossier"
              description="Recherchez un dossier ou lancez une analyse."
            />

            <div className="search-form">
              <div className="input-group">
                <label>Claim ID</label>
                <input
                  value={claimId}
                  onChange={(e) => setClaimId(e.target.value)}
                  placeholder="Ex: CLM-DEMO-001"
                  onKeyDown={(e) => {
                    if (e.key === "Enter") loadClaim();
                  }}
                />
              </div>

              <button
                className="button button-secondary"
                onClick={loadClaim}
                disabled={loading}
              >
                <Search size={17} />
                Charger
              </button>

              <button
                className="button button-primary"
                onClick={analyzeClaim}
                disabled={loading}
              >
                {loading
                  ? <RefreshCw className="spin" size={17} />
                  : <BrainCircuit size={17} />}
                Analyser le dossier
              </button>
            </div>

            <div className="sample-action">
              <button
                className="text-button"
                onClick={analyzeSample}
                disabled={loading}
              >
                <Activity size={15} />
                Lancer l'analyse du dossier de dÃ©monstration
                <ChevronRight size={15} />
              </button>
            </div>
          </section>

          {error && (
            <div className="error-banner">
              <AlertTriangle size={19} />
              <span>{error}</span>
              <button onClick={() => setError("")}>
                <X size={17} />
              </button>
            </div>
          )}

          {loading && (
            <div className="loading-panel">
              <div className="loader" />
              <h3>Analyse en cours...</h3>
              <p>Veuillez patienter pendant le traitement du dossier.</p>
            </div>
          )}

          {claim && !loading && (
            <section className="panel">
              <SectionTitle
                icon={Car}
                title="Informations du Claim"
                description="Informations dÃ©clarÃ©es dans le dossier."
              />

              <div className="claim-grid">
                <div className="claim-field">
                  <span>Claim ID</span>
                  <strong>{claim.claim_id || "â€”"}</strong>
                </div>

                <div className="claim-field">
                  <span>Domain</span>
                  <strong>{claim.domain || "â€”"}</strong>
                </div>

                <div className="claim-field">
                  <span>Date incident</span>
                  <strong>{incident.date || "â€”"}</strong>
                </div>

                <div className="claim-field">
                  <span>Lieu</span>
                  <strong>{incident.location || "â€”"}</strong>
                </div>

                <div className="claim-field">
                  <span>Montant dÃ©clarÃ©</span>
                  <strong>
                    {incident.estimated_amount_eur != null
                      ? `${incident.estimated_amount_eur} EUR`
                      : "â€”"}
                  </strong>
                </div>

                <div className="claim-field">
                  <span>Policy ID</span>
                  <strong>{policy.policy_id || "â€”"}</strong>
                </div>
              </div>

              {incident.description && (
                <div className="description-box">
                  <span>Description de l'incident</span>
                  <p>{incident.description}</p>
                </div>
              )}

              <div className="attachments">
                <strong>Attachments</strong>
                {claim.attachments?.length ? (
                  <div className="attachment-list">
                    {claim.attachments.map((file, index) => (
                      <div className="attachment-item" key={index}>
                        {file.type === "image"
                          ? <Image size={17} />
                          : <FileText size={17} />}
                        <span>{file.path}</span>
                        <StatusBadge status={file.type} />
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="muted-text">Aucune piÃ¨ce jointe.</p>
                )}
              </div>
            </section>
          )}

          {result && !loading && (
            <div id="agents">
              <AnalysisResult result={result} />
            </div>
          )}

          {!claim && !result && !loading && !error && (
            <div className="empty-dashboard">
              <div className="empty-icon">
                <FileSearch size={32} />
              </div>
              <h3>Bienvenue sur VeriClaim</h3>
              <p>
                Chargez un dossier pour consulter ses informations
                ou lancez directement l'analyse de dÃ©monstration.
              </p>
            </div>
          )}

          <footer className="footer">
            <span>Â© 2026 VeriClaim â€” Intelligent Insurance Claims</span>
            <span>Powered by AI & Computer Vision</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

