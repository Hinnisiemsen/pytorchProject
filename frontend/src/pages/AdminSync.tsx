import { useEffect, useState } from "react";
import { AdminStatus, api } from "../api/client";

export function AdminSync() {
  const [status, setStatus] = useState<AdminStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadStatus = () => {
    setLoading(true);
    api
      .adminStatus()
      .then(setStatus)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  };

  useEffect(loadStatus, []);

  const sync = async () => {
    setSyncing(true);
    setError(null);
    setMessage(null);
    try {
      const result = await api.syncTraining();
      setMessage(`Sync abgeschlossen: ${result.synced} Rides synchronisiert.`);
      loadStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sync fehlgeschlagen");
    } finally {
      setSyncing(false);
    }
  };

  const exportDataset = async () => {
    setExporting(true);
    setError(null);
    try {
      const result = await api.exportDataset();
      setMessage(`Dataset exportiert: ${result.dataset_path}`);
      loadStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export fehlgeschlagen");
    } finally {
      setExporting(false);
    }
  };

  if (loading) return <div className="card">Lade Admin-Status…</div>;

  return (
    <div>
      <h2 style={{ marginTop: 0 }}>Admin – Training & Sync</h2>

      {message && <div className="success-msg">{message}</div>}
      {error && <div className="error">{error}</div>}

      <div className="stats">
        <div className="stat">
          <div className="stat-label">Trainings-Account</div>
          <div className="stat-value" style={{ fontSize: "1rem" }}>
            {status?.training_account?.display_name || "–"}
          </div>
        </div>
        <div className="stat">
          <div className="stat-label">Rides in DB</div>
          <div className="stat-value">{status?.ride_count ?? 0}</div>
        </div>
        <div className="stat">
          <div className="stat-label">Modell</div>
          <div className="stat-value" style={{ fontSize: "1rem" }}>
            {status?.model_loaded ? (
              <span className="badge badge-success">Geladen</span>
            ) : (
              <span className="badge badge-warning">Fallback</span>
            )}
          </div>
        </div>
        <div className="stat">
          <div className="stat-label">Dataset</div>
          <div className="stat-value" style={{ fontSize: "0.85rem" }}>
            {status?.latest_dataset ? status.latest_dataset.split("/").pop() : "–"}
          </div>
        </div>
      </div>

      <div className="card">
        <h3 style={{ marginTop: 0 }}>Datenpipeline</h3>
        <p style={{ color: "var(--muted)" }}>
          1. Als Trainings-Account verbinden → 2. Rides synchronisieren → 3. Dataset exportieren →
          4. Modell trainieren (<code>python -m ml.train.finetune_lora</code>)
        </p>
        <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
          <a href={api.stravaLoginUrl(true)}>
            <button type="button" className="btn-secondary">Trainings-Account verbinden</button>
          </a>
          <button type="button" className="btn-primary" onClick={sync} disabled={syncing}>
            {syncing ? "Synchronisiere…" : "Rides synchronisieren"}
          </button>
          <button type="button" className="btn-secondary" onClick={exportDataset} disabled={exporting}>
            {exporting ? "Exportiere…" : "Dataset exportieren"}
          </button>
        </div>
      </div>
    </div>
  );
}
