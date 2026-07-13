import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Activity, api } from "../api/client";
import { ActivityCard } from "../components/ActivityCard";
import { TitleSuggestions } from "../components/TitleSuggestions";

interface Props {
  athleteId?: number;
}

export function GenerateTitle({ athleteId }: Props) {
  const { id } = useParams<{ id: string }>();
  const activityId = Number(id);
  const [activity, setActivity] = useState<Activity | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .activities(athleteId)
      .then((items) => setActivity(items.find((a) => a.id === activityId) || null))
      .catch((err) => setError(err.message));
  }, [activityId, athleteId]);

  const generate = async () => {
    setLoading(true);
    setError(null);
    setMessage(null);
    try {
      const result = await api.generateTitle(activityId);
      setSuggestions(result.suggestions);
      setSelected(result.suggestions[0] || null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Generierung fehlgeschlagen");
    } finally {
      setLoading(false);
    }
  };

  const saveToStrava = async () => {
    if (!selected) return;
    setSaving(true);
    setError(null);
    try {
      const updated = await api.updateTitle(activityId, selected, athleteId);
      setActivity(updated);
      setMessage(`Titel „${selected}" in Strava gespeichert.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Speichern fehlgeschlagen");
    } finally {
      setSaving(false);
    }
  };

  if (!activity) {
    return (
      <div>
        <Link to="/">← Zurück</Link>
        <div className="card" style={{ marginTop: "1rem" }}>
          {error ? <div className="error">{error}</div> : "Aktivität wird geladen…"}
        </div>
      </div>
    );
  }

  return (
    <div>
      <Link to="/">← Zurück zur Übersicht</Link>
      <div style={{ marginTop: "1rem" }}>
        <ActivityCard activity={activity} />
      </div>

      <div style={{ marginTop: "1.5rem", display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
        <button type="button" className="btn-primary" onClick={generate} disabled={loading}>
          {loading ? "Generiere…" : "Titel generieren"}
        </button>
        {selected && (
          <>
            <button type="button" className="btn-secondary" onClick={() => navigator.clipboard.writeText(selected)}>
              Kopieren
            </button>
            <button type="button" className="btn-primary" onClick={saveToStrava} disabled={saving}>
              {saving ? "Speichere…" : "In Strava speichern"}
            </button>
          </>
        )}
      </div>

      {message && <div className="success-msg" style={{ marginTop: "1rem" }}>{message}</div>}
      {error && <div className="error" style={{ marginTop: "1rem" }}>{error}</div>}

      <div style={{ marginTop: "1.5rem" }}>
        <h3>Titelvorschläge</h3>
        <TitleSuggestions
          suggestions={suggestions}
          selected={selected}
          onSelect={setSelected}
          loading={loading}
        />
      </div>
    </div>
  );
}
