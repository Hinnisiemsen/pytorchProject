import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Activity, api } from "../api/client";
import { ActivityCard } from "../components/ActivityCard";

interface Props {
  athleteId?: number;
}

export function Dashboard({ athleteId }: Props) {
  const [activities, setActivities] = useState<Activity[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .activities(athleteId)
      .then(setActivities)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [athleteId]);

  if (loading) return <div className="card">Lade Aktivitäten…</div>;
  if (error) return <div className="error">{error}</div>;

  if (!activities.length) {
    return (
      <div className="empty card">
        <p>Keine Rides gefunden. Starte einen Sync im Admin-Bereich.</p>
        <Link to="/admin">Zum Admin</Link>
      </div>
    );
  }

  return (
    <div>
      <h2 style={{ marginTop: 0 }}>Deine Rides</h2>
      <div className="grid">
        {activities.map((activity) => (
          <Link key={activity.id} to={`/generate/${activity.id}`} style={{ color: "inherit" }}>
            <ActivityCard activity={activity} />
          </Link>
        ))}
      </div>
    </div>
  );
}
