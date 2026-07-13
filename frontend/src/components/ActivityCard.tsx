import { Activity, formatDate, formatDistance, formatDuration } from "../api/client";

interface Props {
  activity: Activity;
  selected?: boolean;
  onSelect?: () => void;
}

export function ActivityCard({ activity, selected, onSelect }: Props) {
  return (
    <button
      type="button"
      className="card"
      onClick={onSelect}
      style={{
        width: "100%",
        textAlign: "left",
        cursor: onSelect ? "pointer" : "default",
        borderColor: selected ? "var(--accent)" : undefined,
        background: selected ? "var(--surface-hover)" : undefined,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", gap: "1rem" }}>
        <div>
          <strong>{activity.name || "Unbenannte Aktivität"}</strong>
          <div style={{ color: "var(--muted)", fontSize: "0.85rem", marginTop: "0.35rem" }}>
            {formatDate(activity.start_date_local)} · {activity.sport_type || activity.activity_type || "Ride"}
          </div>
        </div>
        <div style={{ textAlign: "right", color: "var(--muted)", fontSize: "0.85rem" }}>
          <div>{formatDistance(activity.distance)}</div>
          <div>{formatDuration(activity.moving_time)}</div>
          {activity.total_elevation_gain ? <div>{Math.round(activity.total_elevation_gain)} hm</div> : null}
        </div>
      </div>
    </button>
  );
}
