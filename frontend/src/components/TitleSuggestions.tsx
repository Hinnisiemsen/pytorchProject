interface Props {
  suggestions: string[];
  selected: string | null;
  onSelect: (title: string) => void;
  loading?: boolean;
}

export function TitleSuggestions({ suggestions, selected, onSelect, loading }: Props) {
  if (loading) {
    return <div className="card">Generiere Titelvorschläge…</div>;
  }

  if (!suggestions.length) {
    return null;
  }

  return (
    <div className="grid">
      {suggestions.map((title) => (
        <button
          key={title}
          type="button"
          className="card"
          onClick={() => onSelect(title)}
          style={{
            width: "100%",
            textAlign: "left",
            borderColor: selected === title ? "var(--accent)" : undefined,
            background: selected === title ? "rgba(252, 76, 2, 0.08)" : undefined,
          }}
        >
          {title}
        </button>
      ))}
    </div>
  );
}
