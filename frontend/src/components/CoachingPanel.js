import { memo } from "react";

function formatConfidence(value) {
  if (value == null || !Number.isFinite(Number(value))) return null;
  const pct = value <= 1 ? Math.round(value * 100) : Math.round(value);
  return `${Math.max(0, Math.min(100, pct))}% confidence`;
}

function CoachingPanel({ tips, limitations, comparison, onSeek }) {
  const safeTips = Array.isArray(tips) ? tips : [];
  const safeLimitations = Array.isArray(limitations) ? limitations.filter(Boolean) : [];
  const onlyPlaceholder =
    safeTips.length > 0 && safeTips.every((tip) => tip.source === "placeholder");

  const summaryText = (() => {
    if (onlyPlaceholder) {
      return "Placeholder coaching cues are shown below because full biomechanical tips were not generated for this run.";
    }
    if (comparison?.reference_profile_name && safeTips.length > 0) {
      return `${safeTips.length} grounded coaching focus ${
        safeTips.length === 1 ? "point" : "points"
      } against ${comparison.reference_profile_name}.`;
    }
    if (safeTips.length > 0) {
      return `${safeTips.length} coaching ${
        safeTips.length === 1 ? "note" : "notes"
      } grounded in your shot replay.`;
    }
    return "No specific coaching adjustments flagged for this shot.";
  })();

  return (
    <article className="panel coaching-panel">
      <p className="eyebrow">Coaching analysis</p>
      <h2>Coaching summary</h2>
      <p className="coaching-summary">{summaryText}</p>

      {safeLimitations.length > 0 ? (
        <div className="limitations-callout" role="note">
          <strong>Measurement limitations & caveats</strong>
          <ul>
            {safeLimitations.map((item, idx) => (
              <li key={`${idx}-${item}`}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {onlyPlaceholder ? (
        <ul className="tip-list">
          <li className="tip-card">
            <strong>Elbow bend</strong>
            <p>How straight the shooting arm extends into the lift and release.</p>
          </li>
          <li className="tip-card">
            <strong>Release height</strong>
            <p>Where the wrist sits when the ball leaves the shooting hand.</p>
          </li>
          <li className="tip-card">
            <strong>Follow-through</strong>
            <p>Holding the shooting arm high and relaxed after release.</p>
          </li>
        </ul>
      ) : safeTips.length > 0 ? (
        <ul className="tip-list">
          {safeTips.map((tip, idx) => {
            const confLabel = formatConfidence(tip.confidence);
            const hasTimestamp =
              tip.replay_timestamp_s != null &&
              Number.isFinite(Number(tip.replay_timestamp_s));
            const heading = tip.title || tip.criterion;
            return (
              <li key={`${idx}-${heading || tip.text}`} className="tip-card">
                <div className="tip-head">
                  <div>
                    {heading ? <strong className="tip-title">{heading}</strong> : null}
                  </div>
                  <div className="tip-badges">
                    {confLabel ? (
                      <span className="status-badge badge-neutral">{confLabel}</span>
                    ) : null}
                    {hasTimestamp && onSeek ? (
                      <button
                        type="button"
                        className="jump-btn"
                        onClick={() => onSeek(Number(tip.replay_timestamp_s))}
                      >
                        Jump to {Number(tip.replay_timestamp_s).toFixed(2)}s replay
                      </button>
                    ) : null}
                  </div>
                </div>
                <p className="tip-body">{tip.text}</p>
                {tip.drill ? (
                  <p className="tip-drill">
                    <strong>Drill:</strong> {tip.drill}
                  </p>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : null}
    </article>
  );
}

export default memo(CoachingPanel);
