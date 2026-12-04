import { memo } from "react";

const FEATURE_LABELS = {
  mean_elbow_angle: "Mean elbow angle",
  wrist_height_range: "Wrist height range",
};

const PROVENANCE_LABELS = {
  mhr_multiview: "Multi-view 3D (MHR)",
  sam3d_single_view: "Single-view 3D (SAM3D)",
  real_reconstruction: "3D Reconstruction",
  mock_synthetic: "Synthetic demo",
};

function formatUnits(value, units) {
  if (value == null || !Number.isFinite(Number(value))) return "Unavailable";
  const num = Number(value);
  const decimals = units === "degrees" || units === "deg" || units === "°" ? 1 : 2;
  const rounded = num.toFixed(decimals);
  if (units === "degrees" || units === "deg") return `${rounded}°`;
  if (units === "metres" || units === "meters" || units === "m") return `${rounded} m`;
  if (units === "m/s" || units === "mps") return `${rounded} m/s`;
  return units ? `${rounded} ${units}` : rounded;
}

function formatSignedDelta(delta, units) {
  if (delta == null || !Number.isFinite(Number(delta))) return "—";
  const num = Number(delta);
  const sign = num > 0 ? "+" : "";
  return `${sign}${formatUnits(num, units)}`;
}

function formatConfidence(value) {
  if (value == null || !Number.isFinite(Number(value))) return null;
  const pct = value <= 1 ? Math.round(value * 100) : Math.round(value);
  return `${Math.max(0, Math.min(100, pct))}%`;
}

function bandClassName(band) {
  const normalized = String(band || "").toLowerCase().replace(/[\s-]+/g, "_");
  if (
    ["optimal", "elite", "excellent", "pass", "green", "in_range", "on_target", "within_range", "good", "target"].includes(
      normalized
    )
  ) {
    return "band-good";
  }
  if (
    ["acceptable", "close", "fair", "warning", "yellow", "amber", "slightly_off", "borderline", "moderate"].includes(
      normalized
    )
  ) {
    return "band-warn";
  }
  if (
    ["needs_work", "out_of_range", "poor", "miss", "red", "fail", "off_target", "critical"].includes(
      normalized
    )
  ) {
    return "band-alert";
  }
  return "band-neutral";
}

function formatBandLabel(band) {
  if (!band) return "—";
  return String(band).replace(/_/g, " ");
}

function scoreGradeLabel(score) {
  if (score == null || !Number.isFinite(Number(score))) return "—";
  const s = Number(score);
  if (s >= 90) return "A";
  if (s >= 80) return "B";
  if (s >= 70) return "C";
  if (s >= 60) return "D";
  return "F";
}

function MetricsDashboard({ result, onSeek }) {
  if (!result) return null;

  const comparison = result.comparison || null;
  const grades = Array.isArray(comparison?.grades) ? comparison.grades : [];
  const features = Array.isArray(result.features) ? result.features : [];
  const ballMetrics = result.ball_metrics || null;
  const privacy = result.privacy || null;
  const sync = result.synchronization || null;

  const syncConfidence = formatConfidence(sync?.overall_confidence);
  const syncCameraCount =
    sync?.cameras && typeof sync.cameras === "object" ? Object.keys(sync.cameras).length : 0;
  const ballConfidence = formatConfidence(ballMetrics?.confidence);
  const overallScore =
    comparison?.overall_score != null && Number.isFinite(Number(comparison.overall_score))
      ? Math.round(Number(comparison.overall_score))
      : null;

  const ballCards = [
    {
      key: "release_height_m",
      label: "Release Height",
      value: ballMetrics?.release_height_m,
      units: "m",
    },
    {
      key: "release_speed_mps",
      label: "Release Speed",
      value: ballMetrics?.release_speed_mps,
      units: "m/s",
    },
    {
      key: "release_angle_deg",
      label: "Release Angle",
      value: ballMetrics?.release_angle_deg,
      units: "degrees",
    },
    {
      key: "apex_height_m",
      label: "Apex Height",
      value: ballMetrics?.apex_height_m,
      units: "m",
    },
  ];

  return (
    <div className="metrics-dashboard">
      <article className="panel">
        <div className="dashboard-top">
          <div className="grade-hero">
            <div className="grade-ring" aria-label="Overall shot grade">
              <span className="grade-letter">
                {overallScore != null ? scoreGradeLabel(overallScore) : "—"}
              </span>
              {overallScore != null ? (
                <span className="grade-score">{overallScore}/100</span>
              ) : null}
            </div>
            <div>
              <p className="eyebrow">Reference comparison</p>
              <h2>
                {comparison?.reference_profile_name || "Biomechanical Metrics"}
              </h2>
              {result.provenance ? (
                <span className="hint">
                  Pipeline: {PROVENANCE_LABELS[result.provenance] || result.provenance}
                </span>
              ) : null}
            </div>
          </div>

          <div className="status-badges">
            {privacy ? (
              <span
                className={`status-badge ${privacy.anonymized ? "badge-privacy" : "badge-neutral"}`}
                title={privacy.summary || undefined}
              >
                {privacy.anonymized
                  ? "Faces anonymized in-memory"
                  : privacy.summary || "Privacy checked"}
              </span>
            ) : null}
            {syncConfidence ? (
              <span className="status-badge badge-sync">
                Sync confidence: {syncConfidence}
                {syncCameraCount > 0 ? ` (${syncCameraCount} cams)` : ""}
              </span>
            ) : null}
          </div>
        </div>
        {privacy?.summary && privacy.anonymized ? (
          <p className="hint">{privacy.summary}</p>
        ) : null}
      </article>

      {ballMetrics ? (
        <article className="panel">
          <div className="section-head">
            <h2>Ball flight metrics</h2>
            <div className="section-head-actions">
              {ballConfidence ? (
                <span className="status-badge badge-neutral">
                  Ball confidence: {ballConfidence}
                </span>
              ) : null}
              {onSeek && ballMetrics.release_timestamp_s != null ? (
                <button
                  type="button"
                  className="jump-btn"
                  onClick={() => onSeek(ballMetrics.release_timestamp_s)}
                >
                  Release @ {Number(ballMetrics.release_timestamp_s).toFixed(2)}s
                </button>
              ) : null}
            </div>
          </div>
          <div className="ball-cards">
            {ballCards.map((card) => (
              <div key={card.key} className="metric-card">
                <span className="metric-card-label">{card.label}</span>
                <strong className="metric-card-value">
                  {formatUnits(card.value, card.units)}
                </strong>
              </div>
            ))}
          </div>
        </article>
      ) : null}

      <article className="panel">
        <h2>{grades.length > 0 ? "Criterion grading" : "Shot measurements"}</h2>
        {grades.length > 0 ? (
          <div className="table-wrap">
            <table className="grades-table">
              <thead>
                <tr>
                  <th>Criterion</th>
                  <th>Player</th>
                  <th>Target / Range</th>
                  <th>Delta</th>
                  <th>Band</th>
                  <th>Confidence / Notes</th>
                </tr>
              </thead>
              <tbody>
                {grades.map((grade) => {
                  const conf = formatConfidence(grade.confidence);
                  const hasRange =
                    grade.acceptable_min != null && grade.acceptable_max != null;
                  return (
                    <tr key={grade.feature_name}>
                      <td>
                        <strong>
                          {grade.display_name ||
                            FEATURE_LABELS[grade.feature_name] ||
                            grade.feature_name}
                        </strong>
                        {onSeek && grade.replay_timestamp_s != null ? (
                          <div>
                            <button
                              type="button"
                              className="inline-seek"
                              onClick={() => onSeek(grade.replay_timestamp_s)}
                            >
                              @ {Number(grade.replay_timestamp_s).toFixed(2)}s
                            </button>
                          </div>
                        ) : null}
                      </td>
                      <td>{formatUnits(grade.player_value, grade.units)}</td>
                      <td>
                        <div>{formatUnits(grade.reference_target, grade.units)}</div>
                        {hasRange ? (
                          <span className="hint">
                            {formatUnits(grade.acceptable_min, grade.units)} –{" "}
                            {formatUnits(grade.acceptable_max, grade.units)}
                          </span>
                        ) : null}
                      </td>
                      <td>{formatSignedDelta(grade.delta, grade.units)}</td>
                      <td>
                        <span className={`band-badge ${bandClassName(grade.band)}`}>
                          {formatBandLabel(grade.band)}
                        </span>
                      </td>
                      <td>
                        {conf ? <span>{conf}</span> : <span>—</span>}
                        {grade.caveat ? (
                          <span className="hint">{grade.caveat}</span>
                        ) : null}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="fallback-features">
            {features.length === 0 ? (
              <p className="hint">No measurements available for this session.</p>
            ) : (
              features.map((feature) => (
                <p key={feature.name} className="feature-row">
                  <strong>{FEATURE_LABELS[feature.name] || feature.name}:</strong>{" "}
                  <span>
                    {feature.valid && feature.value != null
                      ? formatUnits(feature.value, feature.units)
                      : "Unavailable"}
                  </span>
                </p>
              ))
            )}
          </div>
        )}
      </article>
    </div>
  );
}

export default memo(MetricsDashboard);
