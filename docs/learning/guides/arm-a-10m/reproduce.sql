-- Run from this guide's directory: sqlite3 :memory: < reproduce.sql
.bail on
CREATE TABLE timing (
  round INTEGER NOT NULL CHECK (round IN (1, 2)),
  engine TEXT NOT NULL CHECK (engine IN ('target_only', 'native_mtp', 'A')),
  bucket TEXT NOT NULL CHECK (bucket IN ('batch001_validation', 'code', 'chat', 'long_context_4k_48k')),
  concurrency INTEGER NOT NULL CHECK (concurrency IN (1, 4, 16, 32)),
  requests INTEGER NOT NULL CHECK (requests = 32),
  output_tokens INTEGER NOT NULL CHECK (output_tokens BETWEEN requests AND 64 * requests),
  elapsed_seconds REAL NOT NULL CHECK (elapsed_seconds > 0),
  proposed INTEGER NOT NULL CHECK (proposed >= 0),
  accepted INTEGER NOT NULL CHECK (accepted BETWEEN 0 AND proposed),
  cycles INTEGER NOT NULL CHECK (cycles >= 0),
  completion_classes TEXT NOT NULL CHECK (length(completion_classes) = requests AND completion_classes NOT GLOB '*[^0-5]*'),
  PRIMARY KEY (round, engine, bucket, concurrency),
  CHECK ((engine = 'target_only' AND proposed = 0 AND cycles = 0) OR
         (engine <> 'target_only' AND cycles > 0 AND proposed BETWEEN 1 AND cycles * CASE engine WHEN 'A' THEN 8 ELSE 1 END))
) STRICT;
.import --csv --skip 1 evidence/timings.csv timing
CREATE TABLE complete_grid (cells INTEGER NOT NULL CHECK (cells = 96)) STRICT;
INSERT INTO complete_grid SELECT count(*) FROM timing;

CREATE VIEW measured AS SELECT *,
  CASE bucket WHEN 'batch001_validation' THEN 'validation (32)' ELSE 'historical (96)' END AS workload
  FROM timing;
.headers on
.mode column
.print 'Throughput and acceptance across both rounds'
SELECT workload, engine, round(1.0 * sum(output_tokens) / sum(elapsed_seconds), 1) AS output_tokens_per_s,
       CASE WHEN engine <> 'target_only' THEN sum(accepted) END AS accepted_tokens,
       CASE WHEN engine <> 'target_only' THEN sum(proposed) END AS proposals,
       round(100.0 * sum(accepted) / nullif(sum(proposed), 0), 2) AS accepted_pct,
       round(1.0 * sum(accepted) / nullif(sum(cycles), 0), 3) AS accepted_per_cycle
  FROM measured GROUP BY workload, engine ORDER BY workload DESC, engine;
.print ''
.print 'Separate rounds on the 32 validation prompts'
SELECT round, engine, round(1.0 * sum(output_tokens) / sum(elapsed_seconds), 1) AS output_tokens_per_s
  FROM measured WHERE bucket = 'batch001_validation'
  GROUP BY round, engine ORDER BY round, engine;
.print ''
.print 'Exact completion agreement against target-only'
-- Compare speculative engines to the same round. For the baseline, compare round 2 to round 1.
WITH RECURSIVE slot(i) AS (VALUES(1) UNION ALL SELECT i + 1 FROM slot WHERE i < 32)
SELECT m.workload, m.engine,
       sum(substr(m.completion_classes, i, 1) = substr(t.completion_classes, i, 1)) AS identical,
       count(*) AS comparisons
  FROM measured AS m JOIN timing AS t ON t.engine = 'target_only' AND t.bucket = m.bucket
       AND t.concurrency = m.concurrency AND t.round = CASE m.engine WHEN 'target_only' THEN 1 ELSE m.round END
  CROSS JOIN slot WHERE m.engine <> 'target_only' OR m.round = 2
  GROUP BY m.workload, m.engine ORDER BY m.workload DESC, m.engine;
