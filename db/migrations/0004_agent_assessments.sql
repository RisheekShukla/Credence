-- Persistent agent assessments with human review (Phase 20).
-- The lifecycle lives here; the LangGraph checkpoint tables (created by the library's setup(),
-- run by `python -m app.db migrate` after these files) hold only the graph state, keyed by
-- thread_id = agent_assessments.id. Synthetic data and local development only.

CREATE TABLE agent_assessments (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    status           TEXT NOT NULL CHECK (status IN ('queued', 'running', 'awaiting_review', 'resuming', 'released', 'failed')),
    version          INTEGER NOT NULL DEFAULT 1,      -- bumped by every transition; reviews must name it
    request          JSONB NOT NULL,                  -- the submitted extraction results + question + window
    report           JSONB,                           -- the latest report (POST /agent/assess response shape)
    report_version   INTEGER NOT NULL DEFAULT 0,
    revisions        INTEGER NOT NULL DEFAULT 0,      -- revision requests accepted
    attempts         INTEGER NOT NULL DEFAULT 0,      -- claims since the last stable state (crash-loop bound)
    claim_token      UUID,
    lease_owner      TEXT,
    lease_expires_at TIMESTAMPTZ,
    error_code       TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    released_at      TIMESTAMPTZ,
    expires_at       TIMESTAMPTZ NOT NULL
);

CREATE INDEX agent_assessments_open ON agent_assessments (status, lease_expires_at)
    WHERE status IN ('queued', 'running', 'resuming');
CREATE INDEX agent_assessments_expiry ON agent_assessments (expires_at);

CREATE TABLE agent_assessment_reviews (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    assessment_id  UUID NOT NULL REFERENCES agent_assessments (id) ON DELETE CASCADE,
    report_version INTEGER NOT NULL,
    decision       TEXT NOT NULL CHECK (decision IN ('release', 'revise')),
    comment        TEXT,
    reviewer       TEXT NOT NULL,                     -- a label typed by the reviewer; not authenticated
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    applied_at     TIMESTAMPTZ,                       -- revise: set when the revised report is stored
    CHECK (decision = 'release' OR comment IS NOT NULL)
);

-- At most one revision request waiting to be applied per assessment: a pending comment can be
-- neither duplicated nor replaced while the agent works on it.
CREATE UNIQUE INDEX agent_assessment_reviews_one_pending ON agent_assessment_reviews (assessment_id)
    WHERE decision = 'revise' AND applied_at IS NULL;
