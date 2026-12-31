-- How often processing was started. A document that keeps ending the process is given up on.
ALTER TABLE documents ADD COLUMN attempts int NOT NULL DEFAULT 0;

-- An agent run adds up what its model calls cost, including those that never completed.
CREATE INDEX llm_requests_run ON llm_requests (run_id) WHERE run_id IS NOT NULL;
