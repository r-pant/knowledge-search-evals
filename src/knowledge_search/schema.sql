CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    source text NOT NULL,
    title text NOT NULL,
    access_group text NOT NULL,
    -- Number of indexed words, which BM25 uses to compare long and short documents fairly.
    length integer NOT NULL,
    -- Changes when the text or the indexing settings change.
    fingerprint text NOT NULL
);

-- How often each word stem occurs in each document. BM25 is computed from these counts.
CREATE TABLE IF NOT EXISTS terms (
    document_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
    stem text NOT NULL,
    occurrences integer NOT NULL
);
CREATE INDEX IF NOT EXISTS terms_by_stem ON terms (stem) INCLUDE (document_id, occurrences);
CREATE INDEX IF NOT EXISTS terms_by_document ON terms (document_id);

CREATE TABLE IF NOT EXISTS passages (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
    text text NOT NULL,
    embedding vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_by_document ON passages (document_id);
