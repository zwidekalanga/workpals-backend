-- Enable pgcrypto for gen_random_bytes
CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA extensions;

-- Add short_id column for URL-safe, obfuscated pipeline references
ALTER TABLE public.pipeline_runs
  ADD COLUMN short_id text;

-- Backfill existing rows with random 11-char base64url IDs
UPDATE public.pipeline_runs
  SET short_id = substr(
    replace(replace(encode(extensions.gen_random_bytes(8), 'base64'), '+', '-'), '/', '_'),
    1, 11
  )
  WHERE short_id IS NULL;

-- Now enforce NOT NULL + unique
ALTER TABLE public.pipeline_runs
  ALTER COLUMN short_id SET NOT NULL;

CREATE UNIQUE INDEX idx_pipeline_runs_short_id ON pipeline_runs(short_id);
