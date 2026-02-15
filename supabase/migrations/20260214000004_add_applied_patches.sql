alter table public.match_reports add column if not exists applied_patches jsonb default '[]'::jsonb;
