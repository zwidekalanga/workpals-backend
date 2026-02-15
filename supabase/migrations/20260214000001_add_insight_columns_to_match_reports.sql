alter table public.match_reports
    add column fix_patches jsonb,
    add column explanations jsonb,
    add column readiness_summary jsonb,
    add column career_strategy jsonb,
    add column hiring_questions jsonb;
