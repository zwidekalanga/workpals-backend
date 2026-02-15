create table public.match_reports (
    id uuid primary key default gen_random_uuid(),
    pipeline_run_id uuid not null references public.pipeline_runs(id) on delete cascade,
    normalized_jd_id uuid not null references public.normalized_jds(id),
    cv_structure_id uuid not null references public.cv_structures(id),
    overall_score numeric(5,2) not null,
    scores jsonb not null,
    evidence jsonb not null,
    model_used text,
    token_usage jsonb,
    created_at timestamptz not null default now()
);

create index idx_match_reports_run on match_reports(pipeline_run_id);

alter table public.match_reports enable row level security;

create policy "Users can view own match reports" on match_reports for select to authenticated
    using (exists (
        select 1 from public.pipeline_runs
        where pipeline_runs.id = match_reports.pipeline_run_id
        and pipeline_runs.user_id = (select auth.uid())
    ));
