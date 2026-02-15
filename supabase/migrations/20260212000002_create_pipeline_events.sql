-- Create pipeline_events table for real-time progress tracking
-- Each pipeline stage inserts rows here; frontend subscribes via Supabase Realtime
create table public.pipeline_events (
    id uuid primary key default gen_random_uuid(),
    pipeline_run_id uuid not null references public.pipeline_runs(id) on delete cascade,
    stage text not null
        check (stage in (
            'parsing_jd', 'parsing_cv',
            'normalizing', 'structuring',
            -- Phase 3+ stages (reserved):
            'scoring', 'evidence', 'patching',
            'explaining', 'readiness', 'strategy', 'questions'
        )),
    status text not null
        check (status in ('started', 'completed', 'failed', 'cancelled')),
    job_id text,
    job_try integer,
    error text,
    metadata jsonb not null default '{}',
    created_at timestamptz not null default now()
);

-- Indexes
create index idx_pipeline_events_run on pipeline_events(pipeline_run_id, created_at);
create index idx_pipeline_events_status on pipeline_events(pipeline_run_id, status);

-- Enable RLS
alter table public.pipeline_events enable row level security;

create policy "Users can view own pipeline events"
    on pipeline_events for select to authenticated
    using (
        exists (
            select 1 from public.pipeline_runs
            where pipeline_runs.id = pipeline_events.pipeline_run_id
            and pipeline_runs.user_id = (select auth.uid())
        )
    );

-- Enable Supabase Realtime for this table
alter publication supabase_realtime add table pipeline_events;
