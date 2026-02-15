-- Create pipeline_runs table for tracking analysis sessions (CV+JD pairs)
create table public.pipeline_runs (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references public.profiles(id) on delete cascade,
    cv_upload_id uuid not null references public.uploads(id),
    jd_upload_id uuid not null references public.uploads(id),
    status text not null default 'queued'
        check (status in ('queued', 'processing', 'completed', 'failed', 'cancelled')),
    error text,
    created_at timestamptz not null default now(),
    completed_at timestamptz,
    updated_at timestamptz not null default now()
);

-- Indexes
create index idx_pipeline_runs_user on pipeline_runs(user_id, created_at desc);
create index idx_pipeline_runs_status on pipeline_runs(status);

-- Updated_at trigger
create trigger on_pipeline_runs_updated
    before update on public.pipeline_runs
    for each row execute function public.handle_updated_at();

-- Enable RLS
alter table public.pipeline_runs enable row level security;

create policy "Users can view own pipeline runs"
    on pipeline_runs for select to authenticated
    using ( (select auth.uid()) = user_id );

create policy "Users can create own pipeline runs"
    on pipeline_runs for insert to authenticated
    with check ( (select auth.uid()) = user_id );

create policy "Users can update own pipeline runs"
    on pipeline_runs for update to authenticated
    using ( (select auth.uid()) = user_id )
    with check ( (select auth.uid()) = user_id );
