-- Create usage_tracking table for per-user monthly analysis counts
create table public.usage_tracking (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references public.profiles(id) on delete cascade,
    period_start date not null,
    period_end date not null,
    analyses_used integer not null default 0
        check (analyses_used >= 0),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    unique (user_id, period_start)
);

-- Indexes
create index idx_usage_tracking_user_period
    on usage_tracking(user_id, period_start desc);

-- Reuse existing handle_updated_at() trigger function
create trigger on_usage_tracking_updated
    before update on public.usage_tracking
    for each row execute function public.handle_updated_at();

-- Enable RLS
alter table public.usage_tracking enable row level security;

create policy "Users can view own usage"
    on usage_tracking for select to authenticated
    using ( (select auth.uid()) = user_id );
