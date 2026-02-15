alter table public.profiles
    add column if not exists paystack_customer_code text,
    add column if not exists paystack_subscription_code text,
    add column if not exists subscription_status text default 'none',
    add column if not exists subscription_started_at timestamptz,
    add column if not exists subscription_ends_at timestamptz;

create table if not exists public.payment_events (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references auth.users(id),
    event_type text not null,
    paystack_reference text,
    amount_kobo integer,
    tier_id text,
    metadata jsonb default '{}'::jsonb,
    created_at timestamptz default now()
);

alter table public.payment_events enable row level security;

do $$
begin
    if not exists (
        select 1 from pg_policies where policyname = 'Users can read own payment events'
    ) then
        create policy "Users can read own payment events"
            on public.payment_events for select using (auth.uid() = user_id);
    end if;
end $$;
