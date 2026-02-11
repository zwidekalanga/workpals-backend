-- Create profiles table
create table public.profiles (
    id uuid primary key references auth.users(id) on delete cascade,
    full_name text,
    email text,
    avatar_url text,
    subscription_tier text not null default 'free'
        check (subscription_tier in ('free', 'pro', 'enterprise')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- Index for RLS performance
create index idx_profiles_id on profiles(id);

-- Auto-update updated_at on row changes
create or replace function public.handle_updated_at()
returns trigger as $$
begin
    new.updated_at = now();
    return new;
end;
$$ language plpgsql;

create trigger on_profiles_updated
    before update on public.profiles
    for each row execute function public.handle_updated_at();

-- Auto-create profile on user signup
create or replace function public.handle_new_user()
returns trigger as $$
begin
    insert into public.profiles (id, full_name, email, avatar_url)
    values (
        new.id,
        coalesce(new.raw_user_meta_data ->> 'full_name', ''),
        coalesce(new.raw_user_meta_data ->> 'email', new.email),
        coalesce(new.raw_user_meta_data ->> 'avatar_url', '')
    );
    return new;
end;
$$ language plpgsql security definer;

create trigger on_auth_user_created
    after insert on auth.users
    for each row execute function public.handle_new_user();

-- Enable RLS
alter table public.profiles enable row level security;

create policy "Users can view own profile"
    on profiles for select to authenticated
    using ( (select auth.uid()) = id );

create policy "Users can insert own profile"
    on profiles for insert to authenticated
    with check ( (select auth.uid()) = id );

create policy "Users can update own profile"
    on profiles for update to authenticated
    using ( (select auth.uid()) = id )
    with check ( (select auth.uid()) = id );
