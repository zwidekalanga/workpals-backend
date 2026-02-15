create table if not exists public.contact_submissions (
    id uuid primary key default gen_random_uuid(),
    name text not null,
    email text not null,
    phone text,
    message text not null,
    created_at timestamptz default now()
);
