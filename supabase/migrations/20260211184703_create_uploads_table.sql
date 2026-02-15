-- Create uploads table for tracking user file uploads
create table public.uploads (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references public.profiles(id) on delete cascade,
    file_name text not null,
    file_type text not null
        check (file_type in ('pdf', 'docx', 'txt')),
    file_size_bytes bigint not null
        check (file_size_bytes > 0 and file_size_bytes <= 10485760),
    storage_path text not null,
    upload_type text not null
        check (upload_type in ('cv', 'jd')),
    status text not null default 'pending'
        check (status in ('pending', 'parsing', 'parsed', 'failed')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- Indexes
create index idx_uploads_user_id on uploads(user_id);
create index idx_uploads_status on uploads(status);
create index idx_uploads_user_created on uploads(user_id, created_at desc);

-- Reuse existing handle_updated_at() trigger function
create trigger on_uploads_updated
    before update on public.uploads
    for each row execute function public.handle_updated_at();

-- Enable RLS
alter table public.uploads enable row level security;

create policy "Users can view own uploads"
    on uploads for select to authenticated
    using ( (select auth.uid()) = user_id );

create policy "Users can create own uploads"
    on uploads for insert to authenticated
    with check ( (select auth.uid()) = user_id );

create policy "Users can update own uploads"
    on uploads for update to authenticated
    using ( (select auth.uid()) = user_id )
    with check ( (select auth.uid()) = user_id );

create policy "Users can delete own uploads"
    on uploads for delete to authenticated
    using ( (select auth.uid()) = user_id );
