-- Create parsed_documents table for storing extracted text from uploads
create table public.parsed_documents (
    id uuid primary key default gen_random_uuid(),
    upload_id uuid not null references public.uploads(id) on delete cascade,
    extracted_text text not null default '',
    word_count integer not null default 0
        check (word_count >= 0),
    page_count integer not null default 0
        check (page_count >= 0),
    parse_quality_score float
        check (parse_quality_score is null or (parse_quality_score >= 0.0 and parse_quality_score <= 1.0)),
    parsing_duration_ms integer
        check (parsing_duration_ms is null or parsing_duration_ms >= 0),
    error_message text,
    created_at timestamptz not null default now()
);

-- Indexes
create index idx_parsed_documents_upload_id on parsed_documents(upload_id);

-- Enable RLS
alter table public.parsed_documents enable row level security;

create policy "Users can view own parsed documents"
    on parsed_documents for select to authenticated
    using (
        exists (
            select 1 from public.uploads
            where uploads.id = parsed_documents.upload_id
            and uploads.user_id = (select auth.uid())
        )
    );
