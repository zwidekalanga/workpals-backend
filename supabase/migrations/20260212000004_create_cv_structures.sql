-- Create cv_structures table for structured CV extraction output (Issue 3)
create table public.cv_structures (
    id uuid primary key default gen_random_uuid(),
    parsed_document_id uuid not null references public.parsed_documents(id) on delete cascade,
    pipeline_run_id uuid references public.pipeline_runs(id),
    parsed_data jsonb not null,
        -- Full ParsedCV schema: contact, experience[], education[], skills[], seniority, etc.
    model_used text not null,
    extraction_version text not null default '1.0',
    token_usage jsonb,
        -- { prompt_tokens, completion_tokens, total_tokens, cost }
    created_at timestamptz not null default now()
);

-- Indexes
create index idx_cv_structures_parsed on cv_structures(parsed_document_id);
create index idx_cv_structures_pipeline on cv_structures(pipeline_run_id);
create index idx_cv_structures_skills on cv_structures using gin ((parsed_data -> 'skills'));
create index idx_cv_structures_seniority on cv_structures using gin ((parsed_data -> 'seniority'));

-- Enable RLS
alter table public.cv_structures enable row level security;

create policy "Users can view own CV structures"
    on cv_structures for select to authenticated
    using (
        exists (
            select 1 from public.parsed_documents pd
            join public.uploads u on pd.upload_id = u.id
            where pd.id = cv_structures.parsed_document_id
            and u.user_id = (select auth.uid())
        )
    );
