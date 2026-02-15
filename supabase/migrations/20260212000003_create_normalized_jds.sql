-- Create normalized_jds table for structured JD normalization output (Issue 2)
create table public.normalized_jds (
    id uuid primary key default gen_random_uuid(),
    parsed_document_id uuid not null references public.parsed_documents(id) on delete cascade,
    pipeline_run_id uuid references public.pipeline_runs(id),
    clean_text text not null,
    detected_sections jsonb not null default '[]',
        -- [{ name, content, confidence, detection_method }]
    ai_summary text,
    tone text
        check (tone in ('formal', 'friendly', 'technical', 'startup_casual')),
    seniority_level text,
    skill_clusters jsonb not null default '[]',
        -- [{ cluster, skills: [{ name, category, required }] }]
    detection_method text not null
        check (detection_method in ('rule_based', 'hybrid', 'llm')),
    confidence_scores jsonb,
        -- { overall, sections, skills, seniority, tone }
    model_used text,
    token_usage jsonb,
        -- { prompt_tokens, completion_tokens, total_tokens, cost }
    created_at timestamptz not null default now()
);

-- Indexes
create index idx_normalized_jds_parsed on normalized_jds(parsed_document_id);
create index idx_normalized_jds_pipeline on normalized_jds(pipeline_run_id);

-- Enable RLS
alter table public.normalized_jds enable row level security;

create policy "Users can view own normalized JDs"
    on normalized_jds for select to authenticated
    using (
        exists (
            select 1 from public.parsed_documents pd
            join public.uploads u on pd.upload_id = u.id
            where pd.id = normalized_jds.parsed_document_id
            and u.user_id = (select auth.uid())
        )
    );
