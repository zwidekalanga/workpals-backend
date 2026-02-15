create table public.document_embeddings (
    id uuid primary key default gen_random_uuid(),
    parsed_document_id uuid not null references public.parsed_documents(id) on delete cascade,
    pipeline_run_id uuid references public.pipeline_runs(id) on delete cascade,
    chunk_text text not null,
    chunk_index integer not null,
    embedding vector(1536) not null,
    created_at timestamptz not null default now()
);

create index idx_doc_embeddings_doc on document_embeddings(parsed_document_id);
create index idx_doc_embeddings_run on document_embeddings(pipeline_run_id);
create index idx_doc_embeddings_hnsw on document_embeddings using hnsw (embedding vector_cosine_ops);

-- RPC function for semantic similarity search against CV chunks
create or replace function match_document_embeddings(
    query_embedding vector(1536),
    query_pipeline_run_id uuid,
    match_limit int default 3,
    similarity_threshold float default 0.3
)
returns table (
    id uuid,
    chunk_text text,
    chunk_index integer,
    similarity float
)
language sql stable
as $$
    select
        document_embeddings.id,
        document_embeddings.chunk_text,
        document_embeddings.chunk_index,
        1 - (document_embeddings.embedding <=> query_embedding) as similarity
    from document_embeddings
    where document_embeddings.pipeline_run_id = query_pipeline_run_id
        and (document_embeddings.embedding <=> query_embedding) < (1 - similarity_threshold)
    order by document_embeddings.embedding <=> query_embedding
    limit match_limit;
$$;
