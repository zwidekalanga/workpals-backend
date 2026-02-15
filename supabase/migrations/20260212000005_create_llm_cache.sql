-- Create llm_cache table for semantic LLM response caching via pgvector
-- Backend-only resource: no RLS (accessed via service role key)
create table public.llm_cache (
    id uuid primary key default gen_random_uuid(),
    request_hash text not null unique,
        -- SHA-256 of normalized input text (exact-match dedup before vector search)
    embedding vector(1536) not null,
        -- openai/text-embedding-3-small output
    operation text not null,
        -- 'jd_normalization' | future: 'cv_structure', 'match_scoring'
    response jsonb not null,
        -- cached LLM output (NormalizedJD, etc.)
    model_id text not null,
        -- model used to generate the response
    embedding_model text not null default 'openai/text-embedding-3-small',
    hit_count integer not null default 0,
    last_hit_at timestamptz,
    expires_at timestamptz not null default (now() + interval '30 days'),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- HNSW index for fast cosine similarity search
-- m=16: connections per node (higher = better recall, more memory)
-- ef_construction=64: build-time search width (higher = better index quality)
create index idx_llm_cache_embedding on llm_cache
    using hnsw (embedding vector_cosine_ops) with (m = 16, ef_construction = 64);

-- Supporting indexes
create index idx_llm_cache_operation on llm_cache(operation);
create index idx_llm_cache_expires on llm_cache(expires_at);
create index idx_llm_cache_hash on llm_cache(request_hash);

-- Updated_at trigger
create trigger on_llm_cache_updated
    before update on public.llm_cache
    for each row execute function public.handle_updated_at();

-- Supabase RPC function for similarity search
create or replace function match_llm_cache(
    query_embedding vector(1536),
    query_operation text,
    similarity_threshold float default 0.95,
    match_limit int default 1
)
returns table (
    id uuid,
    response jsonb,
    similarity float
)
language sql stable
as $$
    select
        llm_cache.id,
        llm_cache.response,
        1 - (llm_cache.embedding <=> query_embedding) as similarity
    from llm_cache
    where llm_cache.operation = query_operation
        and llm_cache.expires_at > now()
        and (llm_cache.embedding <=> query_embedding) < (1 - similarity_threshold)
    order by llm_cache.embedding <=> query_embedding
    limit match_limit;
$$;

-- RPC function to record a cache hit (increment counter)
create or replace function record_cache_hit(cache_id uuid)
returns void
language sql
as $$
    update llm_cache
    set hit_count = hit_count + 1,
        last_hit_at = now()
    where id = cache_id;
$$;
