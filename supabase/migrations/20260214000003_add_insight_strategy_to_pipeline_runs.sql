alter table public.pipeline_runs
    add column insight_strategy text not null default 'linear';
