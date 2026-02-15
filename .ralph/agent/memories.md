# Memories

## Patterns

## Decisions

## Fixes

### mem-1770840452-34e3
> honcho reads .env and strips JSON quotes from env vars. Use str type for list fields (like allowed_origins) with a property that parses comma-separated or JSON array. Don't use list[str] type directly with JSON in .env when using honcho.
<!-- tags: honcho, pydantic-settings, env | created: 2026-02-11 -->

## Context
