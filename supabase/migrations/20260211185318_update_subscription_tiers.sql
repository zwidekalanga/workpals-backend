-- Add 'lite' to the subscription_tier CHECK constraint
alter table public.profiles
    drop constraint profiles_subscription_tier_check;

alter table public.profiles
    add constraint profiles_subscription_tier_check
    check (subscription_tier in ('free', 'lite', 'pro', 'enterprise'));
