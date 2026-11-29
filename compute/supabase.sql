-- Apply to a dedicated Supabase project using its SQL editor.
-- Keep these limits in sync with streamlit/compute_broker.py.
begin;

create schema if not exists pyfei_compute;
revoke all on schema pyfei_compute from public, anon, authenticated, service_role;

create table if not exists pyfei_compute.jobs (
    id uuid primary key default pg_catalog.gen_random_uuid(),
    job jsonb,
    status text not null default 'queued' check (status in ('queued', 'running', 'done', 'failed')),
    created timestamptz not null,
    token uuid,
    lease timestamptz,
    finished timestamptz,
    result jsonb,
    error text
);

create table if not exists pyfei_compute.worker (
    id integer primary key check (id = 1),
    seen timestamptz not null
);

alter table pyfei_compute.jobs enable row level security;
alter table pyfei_compute.worker enable row level security;
revoke all on pyfei_compute.jobs, pyfei_compute.worker from public, anon, authenticated, service_role;

create or replace function pyfei_compute.expire_jobs()
returns timestamptz
language plpgsql
set search_path = ''
as $$
declare
    v_now timestamptz;
begin
    -- Keep expiration, queue size, and job claiming in one serial transaction.
    perform pg_catalog.pg_advisory_xact_lock(62356989237::bigint);
    v_now := pg_catalog.clock_timestamp();
    update pyfei_compute.jobs
    set status = 'failed', job = null, finished = v_now, error = 'The queued job expired.'
    where status = 'queued' and created <= v_now - interval '15 minutes';

    update pyfei_compute.jobs
    set status = 'failed', job = null, finished = v_now, token = null, lease = null,
        error = 'The computer did not finish before its job lease expired.'
    where status = 'running' and lease <= v_now;

    delete from pyfei_compute.jobs where finished <= v_now - interval '1 hour';
    return v_now;
end;
$$;

create or replace function pyfei_compute.trim_history()
returns void
language sql
set search_path = ''
as $$
    delete from pyfei_compute.jobs where id in (
        select id from pyfei_compute.jobs where finished is not null
        order by finished desc, id desc offset 24
    );
$$;

create or replace function public.pyfei_submit(p_job text)
returns uuid
language plpgsql security definer
set search_path = ''
as $$
declare
    v_now timestamptz;
    v_id uuid;
begin
    if p_job is null or pg_catalog.octet_length(p_job) > 2097152 then
        raise exception 'The compute job must be a JSON object within 2 MiB.' using errcode = '22023';
    end if;
    if pg_catalog.jsonb_typeof(p_job::jsonb) is distinct from 'object' then
        raise exception 'The compute job must be a JSON object within 2 MiB.' using errcode = '22023';
    end if;
    v_now := pyfei_compute.expire_jobs();
    if (select count(*) from pyfei_compute.jobs where finished is null) >= 3 then
        raise exception 'The PC compute queue is full.' using errcode = 'PFE01';
    end if;
    -- Embed the text as a JSON string so job identity survives database storage.
    insert into pyfei_compute.jobs (job, created) values (pg_catalog.to_jsonb(p_job), v_now) returning id into v_id;
    perform pyfei_compute.trim_history();
    return v_id;
end;
$$;

create or replace function public.pyfei_claim(p_lease_seconds integer)
returns jsonb
language plpgsql security definer
set search_path = ''
as $$
declare
    v_now timestamptz;
    v_id uuid;
    v_job jsonb;
    v_token uuid;
begin
    if p_lease_seconds is null or p_lease_seconds < 5 or p_lease_seconds > 3600 then
        raise exception 'The worker lease must be between 5 and 3600 seconds.' using errcode = '22023';
    end if;
    v_now := pyfei_compute.expire_jobs();
    perform pyfei_compute.trim_history();
    select id, job into v_id, v_job
    from pyfei_compute.jobs where status = 'queued' order by created, id limit 1;
    if v_id is null then
        return null;
    end if;
    v_token := pg_catalog.gen_random_uuid();
    update pyfei_compute.jobs
    set status = 'running', token = v_token, lease = v_now + p_lease_seconds * interval '1 second'
    where id = v_id;
    return pg_catalog.jsonb_build_object('id', v_id, 'token', v_token, 'job', v_job);
end;
$$;

create or replace function public.pyfei_complete(p_id uuid, p_token uuid, p_result jsonb, p_error text)
returns boolean
language plpgsql security definer
set search_path = ''
as $$
declare
    v_now timestamptz;
    v_updated integer;
begin
    if (p_result is null) = (p_error is null)
       or (p_result is not null and (pg_catalog.jsonb_typeof(p_result) is distinct from 'object'
                                    or pg_catalog.octet_length(p_result::text) > 6291456))
       or (p_error is not null and (pg_catalog.btrim(p_error) = '' or pg_catalog.octet_length(p_error) > 512)) then
        raise exception 'Provide a result within 6 MiB or a nonempty error message.' using errcode = '22023';
    end if;
    v_now := pyfei_compute.expire_jobs();
    update pyfei_compute.jobs
    set status = case when p_error is null then 'done' else 'failed' end,
        finished = v_now, result = p_result, error = p_error, token = null, lease = null, job = null
    where id = p_id and status = 'running' and token = p_token;
    get diagnostics v_updated = row_count;
    perform pyfei_compute.trim_history();
    return v_updated = 1;
end;
$$;

create or replace function public.pyfei_status(p_id uuid)
returns jsonb
language plpgsql security definer
set search_path = ''
as $$
begin
    perform pyfei_compute.expire_jobs();
    perform pyfei_compute.trim_history();
    return (select pg_catalog.jsonb_build_object('status', status, 'result', result, 'error', error)
            from pyfei_compute.jobs where id = p_id);
end;
$$;

create or replace function public.pyfei_heartbeat()
returns boolean
language plpgsql security definer
set search_path = ''
as $$
declare
    v_now timestamptz;
begin
    v_now := pyfei_compute.expire_jobs();
    perform pyfei_compute.trim_history();
    insert into pyfei_compute.worker (id, seen) values (1, v_now)
        on conflict(id) do update set seen = excluded.seen;
    return true;
end;
$$;

create or replace function public.pyfei_online()
returns boolean
language sql security definer
set search_path = ''
as $$
    select exists (
        select 1 from pyfei_compute.worker where id = 1
        and seen >= pg_catalog.clock_timestamp() - interval '35 seconds'
    );
$$;

revoke all on function pyfei_compute.expire_jobs(), pyfei_compute.trim_history()
    from public, anon, authenticated, service_role;

revoke all on function public.pyfei_submit(text), public.pyfei_claim(integer),
    public.pyfei_complete(uuid, uuid, jsonb, text), public.pyfei_status(uuid),
    public.pyfei_heartbeat(), public.pyfei_online() from public, anon, authenticated;

grant execute on function public.pyfei_submit(text), public.pyfei_claim(integer),
    public.pyfei_complete(uuid, uuid, jsonb, text), public.pyfei_status(uuid),
    public.pyfei_heartbeat(), public.pyfei_online() to service_role;

commit;
