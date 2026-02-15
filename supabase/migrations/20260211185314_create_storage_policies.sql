-- Storage RLS policies for the documents bucket
-- Users can only access files in their own folder: {user_id}/...

create policy "Users can upload to own folder"
    on storage.objects for insert to authenticated
    with check (
        bucket_id = 'documents'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    );

create policy "Users can read own files"
    on storage.objects for select to authenticated
    using (
        bucket_id = 'documents'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    );

create policy "Users can update own files"
    on storage.objects for update to authenticated
    using (
        bucket_id = 'documents'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    );

create policy "Users can delete own files"
    on storage.objects for delete to authenticated
    using (
        bucket_id = 'documents'
        and (storage.foldername(name))[1] = (select auth.uid())::text
    );
