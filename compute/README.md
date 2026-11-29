# Run PyFEI on your computer

This guide is for running solves from the PyFEI Browser Workbench on your own computer. For browser-only setup and modeling, see the [Browser README](../streamlit/README.md). For the separate desktop application, see the [Studio README](../studio/README.md).

## Start the browser app and worker locally

From the repository root with Python 3.13:

```sh
python -m pip install -r streamlit/requirements.txt
python compute/local_host.py
```

Open `http://127.0.0.1:8501` on the same computer. Select **Your computer** and run a bracket or cantilever. The browser app queues the analysis, a separate Python worker solves it, and the finished displacement and stress fields appear in the viewer. `Ctrl+C` stops both processes. To stop from a second terminal, run `python compute/local_host.py --stop` with the same port and data directory. Use `--port 8502` if port 8501 is occupied. Local jobs use a SQLite database stored in `.pyfei-local/` by default.

## Connect an existing Streamlit Community Cloud site

The public Streamlit site can send jobs to your computer through a Supabase Postgres project. Your computer makes outbound HTTPS requests. It needs to be awake with the worker running. The website can still use its **Website** option when your computer is offline.

1. In a dedicated Supabase project you control, apply [`supabase.sql`](supabase.sql) in the SQL Editor. The schema grants the queue functions to the server-side service role. Check current [Supabase plan limits](https://supabase.com/pricing) for retention and capacity that come with your project.
2. From the Streamlit app’s **Settings → Secrets**, add the three settings below. Generate a strong, unique access code using a password manager. Keep the key and code in the [app’s secret settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

   ```toml
   PYFEI_COMPUTE_URL = "https://your-project-ref.supabase.co"
   PYFEI_COMPUTE_KEY = "your Supabase secret or service-role key"
   PYFEI_COMPUTE_ACCESS_CODE = "your generated access code of 20 or more characters"
   ```

3. On your computer in PowerShell, give the worker the same project URL. Enter the corresponding key when prompted. The worker supports the optional `--once` flag for checking a single poll.

   ```powershell
   $env:PYFEI_COMPUTE_URL = 'https://your-project-ref.supabase.co'
   python streamlit/compute_worker.py --prompt-key
   ```

4. In the website, select **Your computer**, enter the access code, and run an example. The page reports when the worker has connected, queued the job, and completed it. Run a small Tet4 example first, then choose Tet10.

The relay temporarily stores submitted mesh and result data. Terminal records expire after an hour or 24 newer terminal records, with cleanup on queue activity. Use the local SQLite workflow for models you want to keep on your computer. The Supabase key allows elevated access to that project, so use a dedicated project for this queue.

PC jobs are limited to linear static Tet4 and straight-sided Tet10. They contain numeric mesh, force, material and optional environment data. Update and restart the worker from this checkout before using the new boundary assignments, validation presets, or Tet10 result fields through an existing relay. The worker runs one job at a time in a subprocess and gives it up to 60 seconds by default. An expired running job fails rather than being retried automatically. The website associates returned results with a hash of the submitted data and checks their array dimensions before display.
