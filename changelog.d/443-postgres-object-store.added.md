- **The lab index on Postgres and the run folders in object storage** (#443). `pinneapple_lab.remote` holds
  `RemoteLabStore`, which writes the same three tables as `LabStore` — runs, metrics, datasets — and the same public
  read surface (`runs`, `get`, `table`, `status`, `datasets`, `samples`), but on a database several people can write
  to at once, with the run folders in anything fsspec addresses (`s3://`, `gs://`, `file://` for a shared volume,
  `memory://` in tests). The SQL is plain PEP 249 and portable — `ON CONFLICT … DO UPDATE` instead of
  `INSERT OR REPLACE`, epoch seconds instead of a timestamp type — so the whole store is tested here against SQLite
  and the Postgres path is the same statements behind `psycopg`, which is an extra (`pip install
  'pinneapple[postgres]'`) and reports what it needs instead of failing obscurely. The Postgres round trip itself is
  one test skipped unless `PINNEAPPLE_POSTGRES_DSN` points at a server, because no Postgres runs in this environment
  and saying so is better than implying it was exercised. One machine keeps using `LabStore`, untouched.
