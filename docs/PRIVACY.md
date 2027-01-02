# Privacy and security

Invoices are not neutral test data. They contain business relationships, prices,
addresses, phone numbers and tax identifiers belonging to real people and real
companies. This page is the contract this project holds itself to.

## Data handling

- **Only use invoices you are entitled to use**: your own bills, public samples,
  synthetic invoices, or invoices shared with explicit permission.
- **Anonymise individuals** - names, phone numbers, personal addresses - before
  labelling or sharing anything.
- **Real invoices are never committed.** `data/` is gitignored in its entirety,
  with only `.gitkeep` files and a README tracked. Check `git status` before
  every commit.
- **Any public demo uses synthetic invoices only.**

## Uploads

- File type is determined by **magic bytes**, never by the filename. An uploaded
  name is attacker-controlled; the first bytes of the file are not.
- Size and page count are capped (`configs/settings.yaml`). A document over
  `ingest.max_pages` is read up to the cap rather than rejected, and the pages
  that were skipped are reported as a `PAGES_TRUNCATED` warning on the result.
  Dropping them quietly was worse than either: the line items on them simply
  never appeared, the totals then failed to reconcile, and the reviewer was
  told the arithmetic was wrong about a document that had only been partly
  read.
- Files are stored under a **random document id**, never the user's filename - a
  name containing path separators is how a service ends up writing outside its
  own directory. `LocalStorage` rejects any id that is not a plain identifier,
  and there is a test for it.
- **EXIF is stripped** from photos, on the way in, before anything is written
  to disk - in `ingest.strip_metadata`, called by both the upload route and the
  mailbox poller. Phone pictures carry GPS coordinates; an invoice photo should
  not leak where it was taken.

  This was wrong until recently, in a way worth recording. The page image OCR
  reads has always been rebuilt from raw pixels, so no EXIF ever reached the
  extractor and every test passed - but the *stored* source file was the upload
  byte for byte, GPS and device identity included, and deleting the document
  was the only thing that removed it. A guarantee that holds for the copy you
  process and not the copy you keep is not a guarantee. There are now tests at
  both entry points that upload a GPS-tagged JPEG and assert the bytes on disk
  no longer carry it.

  Two consequences: the orientation tag is applied to the pixels before being
  discarded, or stripping metadata would silently rotate every portrait photo;
  and the stored JPEG is a quality-95 re-encode rather than the original file,
  which is the price of removing the metadata. The digest used for duplicate
  detection is taken from the original bytes, before stripping, so
  deduplication is unaffected. PDFs pass through untouched - they carry no
  EXIF, and rewriting one risks the text layer the extractor depends on.

## Deletion

`DELETE /documents/{id}` removes the database rows (cascading to line items,
issues and reviews), the stored source file and every rendered page image. It is
real deletion, not a flag - a delete endpoint that promised more than it did
would be the worst kind of bug in this system.

## External APIs

The VLM engine sends the document image to a third-party API. That means **the
invoice leaves the machine**.

- Send only synthetic or public invoices there. Never a real business document
  without the owner's permission.
- The engine is off by default and requires `ANTHROPIC_API_KEY` to be set
  deliberately.
- The **low-confidence fallback** (`vlm.fallback` in `configs/settings.yaml`, or
  `INVOICEIQ_VLM_FALLBACK_ENABLED`) is also off by default, and on purpose: it
  would otherwise send documents off the machine as a side effect of a tuning
  threshold, which is not a decision a confidence score should be making.
- Report latency *and* cost *and* the privacy trade-off alongside its accuracy -
  a comparison that only reports accuracy is not an honest comparison.

Everything else runs locally. In particular, **question answering does not use
a language model**: `invoiceiq/ask.py` parses the question into a structured
database query, so asking "how much did we spend with Shree Ganesh Traders?"
sends no vendor name, and no invoice, anywhere.

## Email ingestion

Reading a mailbox means handling the least trusted input the system has, so
`invoiceiq/mailbox.py` is deliberately conservative:

- **Attachments are never trusted by filename or declared type.** Both are
  ignored; `check_file` sniffs the magic bytes, exactly as for an upload. A
  `.pdf` that is really an executable is rejected, and a PDF mislabelled
  `application/octet-stream` - which senders do constantly - is accepted.
- **The filename never reaches the filesystem.** Storage writes to
  `source.pdf` under a random document id, so `../../etc/passwd.pdf` has
  nowhere to go. There is a test for exactly that.
- **Nothing is executed, expanded or followed.** No archives are unpacked, no
  links in the body are fetched, no HTML is rendered.
- **Work per run is bounded** - 50 messages, 10 attachments each - so one
  broken or malicious sender cannot fill the disk.
- **Mail is marked read, never deleted.** The mailbox is somebody's record.
- **Credentials come from the environment only**, never from a file in the
  repository. Use an app password, and give the account access to nothing but
  the invoice mailbox.

Everything touching the network is behind a single `Mailbox` protocol, so the
ingestion logic is tested against an in-memory fake with no account, no
credentials and no network.

## Model and dataset licences

- **`microsoft/layoutlmv3-base` is CC BY-NC-SA 4.0: non-commercial.** Any
  checkpoint fine-tuned from it inherits that restriction. Fine for a learning
  project; for commercial use, train **LiLT** or **Donut** (MIT) instead. This
  is stated in the model card the training script writes, too.
- **Donut** (`naver-clova-ix/donut-base`) is MIT.
- **SROIE**, **CORD** and **FUNSD** each carry their own licence. They are
  downloaded on request by `scripts/download_datasets.py` and never vendored
  into this repository.

## What this system must not be used for

Extraction output is **not** tax advice and must not be filed unreviewed.
Input tax credit claimed on a misread invoice is a compliance problem, which is
precisely why every document either passes every validation rule or goes to a
human. Treat `AUTO_APPROVED` as "no human looked at this", not as "this is
certainly correct".
