# AGENTS.md — Panduan untuk agen AI yang mengerjakan repo ini

Proyek ini adalah eksperimen Python "Genesis": organisme numerik adaptif yang
diuji terhadap tantangan dinamis dengan evaluator eksternal. Baca ini sebelum
mengubah kode.

## Perintah penting

- Jalankan seluruh test sebelum mengklaim selesai:
  `python -m unittest discover -s tests` (butuh Python >= 3.10, tanpa dependensi eksternal).
- CLI: `python -m genesis --help`. Loop utama:
  `python -m genesis --challenge radiation_dose --loop-until-target --seed <seed>`.
- Jalankan CLI dari root repo; path data CLI di-resolve relatif terhadap root proyek.

## Aturan arsitektur (jangan dilanggar)

- `genesis/core/` TIDAK BOLEH mengimpor dari `examples/` atau sebaliknya;
  challenge bawaan hidup di `genesis/sandbox/`. `examples/radiation_dose_field.py`
  hanya shim kompatibilitas yang me-re-export dari `genesis.sandbox.radiation`.
- Organisme (`genesis/core/organism.py`) tidak boleh menerima target, reward,
  atau state evaluator. `Observation.features`/`feedback` hanya berisi data yang
  dapat diamati organisme.
- Evaluator (`genesis/sandbox/evaluator.py`) tidak boleh dipanggil dari dalam
  organisme atau challenge.

## Format checkpoint dan memori

- `checkpoint.json` versi 4: field hanya boleh DITAMBAH. Jangan menulis migrasi
  inline baru di `run_until_adapted` untuk setiap perubahan kecil; jika memang
  perlu, isolasi dalam fungsi migrasi tersendiri.
- Memori lintas-run:
  - `data/adaptive-model-memory.json` — bobot model fitur per (challenge, jumlah
    fitur, schema hash). Kunci memasukkan jumlah fitur; mengubah fitur challenge
    menghasilkan kunci baru, jangan hapus kunci lama secara manual.
  - `data/experience-memory.json` — konteks 4-dimensi + genome + reward per run
    yang sukses; dibaca di awal run dengan gate jarak.
- Semua penulisan file state harus atomic (tulis `.tmp` lalu `os.replace`).

## Konvensi

- Validasi ketat di boundary: input numerik harus finite, file state divalidasi
  saat dimuat, error sebagai `ValueError`/`TypeError` dengan pesan spesifik.
- Fitur organisme dibatasi 6 (basis polinomial tumbuh 2^n). Place juga
  mengikat fitur observasinya pada batas yang sama.
- Determinisme: RNG selalu `random.Random(seed)` eksplisit; hasil run harus
  reproducible untuk seed yang sama.
- Test baru harus menulis ke `tempfile.TemporaryDirectory()`, bukan ke `data/`
  di repo.

## Place (dunia 3D)

- Kontrak Place ada di `genesis/sandbox/place.py`; runner di
  `genesis/place_runner.py`; loader/registry di `genesis/place_loader.py`
  (registry terpisah: `data/registered-places.json`).
- Place MENGERAKKAN posisi organisme; organisme tidak memiliki aksi navigasi.
  `state_for_evaluator()` adalah target lokal di posisi organisme dan tidak
  boleh bocor lewat `Observation`.
- Kriteria sukses: semua region di `region_ids()` harus mencapai streak
  `target_windows` window bersih (window yang dilalui penuh dalam satu region).
  Window yang membentang dua region tidak mengubah streak apa pun.
- Checkpoint place versi 1 dengan `kind: "place"`, terpisah dari checkpoint
  challenge. Aturan yang sama: field hanya boleh ditambah, tanpa migrasi inline.
- `CompositePlace` memakai satu rng bersama untuk semua region; fitur
  observasinya adalah (x, y, z, intensity, volatility, signal) — 6 fitur,
  tepat pada batas.
- Impuls (dorongan) adalah offset posisi yang meluruh linier selama
  `return_steps`; tembok adalah bola batas di sekitar origin. Metrik
  pemulihan dihitung runner dari log, bukan disimpan di checkpoint.

## Challenge-EC (lab kendali interaktif)

- Lab ada di `genesis/ec_lab.py` (`ECLab`); CLI: `python -m genesis --ec
  --ec-challenge <nama>` (boleh berulang/CSV) dan/atau
  `--ec-challenge-script <path>`. Dunia hanya berjalan saat perintah
  memintanya (`step`), jadi setiap transkrip reproducible per seed.
- `--ec-load-model` (opsional, default fresh): organism EC mulai dari model
  terlatih terakhir di `--model-memory` (kunci via `adaptive_model_key`,
  identity = sha256 script atau "builtin"). Sifatnya READ-ONLY: lab hanya
  `load`, tidak pernah `save`, tidak membuat file, dan tidak mengubah memory.
  Model gagal cocok (script berubah / belum dilatih) → fallback diam-diam
  ke organism fresh.
- Challenge script boleh mendefinisikan `CHALLENGE_COMMANDS` opsional:
  `{nama: {"run": callable(ctx, **params), "params": {nama: default},
  "help": str}}` — divalidasi `challenge_loader._validate_commands`.
  Challenge lama tanpa commands tetap valid.
- Jika challenge tidak mendefinisikan commands sama sekali, lab menyediakan
  `strike` generik (jolt pada target tersembunyi selama `duration` langkah).
  Jika challenge mendefinisikan commands, hanya commands itu yang dipakai.
- Command menerima `CommandContext` (challenge, organism, advance()); state
  evaluator/reward tidak boleh mengalir ke dalam organism lewat context.
- Rantai perintah: `cmd1 ; cmd2 ; ...` dijalankan berurutan di `ECLab.execute`
  maupun `ECDashboard.execute_line` (dashboard-level juga bisa: tempo/pause/
  quit boleh ikut berantai); error pertama menghentikan rantai.
- Mode dashboard: `python -m genesis --ec-dashboard ...` (genesis/ec_dashboard.py).
  Di terminal nyata dunia berjalan sendiri sesuai tempo (pause/resume/tempo) dan
  keyboard dipoll non-blocking (msvcrt di Windows, select di POSIX); saat stdin
  bukan tty (pipe/test) jatuh ke mode per-baris dengan kontrak yang sama. Frame
  dirender ANSI; stdout dipaksa UTF-8 karena sparkline memakai blok Unicode.
  Monitor dampak mendeteksi setiap penurunan reward tiba-tiba dari snapshot lab.
- Tombol khusus (panah, Home, Delete) WAJIB diterjemahkan ke sequence ANSI di
  `_poll_factory` (peta `_ANSI_KEY` di Windows, pembacaan chunk di POSIX) —
  kode tombol mentah tidak boleh masuk baris input. Panah atas/bawah memanggil
  riwayat perintah (`recall_history`); sequence lain ditelan, bukan di-echo.
- Welfare monitor: genome adalah keluaran prediksi, jadi patologinya dua arah
  — meledak > 10x baseline saat import ATAU runtuh < 25% baseline. Di luar pita
  itu dashboard mencatat event `welfare` sekali (⚠) dan menandai baris status;
  event `genome calmed` hanya saat kembali ke dalam pita, sehingga genome yang
  kian-kian (ledak ↔ runtuh) tidak menghasilkan spam. Baseline diambil saat
  import, bukan angka hardcode per eksperimen. Lab EC tidak pernah menulis
  memory/checkpoint — organism dibuat fresh per sesi; satu-satunya tulisan
  file adalah `--ec-log` opsional pada mode lab biasa.

## Sudut kesulitan yang diketahui

- `diagrams/` berisi generator diagram (graphviz Python): `use_case.py`
  (aktor Pengguna & Genesis), `generate_dfd.py`, `generate_flow.py`. Ikon
  aktor digenerate `icons.py` sebagai PNG RGBA — setiap warna piksel HARUS
  4 byte (RGBA); tuple RGB 3 elemen menyusutkan buffer dan membuat libgd
  gagal senyap (PNG 0 byte tanpa error). Jalankan script dari folder
  `diagrams/` agar `<IMG SRC>` menemukan ikonnya.

- `genesis/continuous.py: run_until_adapted` berisi logika resume/migrasi yang
  rumit. Ubah sedikit-sedikit, jangan refactor besar tanpa alasan.
- Feedback challenge bersifat "hasil langkah sebelumnya" (konvensi yang sama
  dengan fire_spread): pengukuran langkah t dilaporkan pada langkah t+1.
