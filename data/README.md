# Knowledge Base — data/

This directory is the RAG knowledge base.
All `.txt`, `.md`, and `.pdf` files here (including sub-folders) are
automatically loaded, chunked, embedded, and indexed into ChromaDB.

## Folder structure

```
data/
├── plant_diseases.txt      ← sample file for quick testing
├── wikipedia/              ← auto-downloaded by scripts/download_knowledge.py
│   ├── tomato_late_blight.txt
│   ├── rice_blast.txt
│   └── ...
└── manual/                 ← add your own PDFs and TXT files here
    ├── treatment_guide.pdf
    └── ...
```

## How to populate

### Option 1 — Auto-download from Wikipedia (free, no account needed)
```bash
python3 scripts/download_knowledge.py          # download all ~30 articles
python3 scripts/download_knowledge.py --list   # see what will be downloaded
python3 scripts/download_knowledge.py --force  # re-download everything
```

### Option 2 — Add your own documents
Drop any `.pdf`, `.txt`, or `.md` file into `data/manual/`.
Good sources:
  - FAO disease fact sheets  (fao.org)
  - CABI Crop Protection Compendium  (cabidigitallibrary.org)
  - PlantVillage  (plantvillage.psu.edu)
  - IRRI  (irri.org) — for rice

### After adding new documents
Re-index so ChromaDB picks them up:
```bash
python3 main.py --reindex
```
