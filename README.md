# BacCurate

[BacCurate](https://baccurate.org/) turns public bacterial sequencing metadata into a standardised
resource for comparative genomics and genomic epidemiology.

This repository contains the source code that standardises
[BioSample](https://www.ncbi.nlm.nih.gov/biosample) metadata. The fully processed dataset and the
documentation are available at [baccurate.org](https://baccurate.org/#/).

### Samples covered

As of the 2026-07-09 BioSample snapshot, 1.57 million BioSample records are covered, including all
_ESKAPEE_ pathogens:

- _Enterococcus faecium_
- _Enterococcus faecalis_
- _Staphylococcus aureus_
- _Klebsiella pneumoniae species complex_
- _Acinetobacter baumannii_
- _Pseudomonas aeruginosa_
- _Enterobacter_ spp.
- _Escherichia coli_

### Methodology in brief

1. The NCBI BioSample XML dump is parsed and the records of the registered taxa are indexed.
2. The attribute-value pairs of interest from each record are selected.
3. Values are resolved against the reference vocabularies in [`data/reference/`](data/reference):
   - **Isolation source**: Large Language Model (LLM) assisted mapping to a purpose-built controlled
     vocabulary of
     [152 terms](https://github.com/ELTEbioinformatics/BacCurate/blob/main/data/reference/ontology/terms.tsv).
   - **Host organism**: mapped to [NCBI taxonomy](https://www.ncbi.nlm.nih.gov/taxonomy)
     (`taxonomy/`) taxids and scientific names.
   - **Geographic location**: mapped to the
     [INSDC Geographic Location Name List](https://www.ncbi.nlm.nih.gov/genbank/collab/country/) and
     [Natural Earth](https://www.naturalearthdata.com/) map units for coordinate-derived countries.
   - **Collection dates**: parsed with custom-built rules and normalized to
     [ISO 8601](https://www.iso.org/iso-8601-date-and-time-format.html) (yyyy-mm-dd).

For more information on the methods and the interpretation of the output data,
[read the full documentation here](https://baccurate.org/#/documentation) (_still WIP_).

## Installation

Requires Python 3.12 or later.

### 1. Clone the repository

```bash
git clone https://github.com/ELTEbioinformatics/BacCurate.git
cd BacCurate
```

### 2. Install dependencies and setup environment

Using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

If you'd rather not install `uv`, `pip install -e .` also works in a standard `venv`:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

<!-- prettier-ignore -->
> [!NOTE]
> The commands below use `uv`. With a `venv` activated instead, drop the `uv run` prefix.

Verify the installation:

```bash
uv run baccurate --help
```

### 3. Download and prepare input data

Download all input files:

```bash
uv run baccurate-prepare download
```

Existing files are skipped by default; pass `--force` to overwrite. To fetch a subset only, pass
specific snapshot IDs from the table below (for example
`uv run baccurate-prepare download taxonomy atb`).

The command fetches and places the following files (which can also be downloaded manually):

| Snapshot ID    | Source                                                                                                                                                                                                                            | Path                                                                          |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `biosample`    | [NCBI BioSample](https://ftp.ncbi.nlm.nih.gov/biosample/biosample_set.xml.gz)                                                                                                                                                     | `data/raw/biosample_set.xml.gz`                                               |
| `bioproject`   | [NCBI BioProject](https://ftp.ncbi.nlm.nih.gov/bioproject/bioproject.xml.gz)                                                                                                                                                      | `data/raw/bioproject.xml.gz`                                                  |
| `atb`          | [AllTheBacteria](https://allthebacteria.org/) 2025-05 species calls ([OSF download](https://osf.io/download/699f15825f818865268accd2/))                                                                                           | `data/raw/atb_2025-05/species_calls.tsv.gz`                                   |
| `ani`          | [NCBI ANI report](https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/ANI_report_prokaryotes.txt) and [species thresholds](https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/prokaryote_ANI_species_specific_threshold.txt) | `data/raw/ncbi_ani_2026-12-22/`                                               |
| `genbank`      | [NCBI GenBank assembly summary](https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/assembly_summary_genbank.txt)                                                                                                               | `data/raw/assembly_summary_genbank.txt`                                       |
| `refseq`       | [NCBI RefSeq assembly summary](https://ftp.ncbi.nlm.nih.gov/genomes/ASSEMBLY_REPORTS/assembly_summary_refseq.txt)                                                                                                                 | `data/raw/assembly_summary_refseq.txt`                                        |
| `sra`          | [NCBI SRA accessions](https://ftp.ncbi.nlm.nih.gov/sra/reports/Metadata/SRA_Accessions.tab)                                                                                                                                       | `data/raw/SRA_Accessions.tab`                                                 |
| `sra_metadata` | [NCBI full SRA metadata archive of 2026-08-14](https://ftp.ncbi.nlm.nih.gov/sra/reports/Metadata/NCBI_SRA_Metadata_Full_20260814.tar.gz) (18 GB)                                                                                  | `data/raw/NCBI_SRA_Metadata_Full_20260814.tar.gz`                             |
| `taxonomy`     | [NCBI Taxonomy dump](https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdmp.zip)                                                                                                                                                        | `data/reference/taxonomy/` (`nodes.dmp`, `names.dmp`, `merged.dmp` extracted) |

Finally, build the filtered BioSample subset, sample index, and snapshot manifests:

```bash
uv run baccurate-prepare all
```

See `uv run baccurate-prepare --help` for more information.

### 4. Configure LLM credentials (optional)

By default, isolation-source standardisation uses an OpenAI-compatible API.

Create a `.env` file in the repository root with your API credentials:

```
API_KEY="sk-..."
SERVER="https://api.openai.com/v1"
LLM_MODEL="mistral-small3.2:24b"
```

LLM responses are cached in `data/cache/llm_iso_cache.db` so repeated runs do not re-query
previously seen values. To run without an LLM, omit `.env` or pass `--skip-llm`.

## Usage

Run `uv run baccurate --help` to see all options, including `--skip-llm`, `--run-name`, and
`--debug`.

### Run the full pipeline

```bash
uv run baccurate
```

Each run writes to `output/<timestamp>/`:

- `<timestamp>.tsv`: the standardised dataset
- `run_report.json`: summary counts and other diagnostics
- `isolation_source_reasoning.jsonl`: per-value mapping rationale (LLM reasoning)
- `prompts.txt`: prompts and model identifier used
- `<timestamp>.log`: execution log

### Specifying taxa or standardisation pipelines

Pass taxon or group keywords from [`config/taxa.yaml`](config/taxa.yaml) to process a subset of
taxa, and `--standardize` to run only specific pipelines (`host`, `date`, `loc`, `iso`):

```bash
# Run all pipelines for Acinetobacter baumannii and Escherichia coli
uv run baccurate abaumannii ecoli

# Run only collection date and geographic location pipelines for Acinetobacter baumannii
uv run baccurate abaumannii --standardize date loc
```

### Re-extracting metadata

Attribute extraction from the raw BioSample XML runs only when `output/extracted_metadata.tsv` does
not exist. To re-extract, delete this file, or pass a new path:

```bash
uv run baccurate --extracted-metadata output/extracted_metadata_new.tsv
```

## License

The source code is released under the [MIT License](LICENSE). The isolation-source vocabulary in
`data/reference/ontology/` is released under [CC BY 4.0](data/reference/ontology/LICENSE).
