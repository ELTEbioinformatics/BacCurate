This folder contains immutable pipeline inputs.

- `biosample_set.xml.gz` - Full
  [NCBI BioSample XML dump](https://ftp.ncbi.nlm.nih.gov/biosample/), consumed by
  `uv run baccurate-prepare biosample`.

- `biosamples.xml.gz` - Filtered [BioSample XML metadata](https://ftp.ncbi.nlm.nih.gov/biosample/)
  streamed directly by the pipeline, generated from `biosample_set.xml.gz` with
  `uv run baccurate-prepare biosample`.

- `bioproject.xml.gz` - Full [NCBI BioProject XML snapshot](https://ftp.ncbi.nlm.nih.gov/bioproject/)
  streamed directly by the pipeline; its snapshot manifest is written by
  `uv run baccurate-prepare bioproject`.

- `biosample_index.tsv.gz` - One row per in-scope BioSample, written by
  `uv run baccurate-prepare index`. A BioSample is in scope if its submitted `Organism`, ANI
  species, or AllTheBacteria species call maps to a registered taxon (same rule in `biosample` and
  `accessions`). Columns:
  - `accession` - Pipeline-wide join key.
  - `taxon_biosample` - Taxon key from the BioSample `Organism`, or `NA` when in scope only through
    a genome result.
  - `ani_species` - Species name from `ncbi_ani_2026-12-22.tsv.gz`, registered or not. Multiple
    assemblies must agree on one registered taxon or one unlisted taxon (taking the highest-ANI
    name); `NA` if they disagree or no match is accepted.
  - `ani_taxid` - NCBI Taxonomy ID of `ani_species`, or `NA`.
  - `in_atb` - `true` if the BioSample accession is present in the 2025-05 AllTheBacteria release,
    `false` otherwise.
  - `atb_species` - Raw GTDB-style classification label from AllTheBacteria 2025-05, or `NA` when
    the accession is absent from AllTheBacteria or has an `"unknown"` species call.
  - `atb_hq` - AllTheBacteria high-quality assembly flag (`true` or `false`), or `NA` when the
    accession is absent from AllTheBacteria.
  - `taxid` - NCBI Taxonomy ID from the BioSample `Organism` field, or `NA` when in scope only
    through a genome result.
  - `organism_value` - Unchanged BioSample `Organism` value, or `NA` when in scope only through a
    genome result.
  - `sra_run_accessions` - SRA run accessions joined with `,`, or `NA`.
  - `genbank_assembly_accessions` - Genome assembly accessions joined with `,`, or `NA`.
  - `refseq_assembly_accessions` - RefSeq genome assembly accessions joined with `,`, or `NA`.
  - `sra_bioproject_accessions` - Submission BioProject accessions of the SRA run and experiment
    rows, joined with `,`, or `NA`.
  - `genbank_bioproject_accessions` - Submission BioProject accessions of the GenBank genome
    assemblies, joined with `,`, or `NA`.
  - `sra_library_strategies` - Library strategies aligned with `sra_run_accessions` (duplicates kept, `unknown` if missing), joined with `,`, or `NA`.
  - `sra_platforms` - Sequencing platforms, same format as `sra_library_strategies`.

- `biosample_index.provenance.yaml` - Portable provenance record written alongside
  `biosample_index.tsv.gz` by `uv run baccurate-prepare index`. Records the index digest and row
  count, the upstream snapshot manifests used to build it, and direct input digests.

- `atb_2025-05/species_calls.tsv.gz` - AllTheBacteria 2025-05 species calls snapshot
  (`Aggregated/Latest_2025-05/species_calls.tsv.gz`).

- `atb_2025-05.tsv.gz` - Normalized AllTheBacteria 2025-05 metadata table (`accession`,
  `atb_species`, `atb_hq`), generated from `atb_2025-05/species_calls.tsv.gz` with
  `uv run baccurate-prepare atb`.

- `ncbi_ani_2026-12-22/` - NCBI's average nucleotide identity (ANI) report
  (`ANI_report_prokaryotes.txt`) and its species-specific thresholds
  (`prokaryote_ANI_species_specific_threshold.txt`).

- `ncbi_ani_2026-12-22.tsv.gz` - One row per GenBank assembly with a BioSample and an accepted ANI match, sorted by BioSample and assembly. Accepted matches meet the species threshold (96% default), have >=50% query coverage, and are not marked `low-coverage` or `contaminated`. Generated from
  `ncbi_ani_2026-12-22/` and `assembly_summary_genbank.txt` with `uv run baccurate-prepare ani`. Columns:
  - `accession` - BioSample accession.
  - `assembly_accession` - GenBank assembly accession (version from the ANI report).
  - `species_taxid` - NCBI Taxonomy ID of the best-matching species.
  - `ani_species` - Species name from the ANI report.
  - `ani` - Percent ANI to the best-matching type strain.

- `id_lists/` - One `<taxon_key>.tsv` per NCBI taxonomy query, written by
  `uv run baccurate-prepare biosample`. Its `summary.tsv` records the taxon keys and their taxids.
  Read by `uv run baccurate-prepare accessions` and `uv run baccurate-prepare index`, which fail
  when its taxon keys differ from `config/taxa.yaml`.

- `NCBI_SRA_Metadata_Full_20260814.tar.gz` - NCBI's
  [full SRA metadata archive](https://ftp.ncbi.nlm.nih.gov/sra/reports/Metadata/NCBI_SRA_Metadata_Full_20260814.tar.gz)
  of 2026-08-14. Read by `uv run baccurate-prepare sra-libraries`.

- `sra_libraries.tsv.gz` - Public SRA runs of in-scope BioSample records, sorted by run
  accession. Generated from `sequence_accessions/sra_run_experiments.tsv.gz` with `uv run baccurate-prepare sra-libraries`.
  Columns:
  - `sra_run_accession` - SRA run accession.
  - `library_strategy` - Library strategy of the run's experiment, such as `WGS`.
  - `library_source` - Library source of the run's experiment, such as `GENOMIC`.
  - `platform` - Sequencing platform of the run's experiment, such as `ILLUMINA`.

- `sequence_accessions/` - Compressed two-column intermediate files generated from the SRA, GenBank
  Assembly, and RefSeq Assembly bulk reports: `sra_runs.tsv.gz`, `genbank_assemblies.tsv.gz`,
  `refseq_assemblies.tsv.gz`, `sra_bioprojects.tsv.gz`, `genbank_bioprojects.tsv.gz`, and
  `sra_run_experiments.tsv.gz` (the SRA experiment of each run in `sra_runs.tsv.gz`). Written by
  `uv run baccurate-prepare accessions`; pass `--reports` to refresh only some of them.

- `SRA_Accessions.tab`, `assembly_summary_genbank.txt`, and `assembly_summary_refseq.txt` - Bulk
  reports downloaded from NCBI and processed by `uv run baccurate-prepare accessions`.
