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

- `biosample_index.tsv.gz` - Contains one row for each BioSample accession selected by the NCBI
  taxonomy queries or mapped to a registered taxon in the 2025-05 AllTheBacteria release, written by
  `uv run baccurate-prepare index`. Its columns are:
  - `accession` - Pipeline-wide join key.
  - `taxon_biosample` - Taxon key from the BioSample `Organism`, or `NA` for records that appear
    only through AllTheBacteria.
  - `in_atb` - `true` if the BioSample accession is present in the 2025-05 AllTheBacteria release,
    `false` otherwise.
  - `atb_species` - Raw GTDB-style classification label from AllTheBacteria 2025-05, or `NA` when
    the accession is absent from AllTheBacteria or has an `"unknown"` species call.
  - `atb_hq` - AllTheBacteria high-quality assembly flag (`true` or `false`), or `NA` when the
    accession is absent from AllTheBacteria.
  - `taxid` - NCBI Taxonomy ID from the BioSample `Organism` field, or `NA` for records that appear
    only through AllTheBacteria.
  - `organism_value` - Unchanged BioSample `Organism` value, or `NA` for records that appear only
    through AllTheBacteria.
  - `sra_run_accessions` - SRA run accessions joined with `,`, or `NA`.
  - `genbank_assembly_accessions` - Genome assembly accessions joined with `,`, or `NA`.
  - `refseq_assembly_accessions` - RefSeq genome assembly accessions joined with `,`, or `NA`.
  - `sra_bioproject_accessions` - Submission BioProject accessions of the SRA run and experiment
    rows, joined with `,`, or `NA`.
  - `genbank_bioproject_accessions` - Submission BioProject accessions of the GenBank genome
    assemblies, joined with `,`, or `NA`.

- `biosample_index.provenance.yaml` - Portable provenance record written alongside
  `biosample_index.tsv.gz` by `uv run baccurate-prepare index`. Records the index digest and row
  count, the seven upstream snapshot manifests used to build it, and direct input digests.

- `atb_2025-05/species_calls.tsv.gz` - Upstream AllTheBacteria 2025-05 species calls snapshot
  (`Aggregated/Latest_2025-05/species_calls.tsv.gz`).

- `atb_2025-05.tsv.gz` - Normalized AllTheBacteria 2025-05 metadata table (`accession`,
  `atb_species`, `atb_hq`), generated from `atb_2025-05/species_calls.tsv.gz` with
  `uv run baccurate-prepare atb`.

- `id_lists/` - One `<taxon_key>.tsv` per NCBI taxonomy query, written by
  `uv run baccurate-prepare biosample`. Its `summary.tsv` records the taxon keys and their taxids.
  Read by `uv run baccurate-prepare index`.

- `sequence_accessions/` - Compressed two-column intermediate files generated from the SRA, GenBank
  Assembly, and RefSeq Assembly bulk reports: `sra_runs.tsv.gz`, `genbank_assemblies.tsv.gz`,
  `refseq_assemblies.tsv.gz`, `sra_bioprojects.tsv.gz`, and `genbank_bioprojects.tsv.gz`. Written by
  `uv run baccurate-prepare accessions`; pass `--reports` to refresh only some of them.

- `SRA_Accessions.tab`, `assembly_summary_genbank.txt`, and `assembly_summary_refseq.txt` - Bulk
  reports downloaded from NCBI and processed by `uv run baccurate-prepare accessions`.
