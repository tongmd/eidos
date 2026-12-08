# Literature fixtures

- `arxiv.xml`: captured Atom result from `https://export.arxiv.org/api/query?id_list=1706.03762`; abstract excerpt shortened.
- `semantic-scholar.json`: one real result extracted from the Graph API bulk search for “Attention Is All You Need”, wrapped in the relevance search response shape.
- `pubmed.json`: captured ESummary response from `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=11850928&retmode=json`.
- `pubmed-fetch.xml`: excerpt of the matching EFetch response, retaining the declaration, PMID, and opening of the abstract.
