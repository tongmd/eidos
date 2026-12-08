use anyhow::{Context, Result, ensure};
use eidos_graph::NodeKind;
use roxmltree::{Document, Node, ParsingOptions};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

fn clean(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn snippet(text: &str) -> Option<String> {
    let text: String = clean(text).chars().take(600).collect();
    (!text.is_empty()).then_some(text)
}

fn year(date: &str) -> Option<u16> {
    date.get(..4)?.parse().ok().filter(|year| *year >= 1000)
}

fn text(node: Node<'_, '_>) -> String {
    node.descendants()
        .filter(Node::is_text)
        .filter_map(|child| child.text())
        .collect()
}

fn child_text(node: Node<'_, '_>, tag: &str) -> String {
    node.children()
        .find(|child| child.has_tag_name(tag))
        .map(text)
        .unwrap_or_default()
}

pub fn parse_arxiv(xml: &str) -> Result<Vec<NodeKind>> {
    let document = Document::parse(xml)?;
    let root = document.root_element();
    let atom = "http://www.w3.org/2005/Atom";
    ensure!(
        root.has_tag_name((atom, "feed")),
        "expected arXiv Atom feed"
    );
    let mut seen = BTreeSet::new();
    let mut papers = Vec::new();
    for entry in root
        .children()
        .filter(|node| node.has_tag_name((atom, "entry")))
    {
        let url = reqwest::Url::parse(child_text(entry, "id").trim())
            .context("invalid arXiv record ID")?;
        ensure!(
            matches!(
                url.host_str(),
                Some("arxiv.org" | "www.arxiv.org" | "export.arxiv.org")
            ),
            "unexpected arXiv ID host"
        );
        let id = url
            .path()
            .strip_prefix("/abs/")
            .context("arXiv response did not identify a paper")?;
        ensure!(
            !id.is_empty()
                && id.bytes().any(|byte| byte.is_ascii_digit())
                && id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"./-".contains(&byte)),
            "invalid arXiv paper ID"
        );
        let title = clean(&child_text(entry, "title"));
        ensure!(!title.is_empty(), "missing arXiv title");
        if seen.insert(id.to_owned()) {
            papers.push(NodeKind::Literature {
                source: "arxiv".into(),
                external_id: id.to_owned(),
                url: format!("https://arxiv.org/abs/{id}"),
                title,
                year: year(&child_text(entry, "published")),
                authors: entry
                    .children()
                    .filter(|node| node.has_tag_name((atom, "author")))
                    .map(|author| clean(&child_text(author, "name")))
                    .filter(|name| !name.is_empty())
                    .collect(),
                abstract_snippet: snippet(&child_text(entry, "summary")),
            });
        }
    }
    Ok(papers)
}

#[derive(Deserialize)]
struct Author {
    name: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ScholarPaper {
    paper_id: String,
    title: String,
    year: Option<u16>,
    authors: Option<Vec<Author>>,
    #[serde(rename = "abstract")]
    abstract_text: Option<String>,
}

pub fn parse_semantic_scholar(json: &str) -> Result<Vec<NodeKind>> {
    #[derive(Deserialize)]
    struct Search {
        total: usize,
        data: Option<Vec<ScholarPaper>>,
    }
    let search: Search = serde_json::from_str(json)?;
    ensure!(
        search.total == 0 || search.data.is_some(),
        "missing Semantic Scholar results"
    );
    let mut seen = BTreeSet::new();
    let mut papers = Vec::new();
    for row in search.data.unwrap_or_default() {
        let id = row.paper_id.to_ascii_lowercase();
        let title = clean(&row.title);
        ensure!(
            id.len() == 40 && id.bytes().all(|byte| byte.is_ascii_hexdigit()) && !title.is_empty(),
            "invalid Semantic Scholar record"
        );
        if seen.insert(id.clone()) {
            papers.push(NodeKind::Literature {
                source: "semantic_scholar".into(),
                url: format!("https://www.semanticscholar.org/paper/{id}"),
                external_id: id,
                title,
                year: row.year,
                authors: author_names(row.authors.unwrap_or_default()),
                abstract_snippet: row.abstract_text.as_deref().and_then(snippet),
            });
        }
    }
    Ok(papers)
}

fn author_names(authors: Vec<Author>) -> Vec<String> {
    authors
        .into_iter()
        .map(|author| clean(&author.name))
        .filter(|name| !name.is_empty())
        .collect()
}

fn validate_pmid(id: &str) -> Result<()> {
    ensure!(
        !id.is_empty() && id.bytes().all(|byte| byte.is_ascii_digit()),
        "invalid PMID"
    );
    Ok(())
}

pub fn parse_pubmed_search(json: &str) -> Result<Vec<String>> {
    #[derive(Deserialize)]
    struct Search {
        esearchresult: Ids,
    }
    #[derive(Deserialize)]
    struct Ids {
        idlist: Vec<String>,
    }
    let results: Search = serde_json::from_str(json)?;
    for id in &results.esearchresult.idlist {
        validate_pmid(id)?;
    }
    Ok(results.esearchresult.idlist)
}

pub fn parse_pubmed_summary(json: &str) -> Result<Vec<NodeKind>> {
    #[derive(Deserialize)]
    struct Summary {
        result: BTreeMap<String, serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct Record {
        uid: String,
        title: String,
        pubdate: String,
        authors: Vec<Author>,
    }
    let summary: Summary = serde_json::from_str(json)?;
    let ids = summary
        .result
        .get("uids")
        .and_then(serde_json::Value::as_array)
        .context("missing PubMed UID list")?;
    let mut seen = BTreeSet::new();
    let mut papers = Vec::new();
    for id in ids {
        let id = id.as_str().context("invalid PubMed UID")?;
        validate_pmid(id)?;
        let record: Record = serde_json::from_value(
            summary
                .result
                .get(id)
                .context("missing PubMed record")?
                .clone(),
        )?;
        let title = clean(&record.title);
        ensure!(
            record.uid == id && !title.is_empty(),
            "invalid PubMed record"
        );
        if seen.insert(id) {
            papers.push(NodeKind::Literature {
                source: "pubmed".into(),
                external_id: id.into(),
                url: format!("https://pubmed.ncbi.nlm.nih.gov/{id}/"),
                title,
                year: year(&record.pubdate),
                authors: author_names(record.authors),
                abstract_snippet: None,
            });
        }
    }
    Ok(papers)
}

pub(crate) fn pubmed_abstracts(xml: &str) -> Result<BTreeMap<String, String>> {
    let document = Document::parse_with_options(
        xml,
        ParsingOptions {
            allow_dtd: true,
            nodes_limit: 100_000,
            ..Default::default()
        },
    )?;
    let root = document.root_element();
    ensure!(
        root.has_tag_name("PubmedArticleSet"),
        "expected PubMed article set"
    );
    let mut abstracts = BTreeMap::new();
    for article in root
        .descendants()
        .filter(|node| node.has_tag_name("MedlineCitation") || node.has_tag_name("BookDocument"))
    {
        let id = child_text(article, "PMID");
        validate_pmid(&id)?;
        let parts: Vec<_> = article
            .descendants()
            .filter(|node| {
                node.has_tag_name("AbstractText")
                    && node
                        .parent()
                        .is_some_and(|parent| parent.has_tag_name("Abstract"))
            })
            .map(text)
            .collect();
        if let Some(snippet) = snippet(&parts.join(" ")) {
            abstracts.insert(id, snippet);
        }
    }
    Ok(abstracts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pubmed_abstracts_are_keyed_by_pmid() -> Result<()> {
        let xml = include_str!("../tests/fixtures/pubmed-fetch.xml");
        let abstracts = pubmed_abstracts(xml)?;
        assert_eq!(abstracts.len(), 1);
        assert!(abstracts["11850928"].starts_with("Zirconium granuloma of the skin"));
        Ok(())
    }
}
