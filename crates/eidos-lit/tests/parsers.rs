use eidos_graph::{EpistemicGraph, NodeKind};
use eidos_lit::*;

#[test]
fn captured_provider_records_normalize_deterministically() -> anyhow::Result<()> {
    let samples = [
        (
            parse_arxiv(include_str!("fixtures/arxiv.xml"))?,
            "1706.03762v7",
            2017,
            "Ashish Vaswani",
        ),
        (
            parse_semantic_scholar(include_str!("fixtures/semantic-scholar.json"))?,
            "204e3073870fae3d05bcbc2f6a8e263d9b72e776",
            2017,
            "Ashish Vaswani",
        ),
        (
            parse_pubmed_summary(include_str!("fixtures/pubmed.json"))?,
            "11850928",
            1965,
            "LoPresti PJ",
        ),
    ];
    let mut graph = EpistemicGraph::default();
    for (papers, id, expected_year, first_author) in samples {
        let [paper] = papers.as_slice() else {
            panic!("expected exactly one paper")
        };
        let NodeKind::Literature {
            external_id,
            year,
            authors,
            url,
            abstract_snippet,
            ..
        } = paper
        else {
            panic!("expected literature")
        };
        assert_eq!(external_id, id);
        assert_eq!(*year, Some(expected_year));
        assert_eq!(authors[0], first_author);
        assert!(url.contains(id));
        assert_eq!(abstract_snippet.is_some(), id.starts_with("1706"));
        assert_eq!(
            graph.add_node(paper.clone())?,
            graph.add_node(paper.clone())?
        );
    }
    assert_eq!(graph.nodes().len(), 3);
    assert!(parse_pubmed_search(r#"{"esearchresult":{"idlist":["11850928"]}}"#)? == ["11850928"]);
    Ok(())
}

#[test]
fn rejects_errors_instead_of_fabricating_citations() {
    assert!(parse_arxiv(r#"<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/api/errors#incorrect_id_format</id></entry></feed>"#).is_err());
    assert!(parse_semantic_scholar(r#"{"message":"Too Many Requests"}"#).is_err());
    assert!(parse_pubmed_summary(r#"{"result":{"uids":["11850928"]}}"#).is_err());
    assert!(parse_pubmed_search(r#"{"esearchresult":{"idlist":["invalid"]}}"#).is_err());
}
