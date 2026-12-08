mod parse;

pub use parse::{parse_arxiv, parse_pubmed_search, parse_pubmed_summary, parse_semantic_scholar};

use anyhow::{Context, Result, ensure};
use eidos_graph::NodeKind;
use reqwest::{Client, RequestBuilder, StatusCode};
use std::{sync::Arc, time::Duration};
use tokio::{sync::Mutex, time::Instant};

const ARXIV: &str = "https://export.arxiv.org/api/query";
const SCHOLAR: &str = "https://api.semanticscholar.org/graph/v1/paper/search";
const PUBMED: &str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils";
const MAX_RESPONSE: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    Arxiv,
    SemanticScholar,
    #[serde(rename = "pubmed", alias = "pub_med")]
    PubMed,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ProviderIssue {
    pub provider: Provider,
    pub message: String,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct SearchReport {
    pub papers: Vec<NodeKind>,
    pub issues: Vec<ProviderIssue>,
}

#[derive(Clone)]
pub struct LiteratureClient {
    http: Client,
    deadline: Duration,
    slots: Arc<[Mutex<Instant>; 3]>,
    semantic_key: Option<String>,
    ncbi_key: Option<String>,
    contact_email: Option<String>,
}

impl LiteratureClient {
    pub fn new(deadline: Duration) -> Result<Self> {
        ensure!(!deadline.is_zero(), "deadline must be positive");
        Ok(Self {
            http: Client::builder()
                .https_only(true)
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(deadline.min(Duration::from_secs(3)))
                .timeout(deadline)
                .user_agent("eidos-literature/0.3")
                .build()?,
            deadline,
            slots: Arc::new(std::array::from_fn(|_| Mutex::new(Instant::now()))),
            semantic_key: std::env::var("SEMANTIC_SCHOLAR_API_KEY").ok(),
            ncbi_key: std::env::var("NCBI_API_KEY").ok(),
            contact_email: std::env::var("NCBI_EMAIL").ok(),
        })
    }

    /// Providers run independently. Failures are visible alongside successful partial results.
    pub async fn search(&self, query: &str, limit_per_provider: usize) -> Result<SearchReport> {
        self.search_sources(query, &[], limit_per_provider).await
    }

    pub async fn search_sources(
        &self,
        query: &str,
        sources: &[Provider],
        limit_per_provider: usize,
    ) -> Result<SearchReport> {
        ensure!(
            !query.trim().is_empty()
                && query.len() <= 1024
                && (1..=25).contains(&limit_per_provider),
            "invalid literature query or limit"
        );
        let limit = limit_per_provider.to_string();
        let selected = |provider| sources.is_empty() || sources.contains(&provider);
        let (arxiv, scholar, pubmed) = tokio::join!(
            self.when_selected(
                selected(Provider::Arxiv),
                self.bounded(self.arxiv(query, &limit))
            ),
            self.when_selected(
                selected(Provider::SemanticScholar),
                self.bounded(self.scholar(query, &limit))
            ),
            self.when_selected(selected(Provider::PubMed), self.pubmed(query, &limit)),
        );
        let mut report = SearchReport::default();
        for (provider, result) in [
            (Provider::Arxiv, arxiv),
            (Provider::SemanticScholar, scholar),
            (Provider::PubMed, pubmed),
        ] {
            match result {
                Ok(mut partial) => {
                    partial.papers.truncate(limit_per_provider);
                    report.papers.extend(partial.papers);
                    report.issues.extend(partial.issues);
                }
                Err(error) => report.issues.push(ProviderIssue {
                    provider,
                    message: format!("{error:#}"),
                }),
            }
        }
        Ok(report)
    }

    async fn when_selected(
        &self,
        selected: bool,
        work: impl Future<Output = Result<SearchReport>>,
    ) -> Result<SearchReport> {
        if selected {
            work.await
        } else {
            Ok(SearchReport::default())
        }
    }

    async fn bounded<T>(&self, work: impl Future<Output = Result<T>>) -> Result<T> {
        tokio::time::timeout(self.deadline, work)
            .await
            .context("provider deadline elapsed")?
    }

    async fn arxiv(&self, query: &str, limit: &str) -> Result<SearchReport> {
        let request = self.http.get(ARXIV).query(&[
            ("search_query", format!("all:{query}")),
            ("max_results", limit.to_owned()),
        ]);
        Ok(SearchReport {
            papers: parse_arxiv(&self.get(Provider::Arxiv, request).await?)?,
            issues: vec![],
        })
    }

    async fn scholar(&self, query: &str, limit: &str) -> Result<SearchReport> {
        let mut request = self.http.get(SCHOLAR).query(&[
            ("query", query),
            ("limit", limit),
            ("fields", "title,year,authors,url,abstract"),
        ]);
        if let Some(key) = &self.semantic_key {
            request = request.header("x-api-key", key);
        }
        Ok(SearchReport {
            papers: parse_semantic_scholar(&self.get(Provider::SemanticScholar, request).await?)?,
            issues: vec![],
        })
    }

    fn pubmed_request(&self, endpoint: &str) -> RequestBuilder {
        let mut request = self
            .http
            .get(format!("{PUBMED}/{endpoint}.fcgi"))
            .query(&[("db", "pubmed"), ("tool", "eidos")]);
        if let Some(key) = &self.ncbi_key {
            request = request.query(&[("api_key", key)]);
        }
        if let Some(email) = &self.contact_email {
            request = request.query(&[("email", email)]);
        }
        request
    }

    async fn pubmed(&self, query: &str, limit: &str) -> Result<SearchReport> {
        let deadline = Instant::now() + self.deadline;
        let provider = Provider::PubMed;
        let mut report = tokio::time::timeout_at(deadline, self.pubmed_metadata(query, limit))
            .await
            .context("PubMed metadata deadline elapsed")??;
        if report.papers.is_empty() {
            return Ok(report);
        }
        let ids = report
            .papers
            .iter()
            .filter_map(|paper| match paper {
                NodeKind::Literature { external_id, .. } => Some(external_id.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(",");
        let fetch = self
            .pubmed_request("efetch")
            .query(&[("id", ids.as_str()), ("retmode", "xml")]);
        let abstracts = tokio::time::timeout_at(deadline, async {
            parse::pubmed_abstracts(&self.get(provider, fetch).await?)
        })
        .await
        .context("abstract deadline elapsed")
        .and_then(|result| result);
        match abstracts {
            Ok(abstracts) => {
                for paper in &mut report.papers {
                    if let NodeKind::Literature {
                        external_id,
                        abstract_snippet,
                        ..
                    } = paper
                    {
                        *abstract_snippet = abstracts.get(external_id).cloned();
                    }
                }
            }
            Err(error) => report.issues.push(ProviderIssue {
                provider,
                message: format!("abstracts unavailable: {error:#}"),
            }),
        }
        Ok(report)
    }

    async fn pubmed_metadata(&self, query: &str, limit: &str) -> Result<SearchReport> {
        let provider = Provider::PubMed;
        let search = self.pubmed_request("esearch").query(&[
            ("term", query),
            ("retmax", limit),
            ("retmode", "json"),
        ]);
        let ids = parse_pubmed_search(&self.get(provider, search).await?)?;
        if ids.is_empty() {
            return Ok(SearchReport::default());
        }
        let ids = ids.join(",");
        let summary = self
            .pubmed_request("esummary")
            .query(&[("id", ids.as_str()), ("retmode", "json")]);
        Ok(SearchReport {
            papers: parse_pubmed_summary(&self.get(provider, summary).await?)?,
            issues: vec![],
        })
    }

    async fn get(&self, provider: Provider, request: RequestBuilder) -> Result<String> {
        let (index, spacing) = match provider {
            Provider::Arxiv => (0, Duration::from_secs(3)),
            Provider::SemanticScholar => (1, Duration::from_secs(1)),
            Provider::PubMed => (2, Duration::from_millis(350)),
        };
        let slot = &self.slots[index];
        {
            let mut next = slot.lock().await;
            tokio::time::sleep_until(*next).await;
            *next = Instant::now() + spacing;
        }
        let clean = |error: reqwest::Error| error.without_url();
        let mut response = request.send().await.map_err(clean)?;
        if matches!(
            response.status(),
            StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
        ) {
            let seconds = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(3);
            let mut next = slot.lock().await;
            *next = (*next).max(Instant::now() + Duration::from_secs(seconds.clamp(1, 3600)));
        }
        response = response.error_for_status().map_err(clean)?;
        ensure!(
            response.status().is_success(),
            "unexpected HTTP status {}",
            response.status()
        );
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(clean)? {
            ensure!(
                bytes.len() + chunk.len() <= MAX_RESPONSE,
                "provider response exceeds size limit"
            );
            bytes.extend_from_slice(&chunk);
        }
        Ok(String::from_utf8(bytes)?)
    }
}
