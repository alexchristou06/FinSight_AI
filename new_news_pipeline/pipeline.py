"""High-level orchestration for the interpretable news pipeline.

The `NewsPipeline` combines ticker linking and article encoding to
produce per-ticker interpretable feature outputs from raw text and
metadata.

TODO: Add asynchronous processing / concurrency for high-frequency
    ingestion scenarios (e.g., using asyncio or a task queue).
TODO: Implement caching of recent link results when identical text
    appears across multiple sources.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict

from .data_models import NewsItem, ArticleFeatures, NewsType
from .features.ticker_linker import TickerLinker
from .article_encoder import ArticleEncoder


class NewsPipeline:
    """Main entry point for converting raw news text into per-ticker features.

    Args:
        ticker_linker: TickerLinker instance for routing text to tickers.
        article_encoder: ArticleEncoder for per-(news,ticker) processing.
    """
    def __init__(self, ticker_linker: TickerLinker, article_encoder: ArticleEncoder) -> None:
        self.ticker_linker = ticker_linker
        self.article_encoder = article_encoder

    def process_raw_text(
        self,
        text: str,
        timestamp: datetime,
        source: str,
        news_type: NewsType,
        url: str | None = None,
    ) -> Dict[str, ArticleFeatures]:
        """Process a raw news text + metadata into per-ticker features.

        Args:
            text: Raw news text / headline.
            timestamp: Publication timestamp.
            source: Source identifier.
            news_type: One of 'headline', 'article', 'tweet'.
            url: Optional URL.

        Returns:
            Mapping of ticker -> ArticleFeatures.
        """
        linked = self.ticker_linker.link(text)
        results: Dict[str, ArticleFeatures] = {}
        for ticker, _score in linked:
            item = NewsItem(
                asset_id=ticker,
                timestamp=timestamp,
                text=text,
                source=source,
                news_type=news_type,
                url=url,
            )
            features = self.article_encoder.encode_item(item)
            features.tickers_linked = linked
            results[ticker] = features
        return results
        # TODO: Produce confidence summary per batch (e.g., avg trust, novelty distribution).
