from typing import Optional, List, Union
from pydantic import BaseModel, ValidationError

class NewsArticle(BaseModel):
    url: str
    title: Optional[str] = None
    publish_date: Optional[str] = None
    authors: Optional[List[str]] = None
    text: Optional[str] = None
    summary: Optional[str] = None
    summary_llm: Optional[str] = None
    keywords: Optional[List[str]] = None

class Question(BaseModel):
    id: int
    question: Optional[str] = None
    title: Optional[str] = None
    description: str = ""
    resolution_criteria: str = ""
    categories: List[str] = []
    created_time: Optional[str] = None
    publish_time: Optional[str] = None
    open_time: Optional[str] = None
    close_time: Optional[str] = None
    resolve_time: Optional[str] = None
    status: Optional[str] = None
    resolution: Optional[Union[str, int, float]] = None
    page_url: Optional[str] = None
    gnews_query: Optional[str] = None
    news_articles: List[NewsArticle] = []
    model_predictions: List[dict] = []
