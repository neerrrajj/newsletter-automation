import os
import time
import feedparser
from openai import OpenAI
from notion_client import Client
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

load_dotenv()

NOTION_API_KEY = os.getenv("NOTION_API_KEY")
NOTION_DATABASE_ID = os.getenv("NOTION_DATABASE_ID")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
RSS_FEEDS = [
    "https://solana.com/news/feed",
    "https://decrypt.co/feed/tag/solana",
    "https://cointelegraph.com/rss/tag/solana",
    "https://cryptopotato.com/tag/solana/feed/",
]
DAYS_THRESHOLD = 2  # Only fetch articles from the last X days

notion = Client(auth=NOTION_API_KEY)
openai_client = OpenAI(api_key=OPENAI_API_KEY)


def categorize_article(title, content):
    """Categorize article as solana, crypto, or others"""
    title_lower = title.lower()
    content_lower = content.lower()

    # Check if Solana-related
    if "solana" in title_lower or "solana" in content_lower:
        return "solana"

    # Check if crypto-related (common crypto terms)
    crypto_terms = [
        "bitcoin",
        "ethereum",
        "crypto",
        "blockchain",
        "defi",
        "nft",
        "token",
        "coinbase",
        "binance",
        "altcoin",
        "mining",
        "wallet",
        "exchange",
        "web3",
        "dao",
        "staking",
        "dapp",
        "cryptocurrency",
        "btc",
        "eth",
        "usdt",
        "usdc",
        "ledger",
        "smart contract",
        "hash",
        "trading",
        "ico",
        "airdrop",
        "coin",
    ]

    for term in crypto_terms:
        if term in title_lower or term in content_lower:
            return "crypto"

    # If not related to either Solana or crypto
    return "others"


def fetch_rss_articles():
    start = time.time()

    articles = []
    threshold_date = datetime.now(timezone.utc) - timedelta(days=DAYS_THRESHOLD)

    for feed_url in RSS_FEEDS:
        feed = feedparser.parse(feed_url)
        for entry in feed.entries:
            published_date = entry.get("published", "")
            iso_date = None

            if published_date:
                try:
                    # Parse RSS date format
                    published_datetime = datetime.strptime(
                        published_date, "%a, %d %b %Y %H:%M:%S %z"
                    ).astimezone(timezone.utc)

                    # Convert to ISO 8601 format for Notion
                    iso_date = published_datetime.isoformat()
                except ValueError:
                    # Handle different date formats if necessary
                    try:
                        published_datetime = datetime.strptime(
                            published_date, "%Y-%m-%dT%H:%M:%S%z"
                        ).astimezone(timezone.utc)
                        iso_date = published_datetime.isoformat()
                    except:
                        iso_date = None

            if iso_date and published_datetime >= threshold_date:
                content = entry.summary if hasattr(entry, "summary") else entry.title

                # Categorize the article
                category = categorize_article(entry.title, content)

                articles.append(
                    {
                        "title": entry.title,
                        "url": entry.link,
                        "content": content,
                        "summary": "",
                        "source": feed_url,
                        "date": iso_date,  # Store ISO formatted date
                        "category": category,  # Using new categorization function
                        "page_id": None,  # No page ID since it's not in Notion yet
                    }
                )

    print(f"Fetched articles from RSS feeds. Time taken: {time.time() - start}")
    return articles


def get_existing_articles():
    """Fetch existing articles from Notion and check which need processing."""
    start = time.time()

    results = notion.databases.query(database_id=NOTION_DATABASE_ID)
    existing_articles = {}
    articles_to_process = []

    for page in results["results"]:
        properties = page["properties"]
        url = (
            properties["URL"]["url"]
            if "URL" in properties and properties["URL"]["url"]
            else None
        )

        # Get summary if available
        summary = properties.get("Summary", {}).get("rich_text", [])
        summary_text = summary[0]["text"]["content"] if summary else ""

        # Get title if available
        title = properties.get("Title", {}).get("title", [])
        title_text = title[0]["text"]["content"] if title else ""

        # Get content if available
        content = properties.get("Content", {}).get("rich_text", [])
        content_text = content[0]["text"]["content"] if content else ""

        # Get category if available
        category = properties.get("Category", {}).get("select", {})
        category_name = category.get("name", "others") if category else "others"

        if url:
            existing_articles[url] = {
                "summary": summary_text,
                "title": title_text,
                "content": content_text,
                "category": category_name,
                "page_id": page["id"],
            }

            # If URL exists but no summary, add to processing queue
            if not summary_text and (title_text or content_text):
                # Recategorize existing articles
                if title_text and content_text:
                    category_name = categorize_article(title_text, content_text)

                articles_to_process.append(
                    {
                        "url": url,
                        "title": title_text,
                        "content": content_text
                        or title_text,  # Use content if available, otherwise title
                        "summary": "",
                        "category": category_name,
                        "page_id": page["id"],
                        "source": "manual",
                        "date": datetime.now(timezone.utc).isoformat(),
                    }
                )

    print(
        f"Got existing articles. Articles needing processing: {len(articles_to_process)}. Time taken: {time.time() - start}"
    )
    return existing_articles, articles_to_process


def summarize_text(title, content, category):
    """Summarize the article using OpenAI based on its category."""
    start = time.time()

    # Return simple message for 'others' category without using OpenAI
    if category == "others":
        return "Not related to crypto"

    if category == "solana":
        prompt = f"""
        You are a crypto newsletter writer summarizing news for a Solana-focused audience. Your goal is to create an engaging, high-impact summary of the following article in a short, snappy format.
        - Start with a bold, eye-catching headline using an attention-grabbing emoji that represents the content(e.g., 🚀, 🔥, 📈, 🏆, 📊).
        - Use 2-3 bullet points highlighting the key insights. These should be concise but informative.
        - Do not add emojis in bullet points. Emojis should only be in headings.
        - Do not format anything in bold or italics.
        - If relevant, include numbers (e.g., trading volume, percentage increase, TVL) to add credibility.
        - Maintain a casual and witty tone. Avoid dry, overly technical summaries.
        - Do NOT add personal opinions—just present facts in a way that sparks curiosity.
        - End the headline with " LINK" and put the bullet points below the headline in markdown format.

        Article title: {title}
        Article content: {content}
        """
    elif category == "crypto":
        prompt = f"""
        You are a crypto newsletter writer summarizing news for a general audience. Your goal is to write a concise, engaging one-liner that summarizes the article in a way that keeps readers interested.

        - Start with an eye-catching emoji that represents the content (e.g., 🔹, 🚀, 📊, 🔥, 📈).
        - Follow with a bolded short headline summarizing the key event.
        - Then, write one sentence (max 25 words) that explains the significance of the event in a clear and engaging way.
        - Include key numbers or milestones (e.g., trading volume, ranking, % change) if relevant.
        - Maintain a professional yet engaging tone. Avoid dry explanations.
        - Do NOT add personal opinions—just factual but exciting reporting.

        Article title: {title}
        Article content: {content}
        """

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Summarize this news article concisely."},
            {"role": "user", "content": prompt},
        ],
    )

    print(f"Summarizing text complete. Time taken: {time.time() - start}")
    return response.choices[0].message.content.strip()


def add_to_notion(article):
    """Add new article to Notion."""
    start = time.time()

    notion.pages.create(
        parent={"database_id": NOTION_DATABASE_ID},
        properties={
            "Title": {"title": [{"text": {"content": article["title"]}}]},
            "URL": {"url": article["url"]},
            "Summary": {"rich_text": [{"text": {"content": article["summary"]}}]},
            "Content": {
                "rich_text": [{"text": {"content": article["content"][:2000]}}]
            },  # Adding content, limiting to 2000 chars
            "Source": {"rich_text": [{"text": {"content": article["source"]}}]},
            "Date": {"date": {"start": article["date"]} if article["date"] else {}},
            "Category": {"select": {"name": article["category"]}},
        },
    )

    print(f"Added new article to notion. Time taken: {time.time() - start}")


def update_notion_page(article):
    """Update existing page in Notion with summary and content."""
    start = time.time()

    notion.pages.update(
        page_id=article["page_id"],
        properties={
            "Summary": {"rich_text": [{"text": {"content": article["summary"]}}]},
            "Content": {
                "rich_text": [{"text": {"content": article["content"][:2000]}}]
            },  # Adding content, limiting to 2000 chars
            "Category": {
                "select": {"name": article["category"]}
            },  # Update category too
        },
    )

    print(f"Updated existing article in notion. Time taken: {time.time() - start}")


def process_articles():
    """Fetch RSS articles, process manually added articles, summarize if needed, and update Notion."""
    start = time.time()

    # Get existing articles and any that need processing
    existing_articles, articles_to_process = get_existing_articles()

    # Fetch new articles from RSS feeds
    new_articles = fetch_rss_articles()

    # Filter out articles that already exist in Notion
    new_articles = [
        article for article in new_articles if article["url"] not in existing_articles
    ]

    # Combine new RSS articles with manually added articles that need processing
    all_articles_to_process = new_articles + articles_to_process

    for article in all_articles_to_process:
        print(
            f"\nProcessing: {article['title']}. Content len: {len(article['content'])}. Category: {article['category']}"
        )

        # Summarize the article based on category
        summary = summarize_text(
            article["title"], article["content"], article["category"]
        )
        article["summary"] = summary

        # If it's a new article from RSS, add it to Notion
        if article["page_id"] is None:
            add_to_notion(article)
        # If it's an existing article that needs a summary, update it
        else:
            update_notion_page(article)

    print(
        f"\nProcessing Complete. Total articles processed: {len(all_articles_to_process)}. Time taken: {time.time() - start}"
    )


if __name__ == "__main__":
    process_articles()
