"""
Synthetic Dataset Generation for Trust Classification Model

This script uses the OpenAI API to generate a synthetic dataset of financial news
headlines with trust/reliability labels (HIGH, MEDIUM, LOW). The dataset focuses
on factual reliability and source credibility.

The trust labels indicate the expected reliability of the information:
- HIGH: Official, highly factual, tier-1 verified news
- MEDIUM: Secondary reporting, professional opinions, credible but unverified
- LOW: Speculative, unverified, sensationalist information
"""

import os
import csv
import json
from typing import List, Dict
import time

import openai
from tqdm import tqdm


# Configure OpenAI API
openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    raise ValueError("OPENAI_API_KEY environment variable not set")


# Define example headlines for each trust category to seed the LLM prompts
EXAMPLES_BY_TRUST = {
    "HIGH": [
        "Apple Q1 2026 Earnings: $95.2B Revenue, Net Income $24.3B (SEC Filing)",
        "Tesla Releases Official Q1 Delivery Numbers: 475,000 Vehicles",
        "Federal Reserve Announces 0.25% Rate Cut (Official Statement)",
        "NVIDIA CEO Jensen Huang: 'AI Demand Accelerating' (Investor Call)",
        "JPMorgan Chase Reports Record $14.4B Quarterly Profit (10-Q Filing)",
        "US GDP Growth Revised Up to 2.8% (Bureau of Economic Analysis)",
        "Microsoft Announces $69B Acquisition of Activision (SEC Filing)",
        "Goldman Sachs Raises Price Target on Nvidia to $150 (Equity Research)",
        "Google Reports 42% YoY Growth in Cloud Revenue (Earnings Release)",
        "FDA Approves New Drug Candidate; Company Stock Up 12% (Official Approval)",
    ],
    "MEDIUM": [
        "People Familiar with the Matter: Apple Exploring New AI Chip Design",
        "Market Analysts Anticipate Tesla Demand Slowdown in H2 2026",
        "Rumored: Microsoft Planning Major AI Research Investment",
        "Sources Say: Intel in Talks with Government Subsidy Program",
        "Industry Experts Predict EV Market Consolidation Within 18 Months",
        "Consensus Estimate: Microsoft Quarterly Revenue Expected $55-60B",
        "Sector Opinion: Semiconductor Shortage May Ease by Q4 2026",
        "Reported: Major Hedge Fund Increasing Position in Tech Stocks",
        "Multiple Sources: Amazon Planning New Data Center Region",
        "Analyst Notes: Oil Prices Could Rise 15-20% If Geopolitical Tensions Escalate",
    ],
    "LOW": [
        "SHOCKING: Tesla Stock To Hit $500 by End of Year (Reddit Prediction)",
        "Elon Musk Secret Meeting with Alien Diplomats (Unverified Claim)",
        "Apple's Hidden Cancer-Curing Technology EXPOSED (Conspiracy Blog)",
        "Bitcoin Will Crash 90% Next Month (Crypto Forum Prediction)",
        "Major Hack: FBI Discovers Apple Backdoor (Anonymous 4chan Post)",
        "Stock Market Collapse Imminent!!! Get Out NOW (Sensationalist Newsletter)",
        "Insider Trading Alert: Billionaire CEO Dumps All Shares (Unverified Rumor)",
        "Microsoft Caught Stealing Code (Unconfirmed Social Media Claim)",
        "Google's AI Destroyed in Secret Test (Fake News Website)",
        "Federal Reserve Chair Caught in Scandal (Rumor Mill Blog Post)",
    ],
}

# Major tech and financial tickers for diversity
TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",
    "NVDA", "META", "JPM", "V", "WMT",
    "BA", "XOM", "JNJ", "PG", "IBM",
    "F", "GM", "PYPL", "ABNB", "AMD",
    "INTC", "CRM", "NFLX", "SPOTIFY", "COIN",
]

# News sources with varying credibility levels
NEWS_SOURCES = {
    "HIGH": [
        "SEC Filing", "Official Press Release", "Investor Call",
        "Government Agency", "Earnings Report", "Reuters",
        "Bloomberg", "Associated Press", "Wall Street Journal"
    ],
    "MEDIUM": [
        "Analyst Report", "CNBC", "Yahoo Finance", "MarketWatch",
        "Seeking Alpha", "TechCrunch", "VentureBeat", "Fortune",
        "Business Insider", "Financial Times"
    ],
    "LOW": [
        "Reddit Post", "Twitter Rumor", "Crypto Forum",
        "Anonymous Blog", "Clickbait Site", "Pump Dump Forum",
        "Unverified Leak", "Social Media", "Conspiracy Blog",
        "Anonymous Source"
    ],
}


def generate_batch_with_gpt(
    batch_size: int = 100,
    trust_level: str = "HIGH",
) -> List[Dict[str, str]]:
    """
    Use GPT to generate a batch of synthetic financial news headlines with labels.

    Args:
        batch_size: Number of examples to generate in this batch
        trust_level: The trust category (HIGH, MEDIUM, or LOW)

    Returns:
        List of dictionaries with keys: text, source, ticker, label
    """
    if trust_level not in EXAMPLES_BY_TRUST:
        raise ValueError(f"Invalid trust level: {trust_level}. Must be HIGH, MEDIUM, or LOW")

    examples = EXAMPLES_BY_TRUST[trust_level]
    examples_str = "\n".join(f"- {ex}" for ex in examples)

    prompt = f"""
Generate {batch_size} realistic financial news headlines for stock/company announcements 
that would typically have a {trust_level} trust/reliability level.

Trust/Reliability Level Definitions:
- HIGH: Official, highly factual, or tier-1 verified news. 
  Examples: SEC filings, official press releases, earnings reports, macroeconomic data 
  from government bodies, direct quotes from CEOs, analyst reports from tier-1 firms, 
  official company announcements.

- MEDIUM: Secondary reporting, professional opinions, or credible but unverified reports. 
  Examples: Analyst upgrades/downgrades from reputable firms, "people familiar with the 
  matter" reports from major outlets, sector opinion pieces, anticipated product rumors 
  from credible sources, industry expert commentary.

- LOW: Speculative, unverified, or sensationalist information. 
  Examples: Social media rumors, unverified blog posts, sensationalist clickbait, 
  "pump and dump" forum posts, anonymous leaks, conspiracy theories, unconfirmed 
  speculation.

Current category: {trust_level}

Example headlines for {trust_level} category:
{examples_str}

Generate {batch_size} MORE headlines in the {trust_level} category. Each should be realistic 
and distinct from the examples above. Format as JSON array of objects with fields:
- "text": the headline (string)
- "source": news source (one of: {', '.join(NEWS_SOURCES[trust_level][:5])})
- "ticker": stock ticker (one of: {', '.join(TICKERS[:10])})

Return ONLY valid JSON, no markdown or extra text. Example format:
[
  {{"text": "Company X Reports Record Quarterly Revenue", "source": "Reuters", "ticker": "AAPL"}},
  {{"text": "Tech Giant Announces New AI Initiative", "source": "CNBC", "ticker": "GOOGL"}}
]
"""

    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=3000,
        )
        response_text = response["choices"][0]["message"]["content"]

        # Parse JSON response
        try:
            data = json.loads(response_text)
            if not isinstance(data, list):
                print(f"Warning: Expected list, got {type(data)}")
                return []

            # Add label to each item and validate
            for item in data:
                item["label"] = trust_level
                if not all(key in item for key in ["text", "source", "ticker", "label"]):
                    print(f"Warning: Incomplete item, skipping: {item}")
                    data.remove(item)

            return data

        except json.JSONDecodeError as e:
            print(f"Error parsing JSON response: {e}")
            print(f"Response text: {response_text[:200]}...")
            return []

    except openai.error.OpenAIError as e:
        print(f"OpenAI API error: {e}")
        return []


def generate_dataset(total_examples: int = 1000, output_file: str = "trust_synthetic_data.csv") -> None:
    """
    Generate a synthetic dataset of financial news with trust labels.

    Args:
        total_examples: Total number of examples to generate (split across HIGH, MEDIUM, LOW)
        output_file: Path to save the CSV file
    """
    examples_per_category = total_examples // 3
    all_data = []

    trust_levels = ["HIGH", "MEDIUM", "LOW"]

    for trust_level in trust_levels:
        print(f"\n{'='*60}")
        print(f"Generating {examples_per_category} {trust_level} examples...")
        print(f"{'='*60}")

        # Generate in smaller batches to avoid API limits and for better progress tracking
        batch_size = 50
        num_batches = examples_per_category // batch_size

        for batch_idx in tqdm(range(num_batches), desc=f"{trust_level} batches"):
            batch_data = generate_batch_with_gpt(batch_size=batch_size, trust_level=trust_level)
            all_data.extend(batch_data)
            print(f"  Batch {batch_idx + 1}/{num_batches}: Generated {len(batch_data)} examples")

            # Add small delay between API calls to avoid rate limiting
            if batch_idx < num_batches - 1:
                time.sleep(2)

    print(f"\n{'='*60}")
    print(f"Total examples generated: {len(all_data)}")
    print(f"{'='*60}")

    # Save to CSV
    if not all_data:
        print("ERROR: No data generated!")
        return

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["text", "source", "ticker", "label"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_data)

    print(f"\nDataset saved to {output_file}")
    print(f"Total rows: {len(all_data)}")

    # Print summary statistics
    label_counts = {}
    for item in all_data:
        label = item.get("label")
        label_counts[label] = label_counts.get(label, 0) + 1

    print("\nLabel distribution:")
    for label, count in sorted(label_counts.items()):
        pct = (count / len(all_data)) * 100
        print(f"  {label}: {count} ({pct:.1f}%)")


if __name__ == "__main__":
    # Generate synthetic dataset
    generate_dataset(total_examples=1000, output_file="trust_synthetic_data.csv")
