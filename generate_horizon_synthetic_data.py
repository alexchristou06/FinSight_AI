"""
Synthetic Dataset Generation for Horizon Classification Model

This script uses the OpenAI API to generate a synthetic dataset of financial news
headlines with horizon labels (SHORT, MEDIUM, LONG). The dataset is saved to a CSV file.

The horizon labels indicate the expected time horizon of impact:
- SHORT: Immediate to 1-2 trading days
- MEDIUM: Days to weeks
- LONG: Strategic/structural, long-term effects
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


# Define example headlines for each category to seed the LLM prompts
EXAMPLES_BY_HORIZON = {
    "SHORT": [
        "Tesla Reports Q1 2026 Earnings Beat: $2.1B Net Income",
        "Apple Cuts iPhone Production Forecast by 15%",
        "Intel Faces $5B SEC Fine Over Disclosure Violations",
        "Elon Musk Steps Down as Tesla CEO",
        "Microsoft Announces Surprise Dividend of $0.50/Share",
        "Twitter Hacked; User Data Leaked",
        "Nvidia GPU Shortage Eases; Prices Drop 20%",
        "FDA Approves New Drug Candidate; Pharma Stock Soars",
        "Geopolitical Tension: US Bans Chinese Tech Exports",
        "Warren Buffett's Berkshire Hathaway Buys 5% Stake in Airlines",
    ],
    "MEDIUM": [
        "Tesla Announces New Gigafactory in Mexico; Production Begins 2027",
        "Amazon Plans Supply Chain Expansion; 50,000 New Jobs Hiring",
        "Google Launches New AI Assistant; Market Reaction Mixed",
        "Ford Invests $2B in EV Battery Production",
        "Boeing Receives 500 Aircraft Orders from Middle Eastern Airlines",
        "Spotify Expands Podcast Division; Strategic Hiring Ongoing",
        "JPMorgan Acquires Smaller Regional Bank",
        "Netflix Announces Production Hub in Eastern Europe",
        "Shell Plans Renewable Energy Division; Divests Coal Assets",
        "Meta Restructures Engineering Teams; Focuses on AI",
    ],
    "LONG": [
        "Tesla Commits to Net-Zero Emissions by 2035",
        "OpenAI Outlines 10-Year AI Development Roadmap",
        "BP Sets $50B Target for Clean Energy Investment Through 2030",
        "Volkswagen Plans Full EV Transition by 2050",
        "Saudi Aramco's Vision 2050: Diversification Strategy",
        "Microsoft Invests $10B in Quantum Computing Over Decade",
        "General Motors Commits to $35B EV Transformation",
        "Shell Announces 50-Year Energy Transition Plan",
        "Amazon Climate Pledge: Carbon Neutral by 2040",
        "Toyota Commits to 100% Electrified Vehicles by 2035",
    ],
}

# Major tech and financial tickers for diversity
TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",
    "NVDA", "META", "JPM", "V", "WMT",
    "BA", "XOM", "JNJ", "PG", "IBM",
    "F", "GM", "F", "PYPL", "ABNB",
    "AMD", "INTC", "CRM", "NFLX", "SPOTIFY",
]

NEWS_SOURCES = [
    "Reuters", "Bloomberg", "CNBC", "Yahoo Finance",
    "MarketWatch", "Seeking Alpha", "The Wall Street Journal",
    "Financial Times", "TechCrunch", "VentureBeat",
]


def generate_batch_with_gpt(
    batch_size: int = 100,
    horizon: str = "SHORT",
) -> List[Dict[str, str]]:
    """
    Use GPT to generate a batch of synthetic financial news headlines with labels.

    Args:
        batch_size: Number of examples to generate in this batch
        horizon: The horizon category (SHORT, MEDIUM, or LONG)

    Returns:
        List of dictionaries with keys: text, source, ticker, label
    """
    if horizon not in EXAMPLES_BY_HORIZON:
        raise ValueError(f"Invalid horizon: {horizon}. Must be SHORT, MEDIUM, or LONG")

    examples = EXAMPLES_BY_HORIZON[horizon]
    examples_str = "\n".join(f"- {ex}" for ex in examples)

    prompt = f"""
Generate {batch_size} realistic financial news headlines for stock/company announcements 
that would typically have a {horizon} impact horizon on stock prices and volatility.

Impact Horizon Definitions:
- SHORT: News that affects price/volatility immediately or within 1-2 trading days. 
  Examples: earnings results, guidance changes, SEC investigations, lawsuits, CEO resignation, 
  merger announcements, analyst changes, macro shocks, delivery numbers, geopolitical events.

- MEDIUM: News that matters over days/weeks, not instantly. 
  Examples: production expansion, supply chain changes, new partnerships, regulatory reviews, 
  lawsuits (early stage), product launches (uncertain), sector trends, monthly sales updates.

- LONG: Strategic/structural news with mostly long-term effects. 
  Examples: multi-year investment plans, AI strategy, factories planned for future years, 
  sustainability targets, leadership vision, R&D roadmaps, gradual market expansion.

Current category: {horizon}

Example headlines for {horizon} category:
{examples_str}

Generate {batch_size} MORE headlines in the {horizon} category. Each should be realistic 
and distinct from the examples above. Format as JSON array of objects with fields:
- "text": the headline (string)
- "source": news source (one of: {', '.join(NEWS_SOURCES)})
- "ticker": stock ticker (one of: {', '.join(TICKERS)})

Return ONLY valid JSON, no markdown or extra text. Example format:
[
  {{"text": "Company X Reports Record Quarterly Revenue", "source": "Reuters", "ticker": "AAPL"}},
  {{"text": "Tech Giant Announces New AI Initiative", "source": "Bloomberg", "ticker": "GOOGL"}}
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
                item["label"] = horizon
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


def generate_dataset(total_examples: int = 1000, output_file: str = "horizon_synthetic_data.csv") -> None:
    """
    Generate a synthetic dataset of financial news with horizon labels.

    Args:
        total_examples: Total number of examples to generate (split across SHORT, MEDIUM, LONG)
        output_file: Path to save the CSV file
    """
    examples_per_category = total_examples // 3
    all_data = []

    horizons = ["SHORT", "MEDIUM", "LONG"]

    for horizon in horizons:
        print(f"\n{'='*60}")
        print(f"Generating {examples_per_category} {horizon} examples...")
        print(f"{'='*60}")

        # Generate in smaller batches to avoid API limits and for better progress tracking
        batch_size = 50
        num_batches = examples_per_category // batch_size

        for batch_idx in tqdm(range(num_batches), desc=f"{horizon} batches"):
            batch_data = generate_batch_with_gpt(batch_size=batch_size, horizon=horizon)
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
    generate_dataset(total_examples=1000, output_file="horizon_synthetic_data.csv")
