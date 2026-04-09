"""
Quick Commerce Review Tagger — powered by Groq (free, no limits)
Tags each review with: theme, sentiment, and a 1-line summary.

Setup:
    pip install groq pandas python-dotenv tqdm

Get your FREE Groq API key at: https://console.groq.com
Then create a .env file in this folder with:
    GROQ_API_KEY=gsk_your_key_here

Run:
    python tag_reviews.py --input qcommerce_reviews_XXXXXX.csv

Groq free tier: ~30 requests/sec — 1400 reviews done in ~15 minutes.
"""

import os
import json
import time
import argparse
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

THEMES = [
    "delivery_speed",
    "product_quality",
    "app_ux",
    "customer_support",
    "pricing_and_offers",
    "catalog_availability",
    "other",
]

DAILY_LIMIT = 1400
RATE_DELAY  = 0.5   # seconds between requests — Groq handles this easily

PROMPT_TEMPLATE = """You are a product analyst tagging user reviews of Indian quick commerce apps (Blinkit, Zepto, Swiggy Instamart, BB Now).

For the review below, return ONLY a JSON object with exactly these fields:
{{
  "theme": one of [delivery_speed, product_quality, app_ux, customer_support, pricing_and_offers, catalog_availability, other],
  "sentiment": one of [positive, negative, neutral],
  "summary": a single sentence (max 15 words) capturing the core complaint or praise,
  "confidence": a number from 0.0 to 1.0 indicating how confident you are
}}

Theme definitions:
- delivery_speed: delivery time, 10-min promise, late orders, rider issues
- product_quality: freshness, wrong items, damaged packaging, missing items
- app_ux: app crashes, search bugs, address issues, checkout problems
- customer_support: refunds, chat support, complaint resolution
- pricing_and_offers: discount issues, price surge, coupon problems, subscription value
- catalog_availability: out of stock, limited SKUs, product not found
- other: anything that doesn't fit above

Rules:
- Return ONLY the raw JSON. No markdown, no backticks, no explanation.
- If the review is in Hinglish, still classify it correctly.
- For very short reviews like "good" or "worst", set confidence below 0.5.

Review: {review_text}"""


def tag_review(review_text, retries=3):
    prompt = PROMPT_TEMPLATE.format(review_text=str(review_text)[:400])

    for attempt in range(retries):
        try:
            response = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0,
            )
            raw = response.choices[0].message.content.strip()

            # Strip markdown fences if model adds them
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            parsed = json.loads(raw)

            # Validate fields
            if parsed.get("theme") not in THEMES:
                parsed["theme"] = "other"
            if parsed.get("sentiment") not in ["positive", "negative", "neutral"]:
                parsed["sentiment"] = "neutral"
            parsed.setdefault("summary", "")
            parsed.setdefault("confidence", 0.5)

            return parsed

        except json.JSONDecodeError:
            print(f"\n  JSON parse error on attempt {attempt + 1}. Raw: {raw[:120]}")
            time.sleep(2)
        except Exception as e:
            err = str(e)
            if "429" in err or "rate" in err.lower():
                print(f"\n  Rate limit hit — waiting 30s...")
                time.sleep(30)
            else:
                print(f"\n  API error on attempt {attempt + 1}: {err}")
                time.sleep(2 ** attempt)

    return {
        "theme": "other",
        "sentiment": "neutral",
        "summary": "Could not tag this review.",
        "confidence": 0.0,
    }


def print_summary(df):
    print(f"\nTheme distribution:")
    print(df["theme"].value_counts().to_string())
    print(f"\nSentiment distribution:")
    print(df["sentiment"].value_counts().to_string())
    print(f"\nPer-app sentiment breakdown:")
    tagged = df[df["sentiment"].notna()]
    if not tagged.empty:
        breakdown = tagged.groupby(["app", "sentiment"]).size().unstack(fill_value=0)
        if "positive" in breakdown.columns:
            breakdown["positive_%"] = (
                breakdown["positive"] / breakdown.sum(axis=1) * 100
            ).round(1)
        print(breakdown.to_string())


def main(input_file, output_file, batch_size=50):
    print(f"\nLoading reviews from: {input_file}")
    df = pd.read_csv(input_file)

    for col in ["app", "review_text", "rating"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: '{col}'")

    # Resume: skip already-tagged rows automatically
    if "theme" in df.columns:
        untagged_idx = df[df["theme"].isna()].index.tolist()
    else:
        df["theme"]      = None
        df["sentiment"]  = None
        df["summary"]    = None
        df["confidence"] = None
        untagged_idx = df.index.tolist()

    total_remaining = len(untagged_idx)
    total_reviews   = len(df)
    already_tagged  = total_reviews - total_remaining

    print(f"\n{'='*45}")
    print(f"  Total reviews in file : {total_reviews}")
    print(f"  Already tagged        : {already_tagged}")
    print(f"  Remaining to tag      : {total_remaining}")
    print(f"{'='*45}")

    if total_remaining == 0:
        print("\nAll reviews already tagged!")
        print_summary(df)
        return

    days_needed = -(-total_remaining // DAILY_LIMIT)
    print(f"\n  Daily batch size      : {DAILY_LIMIT} reviews")
    print(f"  Days needed           : {days_needed} day(s)")
    print(f"  Today's batch         : {min(DAILY_LIMIT, total_remaining)} reviews")
    eta_mins = round((min(DAILY_LIMIT, total_remaining) * RATE_DELAY) / 60)
    print(f"  Estimated time today  : ~{eta_mins} minutes\n")

    todays_batch = untagged_idx[:DAILY_LIMIT]
    tagged_today = 0

    for i, idx in enumerate(tqdm(todays_batch, desc="Tagging")):
        review_text = str(df.at[idx, "review_text"])
        result = tag_review(review_text)

        df.at[idx, "theme"]      = result["theme"]
        df.at[idx, "sentiment"]  = result["sentiment"]
        df.at[idx, "summary"]    = result["summary"]
        df.at[idx, "confidence"] = result["confidence"]
        tagged_today += 1

        if (i + 1) % batch_size == 0:
            df.to_csv(output_file, index=False)
            tqdm.write(f"  Progress saved ({i + 1}/{len(todays_batch)})")

        time.sleep(RATE_DELAY)

    df.to_csv(output_file, index=False)

    still_remaining = total_remaining - tagged_today
    print(f"\n{'='*45}")
    print(f"  Tagged today          : {tagged_today}")
    print(f"  Still remaining       : {still_remaining}")
    print(f"  Output saved to       : {output_file}")

    if still_remaining > 0:
        days_left = -(-still_remaining // DAILY_LIMIT)
        print(f"\n  Run this script again tomorrow to continue.")
        print(f"  ({days_left} more day(s) to finish all reviews)")
    else:
        print(f"\n  All reviews tagged!")
        print_summary(df)

    print(f"{'='*45}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tag quick commerce reviews using Groq (free)"
    )
    parser.add_argument(
        "--input",  required=True,
        help="Path to CSV from scrape_qcommerce_reviews.py"
    )
    parser.add_argument(
        "--output", default="qcommerce_reviews_tagged.csv",
        help="Output CSV filename (default: qcommerce_reviews_tagged.csv)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=50,
        help="Save progress every N reviews (default: 50)"
    )
    args = parser.parse_args()
    main(args.input, args.output, args.batch_size)