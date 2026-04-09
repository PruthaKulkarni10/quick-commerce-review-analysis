from google_play_scraper import reviews, Sort
import pandas as pd
import time
from datetime import datetime

# App package IDs on Google Play Store
APPS = {
    "Blinkit":           "com.grofers.customerapp",
    "Zepto":             "com.zepto.app",
    "Swiggy Instamart":  "in.swiggy.android",
    "BB Now":            "com.bigbasket.mobileapp",
}

# How many reviews to pull per app (increase for more data)
REVIEWS_PER_APP = 2500

def scrape_app(app_name, app_id, count):
    print(f"\nScraping {app_name} ({app_id})...")
    all_reviews = []
    continuation_token = None

    while len(all_reviews) < count:
        batch_size = min(200, count - len(all_reviews))  # max 200 per request
        try:
            result, continuation_token = reviews(
                app_id,
                lang="en",
                country="in",
                sort=Sort.NEWEST,
                count=batch_size,
                continuation_token=continuation_token,
            )
            if not result:
                break
            all_reviews.extend(result)
            print(f"  Fetched {len(all_reviews)} reviews so far...")
            time.sleep(1)  # be polite to the API
            if not continuation_token:
                break
        except Exception as e:
            print(f"  Error fetching batch: {e}")
            break

    records = []
    for r in all_reviews:
        records.append({
            "app":          app_name,
            "review_id":    r.get("reviewId", ""),
            "username":     r.get("userName", ""),
            "rating":       r.get("score", None),
            "review_text":  r.get("content", ""),
            "thumbs_up":    r.get("thumbsUpCount", 0),
            "date":         r.get("at", None),
            "app_version":  r.get("appVersion", ""),
            "reply_text":   r.get("replyContent", ""),
            "reply_date":   r.get("repliedAt", None),
        })

    print(f"  Done — {len(records)} reviews collected for {app_name}")
    return records


def main():
    all_records = []

    for app_name, app_id in APPS.items():
        records = scrape_app(app_name, app_id, REVIEWS_PER_APP)
        all_records.extend(records)
        time.sleep(2)  # pause between apps

    df = pd.DataFrame(all_records)

    # Basic cleaning
    df["review_text"] = df["review_text"].str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["review_text"].str.len() > 10]  # drop near-empty reviews
    df = df.drop_duplicates(subset=["review_id"])

    # Filter to last 12 months
    cutoff = pd.Timestamp.now() - pd.DateOffset(months=12)
    df = df[df["date"] >= cutoff]

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"qcommerce_reviews_{timestamp}.csv"
    df.to_csv(filename, index=False)

    print(f"\n=== Done ===")
    print(f"Total reviews collected : {len(df)}")
    print(f"Reviews per app:")
    print(df["app"].value_counts().to_string())
    print(f"\nSaved to: {filename}")

    # Quick preview
    print("\nSample rows:")
    print(df[["app", "rating", "date", "review_text"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()