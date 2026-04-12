# Indian Quick Commerce — Review Intelligence

A data analysis of 4,472 Play Store reviews across Blinkit, Swiggy Instamart and BigBasket Now, using Python and an LLM to uncover what's actually driving user dissatisfaction in Indian quick commerce.

📄 Read the full article on Medium: https://medium.com/@kulkarniprutha1/speed-isnt-the-problem-i-analysed-4-472-quick-commerce-reviews-to-find-out-what-is-9ae8cc97ea16


---

## What this project does

- Scrapes Play Store reviews for 3 quick commerce apps
- Uses Groq's Llama 3 to tag each review by theme and sentiment
- Analyses and visualises patterns across 6 complaint categories
- Surfaces product recommendations backed by data

---

## Key finding

Customer support scores an average rating of **1.44/5** across all three apps — lower than delivery speed, product quality, or any other category. Speed has been solved. Recovery hasn't.

---

## Scripts

| File | What it does |
|---|---|
| `main.py` | Scrapes Play Store reviews using `google-play-scraper` |
| `tag_reviews.py` | Tags each review with theme + sentiment using Groq LLM |
| `analyze.py` | Generates 6 charts for analysis and the Medium article |

---

## Setup

```bash
pip install google-play-scraper groq pandas matplotlib seaborn python-dotenv tqdm
```

Create a `.env` file:
```
GROQ_API_KEY=your_key_here
```

---

## Run

```bash
# Step 1 — scrape
python main.py

# Step 2 — tag (run daily, auto-resumes)
python tag_reviews.py --input qcommerce_reviews_XXXXXX.csv

# Step 3 — analyse
python analyze.py --input qcommerce_reviews_tagged.csv
```

---

## Stack

Python · Pandas · Matplotlib · Groq (Llama 3) · google-play-scraper
