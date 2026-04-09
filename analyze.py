"""
Quick Commerce Review Analyzer
Generates 6 publication-ready charts from your tagged reviews CSV.

Setup:
    pip install pandas matplotlib seaborn

Run:
    python analyze.py --input qcommerce_reviews_tagged.csv

Output: a /charts folder with 6 PNG files ready for your Medium article.
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
import argparse

APP_COLORS = {
    'Blinkit':          '#F5A623',
    'Swiggy Instamart': '#FC8019',
    'BB Now':           '#6DB33F',
}
SENT_COLORS = {
    'positive': '#4CAF82',
    'negative': '#E05C5C',
    'neutral':  '#A0A0A0',
}
THEME_LABELS = {
    'delivery_speed':       'Delivery Speed',
    'customer_support':     'Customer Support',
    'product_quality':      'Product Quality',
    'pricing_and_offers':   'Pricing & Offers',
    'app_ux':               'App UX',
    'catalog_availability': 'Catalog Availability',
    'other':                'Other',
}
THEME_ORDER = [
    'Customer Support', 'Delivery Speed', 'Product Quality',
    'Pricing & Offers', 'App UX', 'Catalog Availability'
]

plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'figure.dpi':       150,
})


def load_data(input_file):
    df = pd.read_csv(input_file)
    df = df[df['theme'] != 'other'].copy()
    df['theme_label'] = df['theme'].map(THEME_LABELS)
    return df


def chart1_positive_pct(df, apps, outdir):
    pos_pct = (
        df[df['sentiment'] == 'positive'].groupby('app').size()
        / df.groupby('app').size() * 100
    ).reindex(apps).round(1)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    bars = ax.barh(apps, pos_pct.values,
                   color=[APP_COLORS[a] for a in apps], height=0.5, zorder=2)
    for bar, val in zip(bars, pos_pct.values):
        ax.text(val + 0.8, bar.get_y() + bar.get_height()/2,
                f'{val}%', va='center', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 85)
    ax.set_xlabel('% of reviews that are positive')
    ax.set_title('Overall satisfaction — % positive reviews',
                 fontsize=13, fontweight='bold', pad=12)
    ax.axvline(50, color='#ccc', linewidth=1, linestyle='--', zorder=1)
    ax.text(50.5, -0.55, '50% line', fontsize=9, color='#999')
    ax.grid(axis='x', alpha=0.3, zorder=0)
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart1_positive_pct.png', bbox_inches='tight')
    plt.close()
    print('Chart 1 saved — positive % per app')


def chart2_theme_ratings(df, outdir):
    theme_rating = df.groupby('theme_label')['rating'].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ['#E05C5C' if v < 2 else '#F5A623' if v < 3.5 else '#4CAF82'
              for v in theme_rating.values]
    bars = ax.barh(theme_rating.index, theme_rating.values,
                   color=colors, height=0.5, zorder=2)
    for bar, val in zip(bars, theme_rating.values):
        ax.text(val + 0.03, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', va='center', fontsize=11, fontweight='bold')
    ax.set_xlim(0, 5.5)
    ax.set_xlabel('Average star rating (out of 5)')
    ax.set_title('Which issues hurt ratings the most?',
                 fontsize=13, fontweight='bold', pad=12)
    ax.axvline(3, color='#ccc', linewidth=1, linestyle='--', zorder=1)
    ax.grid(axis='x', alpha=0.3, zorder=0)
    red_p   = mpatches.Patch(color='#E05C5C', label='Critical (< 2★)')
    amber_p = mpatches.Patch(color='#F5A623', label='Poor (2–3.5★)')
    green_p = mpatches.Patch(color='#4CAF82', label='Acceptable (> 3.5★)')
    ax.legend(handles=[red_p, amber_p, green_p], fontsize=9, loc='lower right')
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart2_theme_ratings.png', bbox_inches='tight')
    plt.close()
    print('Chart 2 saved — avg rating by theme')


def chart3_heatmap(df, apps, outdir):
    pivot = df[df['sentiment'] == 'negative'].groupby(
        ['app', 'theme_label']).size().unstack(fill_value=0)
    pivot_pct = (pivot.div(df.groupby('app').size(), axis=0) * 100).round(1)
    pivot_pct = pivot_pct.reindex(
        columns=[t for t in THEME_ORDER if t in pivot_pct.columns])
    pivot_pct = pivot_pct.reindex(apps)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    sns.heatmap(pivot_pct, annot=True, fmt='.1f', cmap='Reds',
                linewidths=0.5, ax=ax,
                cbar_kws={'label': "% of app's reviews (negative)"},
                annot_kws={'size': 11, 'weight': 'bold'})
    ax.set_title('Competitive pain-point heatmap — % negative reviews per theme',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.tick_params(axis='x', rotation=25)
    ax.tick_params(axis='y', rotation=0)
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart3_heatmap.png', bbox_inches='tight')
    plt.close()
    print('Chart 3 saved — competitive heatmap')


def chart4_sentiment_stacked(df, apps, outdir):
    sent_counts = df.groupby(['app', 'sentiment']).size().unstack(fill_value=0)
    sent_counts = sent_counts.reindex(apps)
    sent_pct = sent_counts.div(sent_counts.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(8, 4))
    bottom_pos = [0] * len(apps)
    for sent in ['positive', 'neutral', 'negative']:
        if sent not in sent_pct.columns:
            continue
        vals = sent_pct[sent].values
        bars = ax.bar(apps, vals, bottom=bottom_pos,
                      color=SENT_COLORS[sent], label=sent.capitalize(), zorder=2)
        for bar, val, bot in zip(bars, vals, bottom_pos):
            if val > 5:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bot + val/2, f'{val:.0f}%',
                        ha='center', va='center', fontsize=11,
                        fontweight='bold', color='white')
        bottom_pos = [b + v for b, v in zip(bottom_pos, vals)]

    ax.set_ylabel('% of reviews')
    ax.set_title('Sentiment breakdown per app',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_ylim(0, 110)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart4_sentiment_stacked.png', bbox_inches='tight')
    plt.close()
    print('Chart 4 saved — sentiment stacked bar')


def chart5_negative_by_theme_app(df, apps, outdir):
    neg_df = df[df['sentiment'] == 'negative']
    theme_app = neg_df.groupby(['theme_label', 'app']).size().unstack(fill_value=0)
    theme_app = theme_app.reindex(
        index=[t for t in THEME_ORDER if t in theme_app.index])
    theme_app = theme_app.reindex(columns=apps)

    x = range(len(theme_app))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, app in enumerate(apps):
        offset = (i - 1) * width
        ax.bar([xi + offset for xi in x], theme_app[app],
               width=width, label=app, color=APP_COLORS[app], zorder=2)
    ax.set_xticks(list(x))
    ax.set_xticklabels(theme_app.index, rotation=20, ha='right')
    ax.set_ylabel('Number of negative reviews')
    ax.set_title('Negative review count by theme and app',
                 fontsize=13, fontweight='bold', pad=12)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart5_negative_by_theme_app.png', bbox_inches='tight')
    plt.close()
    print('Chart 5 saved — negative by theme and app')


def chart6_review_volume(df, apps, outdir):
    vol = df['app'].value_counts().reindex(apps)
    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        vol.values,
        labels=apps,
        colors=[APP_COLORS[a] for a in apps],
        autopct='%1.0f%%',
        startangle=140,
        pctdistance=0.75,
        wedgeprops={'linewidth': 1, 'edgecolor': 'white'}
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight('bold')
        at.set_color('white')
    ax.set_title('Review volume by app', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(f'{outdir}/chart6_review_volume.png', bbox_inches='tight')
    plt.close()
    print('Chart 6 saved — review volume pie')


def print_summary(df, apps):
    print('\n' + '='*50)
    print('SUMMARY STATS')
    print('='*50)
    print(f'Total reviews (excl. "other"): {len(df)}')
    print(f'\nReviews per app:')
    print(df['app'].value_counts().to_string())
    print(f'\nAvg rating per app:')
    print(df.groupby('app')['rating'].mean().round(2).to_string())
    print(f'\nPositive % per app:')
    pos_pct = (
        df[df['sentiment']=='positive'].groupby('app').size()
        / df.groupby('app').size() * 100
    ).round(1)
    print(pos_pct.to_string())
    print(f'\nAvg rating by theme (sorted):')
    print(df.groupby('theme_label')['rating'].mean().round(2)
          .sort_values().to_string())
    print(f'\nTop complaint per app:')
    for app in apps:
        top = (df[(df['app']==app) & (df['sentiment']=='negative')]
               ['theme_label'].value_counts())
        if not top.empty:
            print(f'  {app}: {top.index[0]} ({top.iloc[0]} reviews)')
    print('='*50)


def main(input_file, outdir):
    os.makedirs(outdir, exist_ok=True)
    print(f'Loading: {input_file}')
    df = load_data(input_file)
    apps = [a for a in ['Blinkit', 'Swiggy Instamart', 'BB Now']
            if a in df['app'].unique()]

    print(f'Generating charts for {len(df)} reviews across {len(apps)} apps...\n')

    chart1_positive_pct(df, apps, outdir)
    chart2_theme_ratings(df, outdir)
    chart3_heatmap(df, apps, outdir)
    chart4_sentiment_stacked(df, apps, outdir)
    chart5_negative_by_theme_app(df, apps, outdir)
    chart6_review_volume(df, apps, outdir)

    print_summary(df, apps)
    print(f'\nAll charts saved to: {outdir}/')
    print('Upload these directly to your Medium article.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate analysis charts for quick commerce reviews')
    parser.add_argument('--input',  required=True,
                        help='Tagged CSV from tag_reviews.py')
    parser.add_argument('--outdir', default='charts',
                        help='Output folder for charts (default: charts)')
    args = parser.parse_args()
    main(args.input, args.outdir)