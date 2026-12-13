# Written Insights Summary (complete after running the dashboard)

## 1. Dataset and preparation
The analysis used [number] transaction rows, [number] orders and [number] unique customers.
Missing/invalid values were handled by removing rows with missing IDs, dates, products, quantities or prices, and non-positive quantities.

## 2. Customer segmentation
The selected number of clusters was [K]. The silhouette score was [score].
- Segment 1: [name], [share]% of customers. Key traits: [recency, frequency, spend].
- Segment 2: [name], [share]% of customers. Key traits: [recency, frequency, spend].
- Segment 3: [name], [share]% of customers. Key traits: [recency, frequency, spend].

## 3. Association rules
Apriori thresholds: minimum support = 0.01; minimum confidence = 0.50.
Strongest rule: [antecedent] → [consequent], support [x], confidence [y], lift [z].
Interpretation: [explain what the rule means for a customer basket].

## 4. Business recommendations
- High-value customers: loyalty benefits, early access and premium bundles.
- Frequent value shoppers: replenishment reminders and multi-buy promotions.
- At-risk customers: targeted win-back campaigns using relevant product pairings.
- Other/developing customers: starter bundles and personalized cross-sells.

Replace these example recommendations with actions that match the actual segment profiles and association rules shown by your dashboard.
