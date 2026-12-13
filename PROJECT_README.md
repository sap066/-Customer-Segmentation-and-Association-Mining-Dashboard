# Customer Segmentation & Association Mining Dashboard

An interactive Streamlit project using:
- **K-Means clustering** to create at least three customer segments.
- **Apriori** to discover product association rules.
- **Plotly + Streamlit** for an interactive business dashboard.

## Project contents

```text
retail_customer_insights_project/
├── retail_insights_dashboard.py
├── python_dependencies.txt
├── README.md
└── data/
    └── transactions.csv
```

## 1. Requirements

- Python 3.9 or newer
- Visual Studio Code
- Internet connection for the first-time package installation

## 2. Open in VS Code

1. Extract the ZIP file.
2. Open the extracted `customer_segmentation_association_mining` folder in VS Code.
3. Open **Terminal → New Terminal**.

## 3. Create and activate a virtual environment

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install packages

```bash
python -m pip install --upgrade pip
pip install -r python_dependencies.txt
```

## 5. Run the dashboard

```bash
streamlit run retail_insights_dashboard.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open it in your browser.

## Dataset format

The included `datasets/retail_purchase_records.csv` is synthetic retail transaction data intended for learning and demonstration. It contains one row per product line in an order.

Required columns:

| Column | Meaning |
|---|---|
| `customer_id` | Unique customer identifier |
| `order_id` | Unique order / basket identifier |
| `order_date` | Date of order |
| `product` | Product name |
| `quantity` | Quantity purchased |
| `unit_price` | Price per unit |

Optional column: `category`. If omitted, the app assigns `Uncategorized`.

You can upload your own CSV from the dashboard sidebar. Keep one row per product line and use consistent customer and order IDs.

## Analysis details

### Customer segmentation
The app aggregates transaction lines into customer-level features:
- Recency: days since the customer's latest purchase.
- Frequency: number of distinct orders.
- Monetary: total sales.
- Total items and average order value.
- Category-level spend.

Non-negative features are log-transformed and standardized before K-Means. The number of clusters is adjustable, with a minimum of 3. A PCA projection is used only to display the high-dimensional clusters in two dimensions.

### Association mining
Each order is converted into a product-presence basket. Apriori is run with default minimum support **0.01** and minimum confidence **0.50**, as required. Both thresholds can be adjusted in the sidebar. Rules are ranked by lift, confidence and support.

### Business recommendations
The dashboard gives heuristic segment labels based on average recency, frequency and monetary value, then provides retention, win-back, replenishment and cross-sell suggestions. Use the top association rules to choose product bundles and shelf placements.

## Notes for your assignment

- The included dataset is synthetic, not collected from a real retailer.
- Segment names are interpretable heuristic labels; K-Means itself discovers numeric clusters.
- For a formal report, explain the data cleaning, feature engineering, scaling, choice of K, cluster profiles, Apriori thresholds and at least 2–3 strongest rules.
- Consider testing several K values and comparing silhouette scores before selecting the final segmentation.
