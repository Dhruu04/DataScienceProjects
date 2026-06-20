import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

# Set styles for plots
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_URL = "https://raw.githubusercontent.com/customer-pos-analytics/data/master/Online%20Retail%20Sample.csv"

def generate_synthetic_transactions(num_customers=400, num_items=50, num_transactions=8000):
    """Generates realistic e-commerce transactions with built-in product affinity rules."""
    np.random.seed(42)
    
    customer_ids = [10000 + i for i in range(num_customers)]
    
    # Products catalog
    product_catalog = [
        # Group 1: Breakfast / Coffee (High correlation)
        ("10001", "Premium Coffee Beans", 12.0),
        ("10002", "French Press Coffee Maker", 25.0),
        ("10003", "Stainless Steel Mug", 15.0),
        ("10004", "Organic Whole Milk", 3.5),
        ("10005", "Breakfast Granola", 6.0),
        
        # Group 2: Tech / Office
        ("20001", "Wireless Ergonomic Mouse", 45.0),
        ("20002", "Mechanical Keyboard", 85.0),
        ("20003", "Dual Monitor Stand", 60.0),
        ("20004", "Desk Blotter Pad", 20.0),
        ("20005", "LED Desk Lamp", 35.0),
        
        # Group 3: Fitness
        ("30001", "Resistance Bands Set", 18.0),
        ("30002", "Yoga Mat Eco-Friendly", 28.0),
        ("30003", "Stainless Water Bottle", 22.0),
        ("30004", "Foam Muscle Roller", 15.0),
        ("30005", "Adjustable Jump Rope", 12.0),
        
        # Group 4: Home Decor
        ("40001", "Scented Soy Candle", 10.0),
        ("40002", "Ceramic Flower Vase", 18.0),
        ("40003", "Fleece Throw Blanket", 30.0),
        ("40004", "Macrame Wall Hanging", 25.0),
        ("40005", "Decorative Cushions (Set of 2)", 35.0),
    ]
    
    data = []
    
    # Base affinity probabilities: if user buys coffee, higher prob of press/mug
    for i in range(num_transactions):
        cid = np.random.choice(customer_ids)
        invoice_no = f"INV{100000 + i % 1500}"
        
        # Determine category focus based on customer ID to create distinct purchase histories
        segment = cid % 4
        if segment == 0:
            # Breakfast affinity
            probs = [0.45, 0.20, 0.20, 0.10, 0.05] + [0.01]*15
        elif segment == 1:
            # Tech affinity
            probs = [0.01]*5 + [0.45, 0.20, 0.20, 0.10, 0.05] + [0.01]*10
        elif segment == 2:
            # Fitness affinity
            probs = [0.01]*10 + [0.45, 0.20, 0.20, 0.10, 0.05] + [0.01]*5
        else:
            # Decor affinity
            probs = [0.01]*15 + [0.45, 0.20, 0.20, 0.10, 0.05]
            
        # Normalize probabilities
        probs = np.array(probs) / sum(probs)
        
        # Draw product
        prod_idx = np.random.choice(len(product_catalog), p=probs)
        stock_code, desc, price = product_catalog[prod_idx]
        
        quantity = np.random.randint(1, 4)
        data.append([invoice_no, stock_code, desc, quantity, cid])
        
    df = pd.DataFrame(data, columns=["InvoiceNo", "StockCode", "Description", "Quantity", "CustomerID"])
    return df, product_catalog

def load_data():
    """Attempts to load retail transactions or generates synthetic transactions."""
    print("Loading retail transactional data...")
    try:
        df_raw = pd.read_csv(DATA_URL, encoding='ISO-8859-1')
        # Format df_raw
        df = df_raw.dropna(subset=['CustomerID', 'StockCode', 'Description'])
        df = df.copy()
        df['CustomerID'] = df['CustomerID'].astype(int)
        product_catalog = df[['StockCode', 'Description']].drop_duplicates().values.tolist()
        print(f"Data loaded from URL. Shape: {df.shape}")
        return df, product_catalog
    except Exception as e:
        print(f"Error loading transactional URL data: {e}")
        print("Generating realistic synthetic transactional database with product affinities...")
        df, product_catalog = generate_synthetic_transactions(500, 20, 10000)
        print(f"Synthetic transaction dataset generated. Shape: {df.shape}")
        return df, product_catalog

def run_market_basket_analysis(df, min_support=0.01, min_confidence=0.1):
    """Custom implementation of Association Rule Mining (Apriori-like)."""
    print("Running Custom Market Basket Analysis...")
    
    # 1. Calculate transactions count
    total_invoices = df['InvoiceNo'].nunique()
    
    # Group items per invoice
    basket = df.groupby('InvoiceNo')['StockCode'].apply(set).tolist()
    
    # 2. Get Single Item Support
    item_counts = {}
    for transaction in basket:
        for item in transaction:
            item_counts[item] = item_counts.get(item, 0) + 1
            
    frequent_items = {item: count / total_invoices for item, count in item_counts.items() if count / total_invoices >= min_support}
    
    # 3. Get Double Item Support (Pairs)
    pair_counts = {}
    for transaction in basket:
        transaction_list = list(transaction)
        for i in range(len(transaction_list)):
            for j in range(i+1, len(transaction_list)):
                item_a = transaction_list[i]
                item_b = transaction_list[j]
                
                # Filter out pairs not in frequent items to speed up
                if item_a in frequent_items and item_b in frequent_items:
                    pair = tuple(sorted([item_a, item_b]))
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
                    
    # 4. Generate Association Rules
    rules = []
    for pair, count in pair_counts.items():
        support = count / total_invoices
        if support >= min_support:
            item_a, item_b = pair
            support_a = frequent_items[item_a]
            support_b = frequent_items[item_b]
            
            # Rule 1: A -> B
            conf_a_b = support / support_a
            lift_a_b = conf_a_b / support_b
            if conf_a_b >= min_confidence:
                rules.append([item_a, item_b, support, conf_a_b, lift_a_b])
                
            # Rule 2: B -> A
            conf_b_a = support / support_b
            lift_b_a = conf_b_a / support_a
            if conf_b_a >= min_confidence:
                rules.append([item_b, item_a, support, conf_b_a, lift_b_a])
                
    rules_df = pd.DataFrame(rules, columns=['Antecedent', 'Consequent', 'Support', 'Confidence', 'Lift'])
    rules_df = rules_df.sort_values(by='Lift', ascending=False)
    return rules_df

def build_collaborative_filtering(df):
    """Builds an Item-Item Cosine Similarity recommendation matrix."""
    print("Building Item-Item Collaborative Filtering model...")
    
    # Create User-Item matrix (Pivot table)
    # We will use Quantity purchased as values, filling NaNs with 0
    pivot_df = df.pivot_table(index='CustomerID', columns='StockCode', values='Quantity', aggfunc='sum', fill_value=0)
    
    # Calculate Item-Item similarity based on purchases
    item_sim = cosine_similarity(pivot_df.T)
    item_sim_df = pd.DataFrame(item_sim, index=pivot_df.columns, columns=pivot_df.columns)
    
    return pivot_df, item_sim_df

def get_recommendations_for_user(customer_id, pivot_df, item_sim_df, product_lookup, top_n=5):
    """Calculates product recommendations for a specific customer based on item similarities."""
    if customer_id not in pivot_df.index:
        return []
        
    user_purchases = pivot_df.loc[customer_id]
    bought_items = user_purchases[user_purchases > 0].index.tolist()
    
    scores = {}
    for bought_item in bought_items:
        if bought_item not in item_sim_df.index:
            continue
            
        # Get similarities for bought item
        similar_items = item_sim_df[bought_item]
        user_qty = user_purchases[bought_item]
        
        for item, sim in similar_items.items():
            if item in bought_items:
                continue # Skip items user already bought
                
            # Weighted recommendation score: similarity * quantity purchased
            scores[item] = scores.get(item, 0.0) + (sim * user_qty)
            
    # Sort and return descriptions
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    
    recs = []
    for item, score in sorted_scores:
        desc = product_lookup.get(item, "Unknown Product")
        recs.append((item, desc, round(score, 2)))
        
    return recs

def plot_rules_heatmap(rules_df, product_lookup):
    """Plots and saves a heatmap showing the Lift between top product pairings."""
    print("Plotting top association rules heatmap...")
    # Get top 8 unique antecedents/consequents for a clean heatmap
    top_rules = rules_df.head(25)
    
    # Map codes to short names for visual readability
    rules_mapped = top_rules.copy()
    rules_mapped['Ant_Name'] = rules_mapped['Antecedent'].map(lambda x: product_lookup.get(x, x)[:20])
    rules_mapped['Cons_Name'] = rules_mapped['Consequent'].map(lambda x: product_lookup.get(x, x)[:20])
    
    pivot_lift = rules_mapped.pivot_table(index='Ant_Name', columns='Cons_Name', values='Lift', fill_value=0)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(pivot_lift, annot=True, fmt='.2f', cmap='YlOrRd', cbar_kws={'label': 'Lift'})
    plt.title('Product Association Rules Lift Matrix (Market Basket Analysis)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'association_rules_heatmap.png'), dpi=300)
    plt.close()

def save_report(rules_df, pivot_df, item_sim_df, product_lookup):
    """Outputs the recommendation engine text report."""
    # Run recommendation for a sample customer
    sample_cid = pivot_df.index[0]
    sample_recs = get_recommendations_for_user(sample_cid, pivot_df, item_sim_df, product_lookup)
    
    # Get customer purchase history
    history_codes = pivot_df.loc[sample_cid]
    history_codes = history_codes[history_codes > 0].index.tolist()
    history_items = [product_lookup.get(code, code) for code in history_codes]
    
    with open(os.path.join(OUTPUT_DIR, 'recommender_report.txt'), 'w') as f:
        f.write("=== Product Recommendation & Affinity Report ===\n\n")
        f.write(f"Total Unique Customers: {len(pivot_df)}\n")
        f.write(f"Total Unique Products: {item_sim_df.shape[0]}\n\n")
        
        f.write("--- Top 8 Association Rules (Market Basket Analysis) ---\n")
        for idx, row in rules_df.head(8).iterrows():
            ant_name = product_lookup.get(row['Antecedent'], row['Antecedent'])
            cons_name = product_lookup.get(row['Consequent'], row['Consequent'])
            f.write(f"- Rule: [{ant_name}] ==> [{cons_name}]\n")
            f.write(f"  Support: {row['Support']:.3f}, Confidence: {row['Confidence']:.3f}, Lift: {row['Lift']:.2f}\n")
        f.write("\n")
        
        f.write(f"--- Sample Recommendations for Customer ID: {sample_cid} ---\n")
        f.write("Customer Purchase History:\n")
        for item in history_items:
            f.write(f"  * {item}\n")
        f.write("\nRecommended Products (Item-Item Collaborative Filtering):\n")
        if sample_recs:
            for rank, (code, desc, score) in enumerate(sample_recs, 1):
                f.write(f"  {rank}. [{desc}] (Code: {code}) - recommendation strength score: {score}\n")
        else:
            f.write("  No recommendations available (insufficient transaction logs).\n")
            
    print("Recommendation engine report saved successfully.")

if __name__ == "__main__":
    df, product_catalog = load_data()
    
    # Build lookup dictionary for product names
    product_lookup = {}
    for row in product_catalog:
        # Some catalogs might contain codes and desc
        if len(row) >= 2:
            product_lookup[str(row[0])] = str(row[1])
            
    rules_df = run_market_basket_analysis(df)
    pivot_df, item_sim_df = build_collaborative_filtering(df)
    
    plot_rules_heatmap(rules_df, product_lookup)
    save_report(rules_df, pivot_df, item_sim_df, product_lookup)
    print("Project 7 processing completed successfully!")
