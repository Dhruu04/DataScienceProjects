import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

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

# URL of the dataset mirror
DATA_URL = "https://raw.githubusercontent.com/customer-pos-analytics/data/master/Online%20Retail%20Sample.csv"

def generate_synthetic_transactions(num_customers=500, num_records=10000):
    """Generates highly realistic e-commerce transactional data for RFM segmentation."""
    np.random.seed(42)
    
    customer_ids = [float(10000 + i) for i in range(num_customers)]
    countries = ["United Kingdom", "Germany", "France", "Spain", "Netherlands", "Belgium"]
    country_probs = [0.8, 0.05, 0.05, 0.04, 0.03, 0.03]
    
    # Products catalog
    products = [
        ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 2.55),
        ("71053", "WHITE METAL LANTERN", 3.39),
        ("84406B", "CREAM CUPID HEARTS COAT HANGER", 2.75),
        ("84029G", "KNITTED UNION FLAG HOT WATER BOTTLE", 4.25),
        ("84029E", "RED WOOLLY HANGING HEART T-LIGHT HOLDER", 2.95),
        ("22752", "SET 7 BABUSHKA NESTING BOXES", 8.50),
        ("21730", "GLASS STAR FROSTED T-LIGHT HOLDER", 4.25),
        ("22633", "HAND WARMER UNION JACK", 1.85),
        ("22632", "HAND WARMER RED RETROSPOT", 1.85),
        ("84879", "ASSORTED COLOUR BIRD ORNAMENT", 1.69),
        ("22386", "JUMBO BAG PINK POLKADOT", 1.95),
        ("POST", "POSTAGE", 18.00)
    ]
    
    data = []
    
    # Create customer profiles to guide RFM generation
    customer_profiles = {}
    for cid in customer_ids:
        # Define if customer is High value, Medium value, or Low value
        profile_type = np.random.choice(["VIP", "Regular", "Occasional"], p=[0.1, 0.6, 0.3])
        country = np.random.choice(countries, p=country_probs)
        customer_profiles[cid] = (profile_type, country)

    start_date = pd.to_datetime("2025-01-01")
    
    for i in range(num_records):
        cid = np.random.choice(customer_ids)
        profile, country = customer_profiles[cid]
        
        # Determine number of items & frequency based on profile
        if profile == "VIP":
            quantity = np.random.randint(10, 100)
            recency_days = np.random.randint(1, 30)  # Active recently
        elif profile == "Regular":
            quantity = np.random.randint(2, 20)
            recency_days = np.random.randint(15, 120)
        else:
            quantity = np.random.randint(1, 5)
            recency_days = np.random.randint(100, 360) # Churned/inactive
            
        prod_idx = np.random.randint(0, len(products))
        stock_code, desc, unit_price = products[prod_idx]
        
        # Add price variance
        unit_price = round(unit_price * np.random.uniform(0.9, 1.1), 2)
        
        invoice_date = start_date + pd.to_timedelta(recency_days + np.random.normal(0, 5), unit='D')
        # Keep dates realistic
        if invoice_date > pd.to_datetime("2025-12-31"):
            invoice_date = pd.to_datetime("2025-12-31")
            
        invoice_no = f"{536365 + i % 2000}"
        if np.random.rand() < 0.02: # 2% cancellations
            invoice_no = f"C{invoice_no}"
            quantity = -abs(quantity)
            
        data.append([
            invoice_no, stock_code, desc, quantity,
            invoice_date.strftime("%Y-%m-%d %H:%M"), unit_price, cid, country
        ])
        
    cols = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    return pd.DataFrame(data, columns=cols)

def load_data():
    """Load data from raw URL or generate synthetic data as fallback."""
    print("Attempting to load transactional retail dataset...")
    try:
        # Some URLs might need specific encoding
        df = pd.read_csv(DATA_URL, encoding='ISO-8859-1')
        print(f"Dataset successfully loaded from URL. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Generating a realistic synthetic dataset as a fallback...")
        df = generate_synthetic_transactions(600, 15000)
        print(f"Synthetic dataset generated. Shape: {df.shape}")
        return df

def preprocess_and_calculate_rfm(df):
    """Clean transaction data and calculate Recency, Frequency, and Monetary scores."""
    print("Cleaning data and calculating RFM scores...")
    # Drop rows without CustomerID
    df_clean = df.dropna(subset=['CustomerID'])
    df_clean = df_clean.copy()
    df_clean['CustomerID'] = df_clean['CustomerID'].astype(int)
    
    # Remove cancellations
    df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]
    df_clean = df_clean[df_clean['Quantity'] > 0]
    
    # Calculate Total Spend
    df_clean['TotalSpend'] = df_clean['Quantity'] * df_clean['UnitPrice']
    
    # Parse dates
    df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'], errors='coerce')
    df_clean = df_clean.dropna(subset=['InvoiceDate'])
    
    # Reference date is max date + 1 day
    ref_date = df_clean['InvoiceDate'].max() + pd.Timedelta(days=1)
    
    # Aggregate to RFM
    rfm = df_clean.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (ref_date - x.max()).days, # Recency
        'InvoiceNo': 'nunique',                             # Frequency
        'TotalSpend': 'sum'                                 # Monetary
    }).rename(columns={
        'InvoiceDate': 'Recency',
        'InvoiceNo': 'Frequency',
        'TotalSpend': 'Monetary'
    })
    
    # Filter out customers with non-positive values (essential for log-transform)
    rfm = rfm[(rfm['Recency'] > 0) & (rfm['Frequency'] > 0) & (rfm['Monetary'] > 0)]
    return rfm

def plot_rfm_distributions(rfm):
    """Plot histograms showing highly skewed RFM distributions before scaling."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    sns.histplot(rfm['Recency'], kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title('Recency (Days since last order)')
    
    sns.histplot(rfm['Frequency'], kde=True, ax=axes[1], color='lightgreen')
    axes[1].set_title('Frequency (Unique Orders)')
    
    sns.histplot(rfm['Monetary'], kde=True, ax=axes[2], color='salmon')
    axes[2].set_title('Monetary (Total Spend)')
    
    plt.suptitle('Original RFM Distributions (Unscaled)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rfm_distributions.png'), dpi=300)
    plt.close()

def perform_clustering(rfm):
    """Transform, scale RFM data, run diagnostics (Elbow & Silhouette), and apply K-Means clustering."""
    print("Pre-processing RFM data (Log transform + Standard scaling)...")
    
    # Log transform to reduce skewness
    rfm_log = np.log(rfm)
    
    # Scale data
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)
    rfm_scaled_df = pd.DataFrame(rfm_scaled, index=rfm.index, columns=rfm.columns)
    
    # Run Elbow and Silhouette diagnostics
    print("Running clustering diagnostics...")
    inertias = []
    silhouette_scores = []
    k_range = range(2, 10)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(rfm_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(rfm_scaled, kmeans.labels_))
        
    # Plot Elbow Curve and Silhouette Scores
    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    color = 'tab:red'
    ax1.set_xlabel('Number of Clusters (K)')
    ax1.set_ylabel('Inertia (SSE)', color=color)
    ax1.plot(k_range, inertias, 'o-', color=color, linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Silhouette Score', color=color)
    ax2.plot(k_range, silhouette_scores, 's--', color=color, linewidth=2)
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title('Elbow Method (Inertia) & Silhouette Score Analysis')
    fig.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'elbow_silhouette.png'), dpi=300)
    plt.close()
    
    # Select optimal K = 4 for clear business segments
    optimal_k = 4
    print(f"Applying K-Means with K={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    kmeans.fit(rfm_scaled)
    
    # Assign labels back
    rfm_clustered = rfm.copy()
    rfm_clustered['Cluster'] = kmeans.labels_
    
    # Map cluster numbers to meaningful business labels
    # We will map based on average monetary value to order them logically
    cluster_means = rfm_clustered.groupby('Cluster')['Monetary'].mean().sort_values(ascending=False)
    
    # Rank ordering mapping
    # Rank 0 (highest monetary) -> Champions
    # Rank 1 -> Loyal Customers
    # Rank 2 -> At Risk / Churning
    # Rank 3 (lowest monetary) -> Lost / Low Value
    mapping = {
        cluster_means.index[0]: "Champions",
        cluster_means.index[1]: "Loyalists",
        cluster_means.index[2]: "At-Risk Customers",
        cluster_means.index[3]: "Lost / Dormant"
    }
    
    rfm_clustered['Segment'] = rfm_clustered['Cluster'].map(mapping)
    return rfm_clustered, rfm_scaled_df, mapping

def plot_pca_clusters(rfm_scaled_df, rfm_clustered):
    """Run PCA to project data into 2D and save cluster visualization."""
    pca = PCA(n_components=2, random_state=42)
    pca_transformed = pca.fit_transform(rfm_scaled_df)
    
    pca_df = pd.DataFrame(
        pca_transformed, 
        index=rfm_scaled_df.index, 
        columns=['PC1 (Recency & Frequency)', 'PC2 (Monetary & Variance)']
    )
    pca_df['Segment'] = rfm_clustered['Segment']
    
    plt.figure(figsize=(9, 7))
    sns.scatterplot(
        x='PC1 (Recency & Frequency)', 
        y='PC2 (Monetary & Variance)', 
        hue='Segment', 
        data=pca_df,
        palette='Set1',
        alpha=0.8,
        edgecolor='w',
        s=70
    )
    plt.title('Customer Segments PCA Scatter Plot (2D Projection)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'pca_clusters.png'), dpi=300)
    plt.close()

def plot_segment_profiles(rfm_clustered):
    """Create bar charts showing the mean RFM metrics per customer segment."""
    segment_summary = rfm_clustered.groupby('Segment').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'Cluster': 'count'
    }).rename(columns={'Cluster': 'CustomerCount'})
    
    # Plot mean values on log-scale for better visual comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Reorder segments logically
    order = ["Champions", "Loyalists", "At-Risk Customers", "Lost / Dormant"]
    
    sns.barplot(x=segment_summary.index, y='Recency', data=segment_summary, order=order, ax=axes[0], palette='Set1')
    axes[0].set_title('Average Recency (Days, Lower is Better)')
    axes[0].set_ylabel('Mean Recency (Days)')
    axes[0].tick_params(axis='x', rotation=30)
    
    sns.barplot(x=segment_summary.index, y='Frequency', data=segment_summary, order=order, ax=axes[1], palette='Set1')
    axes[1].set_title('Average Frequency (Unique Orders, Higher is Better)')
    axes[1].set_ylabel('Mean Frequency (Orders)')
    axes[1].tick_params(axis='x', rotation=30)
    
    sns.barplot(x=segment_summary.index, y='Monetary', data=segment_summary, order=order, ax=axes[2], palette='Set1')
    axes[2].set_title('Average Monetary (Revenue ($), Higher is Better)')
    axes[2].set_ylabel('Mean Spend ($)')
    axes[2].tick_params(axis='x', rotation=30)
    
    plt.suptitle('Customer Segment Behavioral Profiles')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rfm_profiles.png'), dpi=300)
    plt.close()
    
    # Save text report
    with open(os.path.join(OUTPUT_DIR, 'customer_segments_summary.txt'), 'w') as f:
        f.write("=== Customer Segmentation & RFM Analysis Report ===\n\n")
        f.write(f"Total customers segmented: {len(rfm_clustered)}\n\n")
        f.write("--- Customer Segment Metrics Summary ---\n")
        f.write(segment_summary.to_string())
        f.write("\n\n")
        f.write("--- Strategic Action Plans by Segment ---\n")
        f.write("1. Champions (Low Recency, High Frequency, High Spend)\n")
        f.write("   - Strategy: Reward loyalty. Offer early access to new product lines. Ask for testimonials.\n")
        f.write("2. Loyalists (Medium Recency, High Frequency, Medium/High Spend)\n")
        f.write("   - Strategy: Cross-sell related items. Upsell premium services or memberships.\n")
        f.write("3. At-Risk Customers (High Recency, Low/Medium Frequency, Medium Spend)\n")
        f.write("   - Strategy: Launch email win-back campaigns with target coupons. Solicit product feedback.\n")
        f.write("4. Lost / Dormant (Very High Recency, Very Low Frequency, Low Spend)\n")
        f.write("   - Strategy: Lower priority. Re-engage with low-cost remarketing. Otherwise, minimize acquisition spend.\n")
        
    print("Segment profiles and report saved successfully in 'outputs' folder.")

if __name__ == "__main__":
    df_raw = load_data()
    rfm = preprocess_and_calculate_rfm(df_raw)
    plot_rfm_distributions(rfm)
    rfm_clustered, rfm_scaled_df, mapping = perform_clustering(rfm)
    plot_pca_clusters(rfm_scaled_df, rfm_clustered)
    plot_segment_profiles(rfm_clustered)
    print("Project 2 processing completed successfully!")
