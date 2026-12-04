# 🛍️ MallVision — Customer Behavior Explorer

<img width="1200" height="500" alt="download" src="https://github.com/user-attachments/assets/06acae34-94e8-44e3-bdb1-c69b8371c863" />


---

This project is built on unsupervised clustering in machine learning. It covers K-Means, Agglomerative Hierarchical Clustering and DBSCAN, compares how each algorithm groups mall customers by annual income and spending score, selects the number of clusters with the elbow method and silhouette score, and turns the resulting segments into marketing actions that help mall management decide whom to target and how.

---

## 📄 Problem Statement

<table>
  <tr>
    <td width="55%" valign="top">

A shopping mall holds data on 200 customers (gender, age, annual income and spending score) but treats them all alike, so promotions are not matched to how different customers actually spend.

**Clustering** — group customers into segments with similar income and spending behaviour (no target column).

The task is to explore and clean the data, encode and scale the features, build K-Means, Hierarchical and DBSCAN models, choose their parameters, compare them using silhouette score, cluster count and noise points, profile each segment, and recommend a marketing action and an algorithm for deployment.

    </td>
    <td width="45%" valign="top" align="center">
      <img
        src="https://github.com/user-attachments/assets/6af2f7bc-5255-401c-92ca-5b34baf5ab8f"
        width="380"
        alt="Customer shopping mall illustration"
      />
    </td>
  </tr>
</table>

---

## 📂 Project Files

| 📄 File / Folder | 📌 Description |
|------------------|----------------|
| 📓 `MallVision – Customer Behavior Explorer.ipynb` | Main notebook — EDA, preprocessing, clustering, comparison and business insights |
| 🌐 `MallVision – Customer Behavior Explorer.html` | HTML export of the notebook, viewable in a browser without Jupyter |
| 📊 `Mall_Customers.csv` | Mall customer dataset (200 records) |
| 📘 `README.md` | Project documentation and workflow guide |
| 📂 `Visuals` | Banners, workflow diagram and output graphs |

---

# 🛠 Tools Used

<div>
<img src="https://img.shields.io/badge/Python-172B4D?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Jupyter%20Notebook-244A73?style=for-the-badge&logo=jupyter&logoColor=white"/>
<img src="https://img.shields.io/badge/Pandas-315C87?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/NumPy-3B6F9C?style=for-the-badge&logo=numpy&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-477FA8?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/SciPy-568DB5?style=for-the-badge&logo=scipy&logoColor=white"/>
<img src="https://img.shields.io/badge/Matplotlib-315C87?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Seaborn-244A73?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/K--Means-172B4D?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Hierarchical-315C87?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/DBSCAN-477FA8?style=for-the-badge&logoColor=white"/>
</div>

---

## 🎬 Project Demo

<a href="https://drive.google.com/file/d/1wjJbPCsCKkx1DvVgVPra_X10lBQl_AaA/view?usp=sharing">
<img src="https://img.shields.io/badge/WATCH%20VIDEO-244A73?style=for-the-badge&logo=googledrive&logoColor=white"/>
</a>


---

### 🧬 Dataset Structure — Mall Customers Dataset

| Field Name | Data Type | Description | Notes |
|------------|-----------|-------------|-------|
| `CustomerID` | Integer | Unique identifier for each customer | Identifier only — dropped |
| `Gender` | Object | Male / Female | Label encoded (Female = 0, Male = 1) |
| `Age` | Integer | Customer age (18–70) | Used for profiling |
| `Annual Income (k$)` | Integer | Yearly income in thousand dollars (15–137) | 🎯 Clustering feature — renamed `Annual_Income` |
| `Spending Score (1-100)` | Integer | Score for spending behaviour (1–99 in this data) | 🎯 Clustering feature — renamed `Spending_Score` |

---

## 🧪 Part 1: Data Loading & Exploratory Data Analysis

<img width="1200" height="500" alt="download" src="https://github.com/user-attachments/assets/d2414f11-858e-45c8-9a3b-ff9e10d526ec" />

---

### 1. Load the data and inspect head, info, describe and shape.

```python
df = pd.read_csv('Mall_Customers.csv')
df.info()
df.describe()
print(df.shape)
```

🎯 Insight: The dataset has 200 rows and 5 columns with no missing values. The average age is 38.85, average income 60.56k$ and average spending score 50.2.

---

### 2. Rename and drop columns.

```python
df.rename(columns={'Annual Income (k$)': 'Annual_Income',
                   'Spending Score (1-100)': 'Spending_Score'}, inplace=True)
df.drop(columns=['CustomerID'], inplace=True)
```

🎯 Insight: Shorter column names make the code easier to read, and CustomerID is dropped because it says nothing about behaviour.

---

### 3. Encode Gender.

```python
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
```

🎯 Insight: Gender becomes numeric (Female = 0, Male = 1). The data has 112 female and 88 male customers.

---

### 4. Univariate distributions.

```python
sns.histplot(df['Age'], kde=True)
sns.histplot(df['Annual_Income'], kde=True)
sns.histplot(df['Spending_Score'], kde=True)
```

🎯 Insight: Histograms of Age, Annual Income and Spending Score show how customers are spread before any clustering.

---

### 5. Pairplot and correlation heatmap.

```python
sns.pairplot(df)
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
```

🎯 Insight: Annual Income and Spending Score have almost no linear correlation (0.01), yet their scatter plot shows clear groups. Age and Spending Score are mildly negatively correlated (-0.33).

---

## 🔧 Part 2: Feature Scaling & Feature Selection

<img width="1200" height="500" alt="download" src="https://github.com/user-attachments/assets/9c76dffa-fcd8-4569-a05a-11e00ca83542" />


---

### 6. Scale the numeric features.

```python
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[['Age', 'Annual_Income', 'Spending_Score']] = scaler.fit_transform(
    df[['Age', 'Annual_Income', 'Spending_Score']])
```

🎯 Insight: K-Means and DBSCAN are distance-based, so features are brought to mean 0 and standard deviation 1 to stop the wider-ranged feature from dominating.

---

### 7. Select the 2-feature subset.

```python
df_2f = df_scaled[['Annual_Income', 'Spending_Score']]
```

🎯 Insight: Income and spending score represent earning capacity and spending behaviour. Two features also allow direct 2D plots without PCA.

---

## 🤖 Part 3: K-Means Clustering

<img width="1200" height="500" alt="download" src="https://github.com/user-attachments/assets/59c51965-d071-480b-bf02-8f756143699f" />


---


### 8. Elbow method.

```python
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(df_2f)
    inertia.append(kmeans.inertia_)
```

🎯 Insight: Inertia (WCSS) keeps falling as k grows, and the elbow is marked at k = 5.

---

### 9. Silhouette score for k = 2 to 10.

```python
labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(df_2f)
score = silhouette_score(df_2f, labels)
```

🎯 Insight: Best k is 5 with a silhouette score of 0.555, which agrees with the elbow method.

---

### 10. Fit the final K-Means model.

```python
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['KMeans_Cluster'] = kmeans.fit_predict(df_2f)
```


🎯 Insight: Five groups are visible — one in the centre and one towards each corner of the income vs spending plot.

---

### 11. Cluster profile table.

```python
df.groupby('KMeans_Cluster')[['Age', 'Annual_Income', 'Spending_Score']].mean()
```

| Cluster | Segment | Customers | Avg Age | Avg Income (k$) | Avg Spending Score |
|---------|---------|-----------|---------|-----------------|--------------------|
| 0 | Average Customers | 81 | 42.7 | 55.3 | 49.5 |
| 1 | High Income – High Spending | 39 | 32.7 | 86.5 | 82.1 |
| 2 | Low Income – High Spending | 22 | 25.3 | 25.7 | 79.4 |
| 3 | High Income – Low Spending | 35 | 41.1 | 88.2 | 17.1 |
| 4 | Low Income – Low Spending | 23 | 45.2 | 26.3 | 20.9 |

🎯 Insight: Average customers are the largest group (40.5%). The high-spending segments are also the youngest on average.

---

## 🌳 Part 4: Agglomerative Hierarchical Clustering

<img width="1200" height="500" alt="download" src="https://github.com/user-attachments/assets/95f7b1c2-604f-40fd-9f61-6aae7d6c15bb" />


---


### 12. Dendrogram with Ward linkage.

```python
Z = linkage(df_2f, method='ward')
dendrogram(Z)
```


🎯 Insight: Ward linkage merges the groups that add the least within-cluster variance. The tree shows how individual customers combine into larger segments.

---

### 13. Fit the Agglomerative model.

```python
hier_model = AgglomerativeClustering(n_clusters=5, linkage='ward')
df['Hier_Cluster'] = hier_model.fit_predict(df_2f)
```

🎯 Insight: With 5 clusters the group sizes are 85, 39, 32, 23 and 21, and the segment profiles closely match K-Means.

---

### 14. K-Means vs Hierarchical.

🎯 Insight: The two methods agree on 196 of 200 customers (98%). Only 4 border-region customers are grouped differently.

---

## 🧮 Part 5: DBSCAN Clustering

<img width="1200" height="500" alt="download" src="https://github.com/user-attachments/assets/500d2373-6765-4dad-a45c-61ab271639a1" />


---

### 15. 4-NN distance plot to estimate eps.

```python
neighbors = NearestNeighbors(n_neighbors=4).fit(df_2f)
distances, indices = neighbors.kneighbors(df_2f)
k_distances = np.sort(distances[:, 3])
```

🎯 Insight: The bend in the sorted distance curve gives a starting range for eps.

---

### 16. Grid search over eps and min_samples.

```python
for eps in [0.2, 0.3, 0.4, 0.5, 0.6]:
    for min_samples in [3, 4, 5, 6]:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(df_2f)
```

| eps | min_samples | Clusters | Noise points | Silhouette (noise excluded) |
|-----|-------------|----------|--------------|------------------|
| 0.2 | 4 | 5 | 73 | 0.617 |
| 0.3 | 4 | 8 | 23 | 0.520 |
| 0.4 | 4 | 3 | 14 | 0.458 |
| 0.5 | 4 | 2 | 8 | 0.388 |
| 0.6 | 4 | 1 | 5 | — |

🎯 Insight: A small eps scores higher but discards many customers as noise, while a large eps merges everything into one or two groups.

---

### 17. Fit the final DBSCAN model.

```python
dbscan = DBSCAN(eps=0.3, min_samples=4)
df['DBSCAN_Cluster'] = dbscan.fit_predict(df_2f)
```


🎯 Insight: This setting gives 8 clusters and 23 noise points (11.5%). It was preferred over eps = 0.2, which scores higher but leaves 73 customers unassigned.

---

## 📊 Part 6: Algorithm Comparison & Business Insights

<img width="1200" height="500" alt="download" src="https://github.com/user-attachments/assets/9a945b63-376c-4271-899d-59af89fa0870" />


---

### 18. Three-panel comparison.


---

### 19. Metrics summary table.

| Algorithm | Clusters | Silhouette Score | Noise Points |
|-----------|----------|------------------|--------------|
| K-Means | 5 | 0.555 | 0 |
| Hierarchical | 5 | 0.554 | 0 |
| DBSCAN | 8 | 0.520 | 23 |

🎯 Insight: K-Means scores highest, only slightly ahead of Hierarchical. The DBSCAN score leaves out its noise points, so it is not a like-for-like comparison.

---

### 20. Targeted marketing recommendations.

| Customer Segment | Recommended Marketing Action |
|------------------|------------------------------|
| High Income – High Spending | Exclusive memberships, premium rewards and VIP shopping benefits |
| High Income – Low Spending | Personalised recommendations and premium offers to encourage spending |
| Low Income – High Spending | Loyalty points, discounts and budget-friendly promotions |
| Low Income – Low Spending | Seasonal discounts, affordable bundles and sale campaigns |
| Average Customers | Regular discounts, shopping rewards and festival offers |

---

### 21. Recommended algorithm for deployment.

🎯 Insight: Deploy **K-Means**. It has the best silhouette score (0.555), assigns every customer to one of five clear segments and is easy to explain to management. Hierarchical Clustering is useful for studying how groups relate, and DBSCAN for spotting outliers.

---

## 📂 Project Workflow

1. Data Loading → Load the CSV and inspect structure
2. Preprocessing → Rename columns, drop CustomerID, encode Gender
3. EDA → Histograms, pairplot, correlation heatmap
4. Scaling & Selection → StandardScaler, Annual Income + Spending Score
5. K-Means → Elbow method, silhouette score, k = 5, cluster profiles
6. Hierarchical → Dendrogram, Ward linkage, comparison with K-Means
7. DBSCAN → 4-NN plot, grid search, noise points
8. Comparison → Side-by-side plots and metrics table
9. Business Insights → Segment actions and recommended algorithm

---

## ⚙️ Installation & Setup

```bash
# clone the repository
git clone https://github.com/yourusername/mallvision-customer-behavior-explorer.git
cd mallvision-customer-behavior-explorer

# create an isolated environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install dependencies
pip install pandas numpy scikit-learn scipy matplotlib seaborn jinja2 jupyter

# launch the notebook
jupyter notebook "MallVision – Customer Behavior Explorer.ipynb"
```

---

## 🙏 Thank You

Thank you for taking the time to explore this project!
Your feedback, suggestions, and contributions are always welcome.

⭐ If you found this project helpful, don't forget to star the repository and share it with others.
