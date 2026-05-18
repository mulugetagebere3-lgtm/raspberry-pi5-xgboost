import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

# 1. መሊስና ነቲ ዳታ ነዳልዎ (ልክዕ ከምቲ ናይ ቅድም)
df = pd.read_csv('ecommerce_sales.csv')

# ንጽሑፋት ምቕያር (ንኣብነት Product, Category)
from sklearn.preprocessing import LabelEncoder
le_prod = LabelEncoder()
df['Product'] = le_prod.fit_transform(df['Product'].astype(str))
le_cat = LabelEncoder()
df['Category'] = le_cat.fit_transform(df['Category'].astype(str))

X = df[['Order_ID', 'Product', 'Category', 'Quantity', 'Price_per_Unit']]
y = df['Total_Sale']

# 2. ሞዴል መሊስና ነሰልጥኖ
model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
model.fit(X, y)

print("=== ሓዱሽ ግምት ንምውሳድ ሞዴሉ ተዳልዩ ኣሎ ===")

# 3. ሓዱሽ መሸጣ ንፈትን (ንኣብነት: Order_ID=9999, Product=1, Category=2, Quantity=5, Price_per_Unit=150)
new_data = pd.DataFrame([{
    'Order_ID': 9999,
    'Product': 1, 
    'Category': 2,
    'Quantity': 5,          # ብዝሒ 5 ፍርያት
    'Price_per_Unit': 150.0  # ናይ ሓደ ዋጋ 150
}])

# ግምት ምውሳድ
predicted_sale = model.predict(new_data)
print("-" * 45)
print(f"እቲ ሞዴል ዝሃቦ ናይ Total Sale ግምት: {predicted_sale[0]:.2f}")
print("-" * 45)
