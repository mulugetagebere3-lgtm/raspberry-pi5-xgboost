import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

print("=== 1. ናይ Ecommerce ዳታ ነንብቦ ኣለና ===")
# ዳታ ምእታው
df = pd.read_csv('ecommerce_sales.csv')

# ናይቲ ዳታ ዓምዲታት ንምርኣይ
print("ኣብዚ ዳታ ዘለዉ ዓምዲታት (Columns):")
columns_list = df.columns.tolist()
print(columns_list)
print("-" * 40)

# ናይ ጽሑፍ ዓምዲታት (Categorical) እንተሃልዮም ናብ ቁጽሪ ንቐይሮም
for col in df.select_dtypes(include=['object']).columns:
    # ዕለት (Date) እንተኾይኑ ንምግማት ንግዜኡ ንገድፎ
    if 'date' in col.lower():
        df = df.drop(columns=[col])
        continue
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

# ቁጽሪ ዘለዎም ዓምዲታት ጥራይ ንምረጥ
df_numeric = df.select_dtypes(include=['int64', 'float64', 'int32'])

if df_numeric.empty or df_numeric.shape[1] < 2:
    print("ጸገም፡ እዚ ዳታ እኹል ቁጽሪ ዘለዎም ዓምዲታት የብሉንን።")
else:
    # እታ ናይ መወዳእታ ዓምዲ ክንገምታ (Target - ንኣብነት Total Sales) ንውሰዳ
    target_col = df_numeric.columns[-1]
    print(f"ክትገመት ዝተመርጸት ዓምዲ (Target): '{target_col}'")
    
    X = df_numeric.drop(columns=[target_col])
    y = df_numeric[target_col]

    # ዳታ ምኽፋል (Train 80% / Test 20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("=== 2. ሞዴል XGBoost Regressor የሰልጥን ኣለኹ ===")
    model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)

    print("=== 3. ውጽኢት ምፍታሽ ===")
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("=" * 40)
    print(f"ስልጠና ብዓወት ተወዲኡ ኣሎ!")
    print(f"Mean Absolute Error (ገማጋም ጌጋ): {mae:.4f}")
    print(f"R2 Score (ትኽክለኛነት ካብ 1): {r2:.4f}")
    print("=" * 40)
