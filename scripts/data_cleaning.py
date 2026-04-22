import pandas as pd

# Load dataset
df = pd.read_csv(r"C:\Users\bhask\Documents\projects\AI-Enhanced Sales Dashboard with Predictive Insights\data\samplesuperstore.csv")
print(df.head())
print("\nShape:", df.shape)

print(df.isnull().sum()) #check missing values

# Convert date
df['Order Date'] = pd.to_datetime(df['Order Date'])
print(df[['Order Date']].head())

df = df.dropna() #drop null values
print("New Shape:", df.shape)


# Extract features
df['Month'] = df['Order Date'].dt.month
df['Year'] = df['Order Date'].dt.year
print(df[['Order Date', 'Month', 'Year']].head())

print(df.describe())    # Basic Statistics

print("Regions:", df['Region'].unique())    #Check unique categories
print("Categories:", df['Category'].unique())

df.to_csv(r"C:\Users\bhask\Documents\projects\AI-Enhanced Sales Dashboard with Predictive Insights\output\cleaned_sales.csv", index=False)   # Save cleaned data
print("File saved as cleaned_sales.csv")

print("\nData cleaning completed successfully!")
