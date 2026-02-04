import pandas as pd
import matplotlib.pyplot as plt
import missingno

df = pd.read_csv("gun-violence-data.csv")





print("--------------EDA---------------")

print(df.head())
print(df.info())
print(df.describe())



print("--------------Missing Data Analysis---------------") 
print("\nMissing Values:\n", df.isnull().sum())



print("--------------Cleaning---------------")
# نختار الأعمدة المهمة
df = df[['date','state','n_killed','n_injured']]

# حذف صفوف فيها قيم فاضية
df = df.dropna()



print("--------------Feature Engineering---------------")


# تحويل التاريخ
df['date'] = pd.to_datetime(df['date'])

# استخراج الشهر واليوم
df['month'] = df['date'].dt.month
df['day_of_week'] = df['date'].dt.day_name()

# إنشاء total_victim
df['total_victim'] = df['n_killed'] + df['n_injured']





print("--------------Mapping---------------")

day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
df['day_of_week'] = pd.Categorical(df['day_of_week'], categories=day_order, ordered=True)






print("--------------GroupBy---------------")


# حسب الشهر
month_stats = df.groupby('month')['total_victim'].agg(['sum','mean','max','min'])

# حسب اليوم
day_stats = df.groupby('day_of_week')['total_victim'].agg(['sum','mean','max','min'])

# حسب الولاية (Top 10)
state_sum = df.groupby('state')['total_victim'].sum().sort_values(ascending=False)
top_states = state_sum.head(10)

print("\nMonth Stats:\n", month_stats)
print("\nDay Stats:\n", day_stats)
print("\nTop States:\n", top_states)

print("--------------Visualization---------------")
 


plt.figure(figsize=(14,10))

# Line Plot - الضحايا عبر الشهور
plt.subplot(2,3,1)
plt.plot(month_stats.index, month_stats['sum'])
plt.title("Victims Over Months")

# Bar Plot - حسب اليوم
plt.subplot(2,3,2)
plt.bar(day_stats.index.astype(str), day_stats['sum'])
plt.xticks(rotation=45)
plt.title("Victims by Day")

# Bar Plot - أعلى 10 ولايات
plt.subplot(2,3,3)
plt.bar(top_states.index, top_states.values)
plt.xticks(rotation=90)
plt.title("Top 10 States")

# Histogram - توزيع الضحايا
plt.subplot(2,3,4)
plt.hist(df['total_victim'])
plt.title("Distribution of Total Victims")

# Scatter - العلاقة بين القتلى والمصابين
plt.subplot(2,3,5)
plt.scatter(df['n_killed'], df['n_injured'])
plt.title("Killed vs Injured")

plt.tight_layout()
plt.show()
